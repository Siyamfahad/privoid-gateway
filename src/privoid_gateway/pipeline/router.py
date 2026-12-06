"""Stage 3: Smart Cost Router powered by Privoid-Router-34M (<15ms CPU classification)."""

from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any

import httpx

from privoid_gateway.config import PrivoidConfig
from privoid_gateway.schemas.internal import PolicyViolationError, RouteDecision, RouteTarget
from privoid_gateway.schemas.openai import ChatCompletionRequest
from privoid_gateway.telemetry.logging import get_logger
from privoid_gateway.telemetry.metrics import record_stage_duration

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]{4,}`")
_COMPLEX_REASONING_RE = re.compile(
    r"\b(?:"
    r"prove|theorem|lemma|derivation|asymptotic|dynamic programming|distributed|"
    r"consensus|raft|paxos|byzantine|linearizability|deadlock|race condition|"
    r"architect|system design|refactor|optimize|benchmark|formal verification|"
    r"differential equation|eigenvalue|jacobian|lagrangian|bayesian|stochastic|"
    r"step[- ]by[- ]step|trade[- ]?offs|root cause|vulnerability|exploit|cryptograph|"
    r"compiler|ast|bytecode|kubernetes|terraform|microservices|multi[- ]tenant"
    r")\b",
    re.IGNORECASE,
)
_SIMPLE_INTENT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank you|what is|who is|define|translate|summarize|"
    r"convert|format|fix typo|rewrite|extract|classify|yes or no)\b",
    re.IGNORECASE,
)
_MULTI_CONSTRAINT_RE = re.compile(r"(?:^\s*(?:\d+\.|[-*])\s+.+$)", re.MULTILINE)


class _OnnxRouterRuntime:
    """Optional in-process ONNX CPU runtime for Privoid-Router-34M."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 2
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=512)
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def score(self, text: str) -> float:
        encoding = self._tokenizer.encode(text)
        ids = [encoding.ids]
        mask = [encoding.attention_mask]
        feeds: dict[str, Any] = {"input_ids": ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = [[0] * len(encoding.ids)]

        outputs = self._session.run(None, feeds)
        logits = outputs[0][0]
        if hasattr(logits, "__len__") and len(logits) >= 2:
            # 2-class softmax: index 1 = frontier/complex probability
            a, b = float(logits[0]), float(logits[1])
            max_v = max(a, b)
            ea, eb = math.exp(a - max_v), math.exp(b - max_v)
            return eb / (ea + eb)
        val = float(logits[0]) if hasattr(logits, "__len__") else float(logits)
        return 1.0 / (1.0 + math.exp(-val))


class ComplexityRouter:
    """Routes redacted prompts between $0 local inference and cloud frontier models."""

    def __init__(
        self,
        config: PrivoidConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._http_client = http_client
        self._onnx_runtime: _OnnxRouterRuntime | None = self._try_load_local_weights()

    def _try_load_local_weights(self) -> _OnnxRouterRuntime | None:
        if not self._config.router.enabled:
            return None
        repo_slug = self._config.router.hf_repo.split("/")[-1]
        candidates = [
            Path(self._config.models_dir) / repo_slug,
            Path(self._config.models_dir) / "router",
            Path(self._config.models_dir),
        ]
        for folder in candidates:
            onnx_path = folder / self._config.router.hf_filename
            tok_path = folder / self._config.router.tokenizer_filename
            if onnx_path.suffix.lower() == ".onnx" and onnx_path.is_file() and tok_path.is_file():
                try:
                    runtime = _OnnxRouterRuntime(onnx_path=onnx_path, tokenizer_path=tok_path)
                    logger.info("router_onnx_loaded", model_dir=str(folder))
                    return runtime
                except Exception as exc:
                    logger.warning(
                        "router_onnx_load_failed_using_cpu_scorer",
                        error_type=type(exc).__name__,
                    )
        return None

    async def route(self, request: ChatCompletionRequest, request_id: str) -> RouteDecision:
        """Determine target ('local' or 'cloud') and resolved backend model name."""
        started = time.perf_counter()
        requested_model = request.model.strip()
        mode = self._config.gateway.mode

        # 1. Policy check: explicit cloud alias in strict local_only mode -> HTTP 403
        if requested_model == "privoid-cloud" and mode == "local_only":
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            record_stage_duration("route", elapsed_ms / 1000.0)
            raise PolicyViolationError(
                message="Model 'privoid-cloud' cannot be used when gateway.mode is 'local_only'.",
                code="cloud_disabled_in_local_only_mode",
            )

        # 2. Forced local overrides
        if mode == "local_only":
            return self._finalize(
                started=started,
                target="local",
                complexity=0.0,
                confidence=1.0,
                reason="mode_local_only",
                model_used=self._config.backends.local.default_model,
            )

        if requested_model == "privoid-local":
            return self._finalize(
                started=started,
                target="local",
                complexity=0.0,
                confidence=1.0,
                reason="forced_local_alias",
                model_used=self._config.backends.local.default_model,
            )

        # 3. Forced cloud alias (hybrid mode)
        if requested_model == "privoid-cloud":
            return self._finalize(
                started=started,
                target="cloud",
                complexity=1.0,
                confidence=1.0,
                reason="forced_cloud_alias",
                model_used=self._config.backends.cloud.default_model,
            )

        # 4. Non-intercepted pass-through when intercept_all_models is False
        if requested_model != "privoid-auto" and not self._config.gateway.intercept_all_models:
            if requested_model == self._config.backends.local.default_model:
                return self._finalize(
                    started=started,
                    target="local",
                    complexity=0.0,
                    confidence=1.0,
                    reason="explicit_local_model",
                    model_used=requested_model,
                )
            return self._finalize(
                started=started,
                target="cloud",
                complexity=1.0,
                confidence=1.0,
                reason="explicit_cloud_model",
                model_used=requested_model,
            )

        # 5. Smart complexity classification (Privoid-Router-34M)
        if not self._config.router.enabled:
            return self._finalize(
                started=started,
                target="local",
                complexity=0.0,
                confidence=1.0,
                reason="router_disabled_default_local",
                model_used=self._config.backends.local.default_model,
            )

        prompt_text = "\n".join(
            m.extract_text() for m in request.messages if m.role in {"user", "system", "developer"}
        )
        complexity = await self._score_complexity(
            prompt_text, request=request, request_id=request_id
        )
        threshold = self._config.router.frontier_threshold

        target: RouteTarget = "cloud" if complexity >= threshold else "local"
        distance = abs(complexity - threshold)
        confidence = min(1.0, round(0.55 + distance * 0.9, 4))
        model_used = (
            self._config.backends.cloud.default_model
            if target == "cloud"
            else self._config.backends.local.default_model
        )
        reason = (
            f"complexity_above_threshold({complexity:.2f}>={threshold:.2f})"
            if target == "cloud"
            else f"complexity_below_threshold({complexity:.2f}<{threshold:.2f})"
        )
        return self._finalize(
            started=started,
            target=target,
            complexity=complexity,
            confidence=confidence,
            reason=reason,
            model_used=model_used,
        )

    async def _score_complexity(
        self,
        prompt_text: str,
        *,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> float:
        # 1. Optional HTTP router endpoint
        if self._config.router.endpoint and self._http_client is not None:
            try:
                resp = await self._http_client.post(
                    self._config.router.endpoint,
                    json={"text": prompt_text},
                    timeout=self._config.router.timeout_ms / 1000.0,
                )
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("score"), (int, float)):
                    return max(0.0, min(1.0, float(data["score"])))
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "router_endpoint_fallback_to_inprocess",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                )

        # 2. In-process ONNX Privoid-Router-34M
        if self._onnx_runtime is not None:
            return max(0.0, min(1.0, self._onnx_runtime.score(prompt_text)))

        # 3. Calibrated <1ms CPU feature classifier fallback
        return self.score_features_cpu(prompt_text, has_tools=bool(request.tools))

    @staticmethod
    def score_features_cpu(prompt_text: str, *, has_tools: bool = False) -> float:
        """Fast deterministic multi-signal complexity classifier in [0.0, 1.0]."""
        stripped = prompt_text.strip()
        if not stripped:
            return 0.05

        words = stripped.split()
        word_count = len(words)
        score = 0.12

        # Length signal
        if word_count > 350:
            score += 0.34
        elif word_count > 140:
            score += 0.24
        elif word_count > 60:
            score += 0.14
        elif word_count <= 18:
            score -= 0.06

        # Code blocks / technical snippets
        code_matches = _CODE_FENCE_RE.findall(stripped)
        if code_matches:
            score += min(0.28, 0.16 + 0.06 * len(code_matches))

        # Deep reasoning / systems / math terminology
        reasoning_hits = len(_COMPLEX_REASONING_RE.findall(stripped))
        if reasoning_hits > 0:
            score += min(0.45, 0.18 + 0.11 * reasoning_hits)

        # Multi-constraint bulleted specifications
        constraint_lines = len(_MULTI_CONSTRAINT_RE.findall(stripped))
        if constraint_lines >= 3:
            score += min(0.22, 0.05 * constraint_lines)

        # Function/tool calling schemas require strong structured reasoning
        if has_tools:
            score += 0.22

        # Simple conversational / lookup dampenings
        if _SIMPLE_INTENT_RE.search(stripped) and reasoning_hits == 0 and not code_matches:
            score -= 0.12

        return round(max(0.01, min(0.99, score)), 4)

    @staticmethod
    def _finalize(
        *,
        started: float,
        target: RouteTarget,
        complexity: float,
        confidence: float,
        reason: str,
        model_used: str,
    ) -> RouteDecision:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_stage_duration("route", elapsed_ms / 1000.0)
        return RouteDecision(
            target=target,
            complexity_score=round(complexity, 4),
            confidence=round(confidence, 4),
            reason=reason,
            model_used=model_used,
            latency_ms=round(elapsed_ms, 3),
        )
