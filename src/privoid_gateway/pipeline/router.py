"""Stage 3: Smart Cost Router powered by Privoid-Router-34M (<15ms CPU neural inference)."""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from privoid_gateway.config import PrivoidConfig
from privoid_gateway.schemas.internal import PolicyViolationError, RouteDecision, RouteTarget
from privoid_gateway.schemas.openai import ChatCompletionRequest
from privoid_gateway.telemetry.logging import get_logger
from privoid_gateway.telemetry.metrics import record_stage_duration

logger = get_logger(__name__)

RouterBackendMode = Literal["neural_34m", "http_endpoint", "heuristic_fallback", "disabled"]

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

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


class _NeuralRouterModel(Protocol):
    """Protocol implemented by local Privoid-Router-34M neural runtimes."""

    def score(self, text: str) -> float: ...


@dataclass(frozen=True)
class _TransformerBlockWeights:
    """Pre-transposed contiguous float32 weights for one PrivoidEncoder layer."""

    n1_w: NDArray[np.float32]
    qkv_w_t: NDArray[np.float32]
    o_w_t: NDArray[np.float32]
    n2_w: NDArray[np.float32]
    w1_w_t: NDArray[np.float32]
    w2_w_t: NDArray[np.float32]
    w3_w_t: NDArray[np.float32]


def _rms_norm(
    x: NDArray[np.float32],
    weight: NDArray[np.float32],
    eps: float = 1e-6,
) -> NDArray[np.float32]:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps).astype(np.float32)
    res: NDArray[np.float32] = ((x / rms) * weight).astype(np.float32)
    return res


def _apply_rope(
    x: NDArray[np.float32],
    cos: NDArray[np.float32],
    sin: NDArray[np.float32],
) -> NDArray[np.float32]:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    out: NDArray[np.float32] = np.concatenate(
        (x1 * cos - x2 * sin, x1 * sin + x2 * cos),
        axis=-1,
    )
    return out


class _SafetensorsRouterRuntime:
    """Native float32 CPU inference runtime for Privoid-Router-34M (`model.safetensors`).

    Executes the exact `PrivoidRouter` architecture (bidirectional RoPE + pre-RMSNorm +
    SwiGLU encoder + masked mean pooling + GELU classification head) in ~3-8 ms on CPU
    using contiguous BLAS matrix multiplications without requiring a 900 MB PyTorch wheel.
    """

    def __init__(
        self,
        *,
        safetensors_path: Path,
        config_path: Path,
        tokenizer_path: Path,
    ) -> None:
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        cfg: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        self._d_model = int(cfg["d_model"])
        self._n_layers = int(cfg["n_layers"])
        self._n_heads = int(cfg["n_heads"])
        self._head_dim = self._d_model // self._n_heads
        self._max_pos = int(cfg.get("max_pos", 1024))
        self._max_len = int(cfg.get("max_len", 512))
        self._inv_sqrt_hd = np.float32(1.0 / math.sqrt(self._head_dim))
        self.default_threshold = float(cfg.get("threshold", 0.3942))

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))

        inv = 1.0 / (
            10000.0 ** (np.arange(0, self._head_dim, 2, dtype=np.float32) / self._head_dim)
        )
        freqs = np.outer(np.arange(self._max_pos, dtype=np.float32), inv)
        self._rope_cos: NDArray[np.float32] = np.cos(freqs).astype(np.float32)
        self._rope_sin: NDArray[np.float32] = np.sin(freqs).astype(np.float32)

        tensors: dict[str, NDArray[Any]] = load_file(str(safetensors_path))
        self._tok_emb = np.ascontiguousarray(tensors["encoder.tok_emb.weight"], dtype=np.float32)
        self._final_norm_w = np.ascontiguousarray(tensors["encoder.norm.weight"], dtype=np.float32)

        blocks: list[_TransformerBlockWeights] = []
        for idx in range(self._n_layers):
            prefix = f"encoder.blocks.{idx}"
            blocks.append(
                _TransformerBlockWeights(
                    n1_w=np.ascontiguousarray(tensors[f"{prefix}.n1.weight"], dtype=np.float32),
                    qkv_w_t=np.ascontiguousarray(
                        tensors[f"{prefix}.attn.qkv.weight"].T, dtype=np.float32
                    ),
                    o_w_t=np.ascontiguousarray(
                        tensors[f"{prefix}.attn.o.weight"].T, dtype=np.float32
                    ),
                    n2_w=np.ascontiguousarray(tensors[f"{prefix}.n2.weight"], dtype=np.float32),
                    w1_w_t=np.ascontiguousarray(
                        tensors[f"{prefix}.mlp.w1.weight"].T, dtype=np.float32
                    ),
                    w2_w_t=np.ascontiguousarray(
                        tensors[f"{prefix}.mlp.w2.weight"].T, dtype=np.float32
                    ),
                    w3_w_t=np.ascontiguousarray(
                        tensors[f"{prefix}.mlp.w3.weight"].T, dtype=np.float32
                    ),
                )
            )
        self._blocks = tuple(blocks)

        self._head1_w_t = np.ascontiguousarray(tensors["head.1.weight"].T, dtype=np.float32)
        self._head1_b = np.ascontiguousarray(tensors["head.1.bias"], dtype=np.float32)
        self._head4_w_t = np.ascontiguousarray(tensors["head.4.weight"].T, dtype=np.float32)
        self._head4_b = np.ascontiguousarray(tensors["head.4.bias"], dtype=np.float32)

    def score(self, text: str) -> float:
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        token_ids = [2, *encoded.ids[: self._max_len - 1]]
        ids = np.asarray(token_ids, dtype=np.int64)
        seq_len = int(ids.shape[0])
        pad_mask = ids != 0

        x: NDArray[np.float32] = self._tok_emb[ids]
        cos_t = self._rope_cos[:seq_len]
        sin_t = self._rope_sin[:seq_len]

        for blk in self._blocks:
            # 1. Pre-norm multi-head bidirectional RoPE self-attention
            norm1 = _rms_norm(x, blk.n1_w)
            qkv = (norm1 @ blk.qkv_w_t).reshape(seq_len, 3, self._n_heads, self._head_dim)
            q = _apply_rope(qkv[:, 0].transpose(1, 0, 2), cos_t, sin_t)
            k = _apply_rope(qkv[:, 1].transpose(1, 0, 2), cos_t, sin_t)
            v = qkv[:, 2].transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) * self._inv_sqrt_hd
            if not bool(np.all(pad_mask)):
                scores = np.where(pad_mask[None, None, :], scores, np.float32(-1e9))
            max_scores = np.max(scores, axis=-1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            attn = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
            attn_out = (attn @ v).transpose(1, 0, 2).reshape(seq_len, self._d_model) @ blk.o_w_t
            x = x + attn_out

            # 2. Pre-norm SwiGLU feed-forward network
            norm2 = _rms_norm(x, blk.n2_w)
            z1 = norm2 @ blk.w1_w_t
            z3 = norm2 @ blk.w3_w_t
            silu = z1 / (np.float32(1.0) + np.exp(-np.clip(z1, -80.0, 80.0)))
            x = x + ((silu * z3) @ blk.w2_w_t)

        hidden = _rms_norm(x, self._final_norm_w)
        mask_f = pad_mask.astype(np.float32)[:, None]
        denom = max(1.0, float(np.sum(mask_f)))
        pooled: NDArray[np.float32] = (np.sum(hidden * mask_f, axis=0) / np.float32(denom)).astype(
            np.float32
        )

        # Classification head: Linear -> exact GELU -> Linear -> Sigmoid
        h1 = pooled @ self._head1_w_t + self._head1_b
        erf_vals = np.fromiter(
            (math.erf(float(v) * _INV_SQRT2) for v in h1),
            dtype=np.float32,
            count=h1.shape[0],
        )
        h1_gelu = np.float32(0.5) * h1 * (np.float32(1.0) + erf_vals)
        logit_arr = h1_gelu @ self._head4_w_t + self._head4_b
        logit = float(logit_arr[0])
        if logit >= 0.0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_l = math.exp(logit)
        return exp_l / (1.0 + exp_l)


class _OnnxRouterRuntime:
    """Optional in-process ONNX CPU runtime for Privoid-Router-34M."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, max_len: int = 512) -> None:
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
        self._max_len = max_len
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def score(self, text: str) -> float:
        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        token_ids = [2, *encoding.ids[: self._max_len - 1]]
        pad_mask = [tid != 0 for tid in token_ids]
        feeds: dict[str, Any] = {"input_ids": [token_ids]}
        if "pad_mask" in self._input_names:
            feeds["pad_mask"] = [pad_mask]
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = [[1 if m else 0 for m in pad_mask]]

        outputs = self._session.run(None, feeds)
        logits = outputs[0][0]
        if hasattr(logits, "__len__") and len(logits) >= 2:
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
        self._neural_runtime: _NeuralRouterModel | None = None
        self._backend_mode: RouterBackendMode = self._initialize_backend()

    @property
    def backend_mode(self) -> RouterBackendMode:
        """Return active router execution mode (e.g. 'neural_34m' or 'heuristic_fallback')."""
        return self._backend_mode

    def _initialize_backend(self) -> RouterBackendMode:
        if not self._config.router.enabled:
            logger.info("router_initialized", router_backend="disabled")
            return "disabled"

        if self._config.router.endpoint:
            logger.info(
                "router_initialized",
                router_backend="http_endpoint",
                endpoint=self._config.router.endpoint,
            )
            return "http_endpoint"

        repo_slug = self._config.router.hf_repo.split("/")[-1]
        candidates = [
            Path(self._config.models_dir) / repo_slug,
            Path(self._config.models_dir) / "router",
            Path(self._config.models_dir),
        ]

        for folder in candidates:
            tok_path = folder / self._config.router.tokenizer_filename
            cfg_path = folder / self._config.router.config_filename
            configured_weights = folder / self._config.router.hf_filename
            safetensors_path = (
                configured_weights
                if configured_weights.suffix.lower() == ".safetensors"
                else folder / "model.safetensors"
            )
            onnx_path = (
                configured_weights
                if configured_weights.suffix.lower() == ".onnx"
                else folder / "model.onnx"
            )

            # 1. Prefer ONNX if explicitly configured and present
            if (
                self._config.router.hf_filename.lower().endswith(".onnx")
                and onnx_path.is_file()
                and tok_path.is_file()
            ):
                try:
                    self._neural_runtime = _OnnxRouterRuntime(
                        onnx_path=onnx_path, tokenizer_path=tok_path
                    )
                    logger.info(
                        "router_initialized",
                        router_backend="neural_34m",
                        runtime="onnx",
                        model_dir=str(folder),
                    )
                    return "neural_34m"
                except Exception as exc:
                    logger.warning(
                        "router_onnx_load_failed",
                        model_dir=str(folder),
                        error_type=type(exc).__name__,
                    )

            # 2. Native Privoid-Router-34M Safetensors runtime (`model.safetensors` + `config.json`)
            if safetensors_path.is_file() and cfg_path.is_file() and tok_path.is_file():
                try:
                    self._neural_runtime = _SafetensorsRouterRuntime(
                        safetensors_path=safetensors_path,
                        config_path=cfg_path,
                        tokenizer_path=tok_path,
                    )
                    logger.info(
                        "router_initialized",
                        router_backend="neural_34m",
                        runtime="safetensors",
                        model_dir=str(folder),
                    )
                    return "neural_34m"
                except Exception as exc:
                    logger.warning(
                        "router_safetensors_load_failed",
                        model_dir=str(folder),
                        error_type=type(exc).__name__,
                    )

            # 3. Secondary check if `model.onnx` exists alongside another filename
            if onnx_path.is_file() and tok_path.is_file():
                try:
                    self._neural_runtime = _OnnxRouterRuntime(
                        onnx_path=onnx_path, tokenizer_path=tok_path
                    )
                    logger.info(
                        "router_initialized",
                        router_backend="neural_34m",
                        runtime="onnx",
                        model_dir=str(folder),
                    )
                    return "neural_34m"
                except Exception as exc:
                    logger.warning(
                        "router_onnx_load_failed",
                        model_dir=str(folder),
                        error_type=type(exc).__name__,
                    )

        logger.warning(
            "router_weights_missing_using_heuristic_fallback",
            router_backend="heuristic_fallback",
            models_dir=self._config.models_dir,
            expected_weights=self._config.router.hf_filename,
        )
        return "heuristic_fallback"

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
                router_mode=self._backend_mode,
            )

        if requested_model == "privoid-local":
            return self._finalize(
                started=started,
                target="local",
                complexity=0.0,
                confidence=1.0,
                reason="forced_local_alias",
                model_used=self._config.backends.local.default_model,
                router_mode=self._backend_mode,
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
                router_mode=self._backend_mode,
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
                    router_mode=self._backend_mode,
                )
            return self._finalize(
                started=started,
                target="cloud",
                complexity=1.0,
                confidence=1.0,
                reason="explicit_cloud_model",
                model_used=requested_model,
                router_mode=self._backend_mode,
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
                router_mode="disabled",
            )

        prompt_text = "\n".join(
            m.extract_text() for m in request.messages if m.role in {"user", "system", "developer"}
        )
        complexity, active_mode = await self._score_complexity(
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
            f"{active_mode}:above_threshold({complexity:.3f}>={threshold:.3f})"
            if target == "cloud"
            else f"{active_mode}:below_threshold({complexity:.3f}<{threshold:.3f})"
        )
        return self._finalize(
            started=started,
            target=target,
            complexity=complexity,
            confidence=confidence,
            reason=reason,
            model_used=model_used,
            router_mode=active_mode,
        )

    async def _score_complexity(
        self,
        prompt_text: str,
        *,
        request: ChatCompletionRequest,
        request_id: str,
    ) -> tuple[float, RouterBackendMode]:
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
                    return max(0.0, min(1.0, float(data["score"]))), "http_endpoint"
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning(
                    "router_endpoint_fallback_to_inprocess",
                    request_id=request_id,
                    error_type=type(exc).__name__,
                )

        # 2. In-process Privoid-Router-34M neural runtime (Safetensors or ONNX)
        if self._neural_runtime is not None:
            return max(0.0, min(1.0, self._neural_runtime.score(prompt_text))), "neural_34m"

        # 3. Calibrated <1ms CPU feature classifier fallback (when weights absent in unit tests)
        return self.score_features_cpu(
            prompt_text, has_tools=bool(request.tools)
        ), "heuristic_fallback"

    @staticmethod
    def score_features_cpu(prompt_text: str, *, has_tools: bool = False) -> float:
        """Fast deterministic multi-signal complexity classifier in [0.0, 1.0]."""
        stripped = prompt_text.strip()
        if not stripped:
            return 0.05

        words = stripped.split()
        word_count = len(words)
        score = 0.12

        if word_count > 350:
            score += 0.34
        elif word_count > 140:
            score += 0.24
        elif word_count > 60:
            score += 0.14
        elif word_count <= 18:
            score -= 0.06

        code_matches = _CODE_FENCE_RE.findall(stripped)
        if code_matches:
            score += min(0.28, 0.16 + 0.06 * len(code_matches))

        reasoning_hits = len(_COMPLEX_REASONING_RE.findall(stripped))
        if reasoning_hits > 0:
            score += min(0.45, 0.18 + 0.11 * reasoning_hits)

        constraint_lines = len(_MULTI_CONSTRAINT_RE.findall(stripped))
        if constraint_lines >= 3:
            score += min(0.22, 0.05 * constraint_lines)

        if has_tools:
            score += 0.22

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
        router_mode: str,
    ) -> RouteDecision:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record_stage_duration("route", elapsed_ms / 1000.0)
        return RouteDecision(
            target=target,
            complexity_score=round(complexity, 4),
            confidence=round(confidence, 4),
            reason=reason,
            model_used=model_used,
            router_mode=router_mode,
            latency_ms=round(elapsed_ms, 3),
        )
