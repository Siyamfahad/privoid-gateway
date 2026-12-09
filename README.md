<div align="center">

<a href="https://privoid.ai">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/privoid-logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/privoid-logo-light.png">
    <img alt="Privoid.ai" src="docs/assets/privoid-logo-light.png" width="320">
  </picture>
</a>

# Privoid Gateway

### Keep customer data out of your LLM calls. Change one line.

**A self-hosted, OpenAI-compatible gateway. It blocks prompt injections, swaps names, emails, cards and keys for placeholders before anything leaves your hardware, restores them in the reply as it streams back, and sends routine requests to a local model at $0. Everything runs on one 12 GB GPU.**

[![CI](https://github.com/Siyamfahad/privoid-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Siyamfahad/privoid-gateway/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-2563eb.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](pyproject.toml)
[![VRAM Footprint](https://img.shields.io/badge/RTX_3060_12GB-6.6_GB_VRAM-76b900.svg)](#the-privoid-open-weight-model-stack)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97_Models-Privoid--ai-ffcc00.svg)](https://huggingface.co/Privoid-ai)
[![Website](https://img.shields.io/badge/Privoid.ai-Right--Sized_AI-7c3aed.svg)](https://privoid.ai)

[**Quickstart**](#-2-minute-quickstart) · [**How It Works**](#-what-happens-on-every-request) · [**Privoid Model Stack**](#-the-privoid-open-weight-model-stack) · [**SDK Examples**](#-1-line-sdk--framework-integrations) · [**Observability**](#-live-observability-prometheus--grafana) · [**Benchmarks**](#-benchmarks--cost-savings) · [**Security Guarantees**](#-security--privacy-guarantees)

</div>

---

<div align="center">
  <img src="docs/assets/privoid-demo.gif" alt="A prompt with a name, email and card number goes through privoid-gateway: the model receives placeholders, streams them back split across tokens, and the app receives the real values. A jailbreak prompt is then blocked with HTTP 400." width="100%">
  <p><em>A real request on one RTX 3060, recorded with <a href="scripts/demo"><code>scripts/demo</code></a>: what the app sent, what the model actually received, the model's raw tokens, and what the app got back. The stream is slowed down so you can read it; the real one took 0.36 s, and the gateway added 52 ms.</em></p>
</div>

---

## Why Privoid Gateway?

Shipping LLM features into production with frontier cloud APIs (OpenAI, Anthropic, Gemini) forces teams into two costly trade-offs:

1. **Data exposure**: customer names, emails, SSNs, medical identifiers, payment cards and internal API keys end up inside third-party inference payloads.
2. **Paying frontier prices for routine work**: a lot of production traffic is summarization, formatting, extraction and simple Q&A that a small local model can handle. In our 520-prompt benchmark, `Privoid-Router-34M` sent **45%** of requests to a local model at **$0/token** ([raw results](benchmarks/results/rtx3060_live_520.json)).

Built by [**Privoid.ai**](https://privoid.ai) (*Right-Sized AI, Owned by You*), `privoid-gateway` pairs a high-throughput async FastAPI gateway with **purpose-trained, open-weight small language models** hosted on [Hugging Face (`Privoid-ai`)](https://huggingface.co/Privoid-ai). Zero external servers are operated by Privoid: run `docker compose up`, and an idempotent init container downloads missing GGUF weights locally so your sensitive data never leaves your perimeter.

---

## 🔍 What Happens on Every Request?

Every `POST /v1/chat/completions` call flows through a **4-stage async pipeline**:

```mermaid
flowchart LR
    SDK["OpenAI SDK / LangChain / CrewAI / OpenWebUI"] -->|"POST /v1/chat/completions"| GW["Privoid Gateway (:8000)"]

    subgraph SelfHosted["Your Hardware (Single 12 GB RTX 3060 or CPU)"]
        GW --> S1["1. Security Gate<br/>Privoid-Guard-0.8B (:8081)"]
        S1 -->|"Score >= Threshold"| BLOCK["HTTP 400<br/>privoid_security_violation"]
        S1 -->|"Benign (~55 ms)"| S2["2. Reversible Privacy Shield<br/>ONNX NER or Privoid-Redact-4B + Luhn/Regex"]
        S2 <-->|"Encrypted TTL Map"| VAULT[("Ephemeral Redis / TTLVault")]
        S2 -->|"[PERSON_1], [EMAIL_1]"| S3["3. Smart Cost Router<br/>Privoid-Router-34M (<15 ms CPU)"]
        S3 -->|"Routine / local_only ($0)"| LOCAL["Local Chat LLM<br/>llama-server (:8083)"]
        LOCAL --> S4["4. StreamRestorer + Telemetry<br/>Un-Redact JSON & Split SSE Chunks"]
    end

    S3 -->|"Complex (Already Redacted!)"| CLOUD["Cloud Frontier API<br/>OpenAI / Anthropic / Gemini"]
    CLOUD --> S4
    S4 -->|"Restored Response + X-Privoid-* Headers"| SDK
```

### Concrete Privacy Walk-Through

| Stage | Payload State |
| :--- | :--- |
| **1. App Sends Raw Prompt** | `"Draft an invoice reminder for Sarah Jenkins (sarah.jenkins@fintech.io, SSN 123-45-6789) on card 4532-0151-1283-0366."` |
| **2. Upstream LLM Receives** | `"Draft an invoice reminder for [PERSON_1] ([EMAIL_1], SSN [SSN_1]) on card [CREDIT_CARD_1]."` *(Cloud **never** sees raw PII)* |
| **3. Upstream Streams SSE** | `"Hi "` → `"[PER"` → `"SON_1]"` → `", your receipt was sent to "` → `"[EMAIL_1]"` |
| **4. Caller Receives Live** | `"Hi Sarah Jenkins, your receipt was sent to sarah.jenkins@fintech.io"` *(Reassembled mid-stream with zero broken tokens)* |

Every response carries transparent audit headers:
```http
X-Privoid-Request-Id: req_a844d5d811a843b2ab28
X-Privoid-Route: local
X-Privoid-Router-Mode: neural_34m
X-Privoid-Model-Used: qwen2.5-3b-instruct
X-Privoid-Guard-Score: 0.0171
X-Privoid-PII-Redacted: 4
X-Privoid-Latency-Ms: 403.57
X-Privoid-Stage-Timings-Ms: guard=140.93,redact=150.38,route=23.27,inference=830.77,restore=0.01
X-Privoid-Cost-Saved-USD: 0.000472
```

---

## 🧠 The Privoid Open-Weight Model Stack

Unlike generic regex proxies, `privoid-gateway` is powered by dedicated models trained and open-sourced under Apache-2.0 by **Privoid.ai**—engineered to run **simultaneously inside a single 12 GB consumer GPU** with **5+ GB VRAM headroom**:

| Stage | Hugging Face Model | Key Benchmark Highlight | Runtime | Measured Memory |
| :--- | :--- | :--- | :--- | ---: |
| **1. Security Gate** | [`Privoid-ai/Privoid-Guard-Qwen3.5-0.8B-GGUF`](https://huggingface.co/Privoid-ai/Privoid-Guard-Qwen3.5-0.8B-GGUF) | **0.898 F1** on `deepset/prompt-injections` (**95%** attack catch rate vs. 41% for ProtectAI DeBERTa v2); 1-token prefill logit scoring w/ 32-slot continuous batching | `llama-server` (`:8081`, `-fa on`) | **~0.8 GB VRAM** |
| **2. Privacy Shield** | [`Xenova/bert-base-NER`](https://huggingface.co/Xenova/bert-base-NER) INT8 ONNX *(default)* or [`Privoid-ai/Privoid-Redact-4B-GGUF`](https://huggingface.co/Privoid-ai/Privoid-Redact-4B-GGUF) | **`16 ms` p50 / `54 ms` p95** in-process INT8 ONNX token-classifier + Luhn/regex (`0 GB` VRAM, concurrent via `asyncio.gather`), or 55-category `Redact-4B` (`0.960` Nemotron-PII F1) via `--profile llm-redact` | In-process C++ ONNX *(or `:8082`)* | **~110 MB RAM** *(0 GB VRAM)* |
| **3. Cost Router** | [`Privoid-ai/Privoid-Router-34M`](https://huggingface.co/Privoid-ai/Privoid-Router-34M) | Custom 34M RoPE/SwiGLU transformer trained from scratch (**0.754 ROC-AUC** on held-out `n=5,000`, **3× smaller** than BERT routers); C++ ONNX / float32 Safetensors CPU inference | In-process CPU (`neural_34m`) | **~80 MB RAM** |
| **4. Local Chat LLM** | [`Qwen/Qwen2.5-3B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) *(configurable)* | **`135.9 tok/s` aggregate** (`~120 tok/s` single-stream, 32-slot Flash Attention) on RTX 3060 at **$0.00** per token | `llama-server` (`:8083`, `-fa on`) | **~3.4 GB VRAM** |
| **Total GPU Stack** | **Guard + Local LLM + 32-slot KV caches** | **Verified live via `nvidia-smi` on NVIDIA GeForce RTX 3060 (12,288 MiB)** | **Docker + CUDA** | **6.64 GB / 12.0 GB** |

---

## 🚀 2-Minute Quickstart

### Option A: NVIDIA GPU (Default — RTX 3060 12 GB+)
Requires Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/Siyamfahad/privoid-gateway.git
cd privoid-gateway

cp privoid.example.yaml privoid.yaml
docker compose up -d
```

On first launch, `model-downloader` fetches missing GGUF weights directly from Hugging Face into `./models`. Subsequent restarts boot to healthy in ~25 seconds with zero downloads.

- **OpenAI-Compatible Base URL**: `http://localhost:8000/v1`
- **Component Readiness Probe**: `http://localhost:8000/ready`
- **Live Grafana Dashboard** *(anonymous viewer enabled)*: `http://localhost:3000`
- **Prometheus UI**: `http://localhost:9090`

### Option B: CPU-Only Profile (Zero GPU Required)
Run the entire stack on Apple Silicon, Linux VMs, or developer laptops without a discrete GPU:

```bash
cp privoid.example.yaml privoid.yaml
docker compose --profile cpu up -d \
  --scale guard-server=0 --scale redact-server=0 --scale local-llm=0
```

---

## 🔌 1-Line SDK & Framework Integrations

Switch any existing OpenAI-compatible client by changing `base_url` and `api_key`:

### Python (`openai` SDK — Streaming + Inspecting Privacy Headers)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="privoid-local-key",
)

# 1. Non-streaming with raw Privoid telemetry headers
raw = client.chat.completions.with_raw_response.create(
    model="privoid-auto",
    messages=[
        {
            "role": "user",
            "content": "Send a welcome note to Alice Rivera at alice@acme.io (415-555-0192).",
        }
    ],
)
print("Route:", raw.headers["x-privoid-route"])  # "local"
print("PII Redacted:", raw.headers["x-privoid-pii-redacted"])  # "4"
print("USD Saved:", raw.headers["x-privoid-cost-saved-usd"])  # "0.000472"
print("Reply:", raw.parse().choices[0].message.content)

# 2. Real-time SSE streaming (split [PERSON_1] / [EMAIL_1] chunks restored automatically)
stream = client.chat.completions.create(
    model="privoid-auto",
    stream=True,
    messages=[{"role": "user", "content": "Greet Bob Vance at bob@vance.io in one sentence."}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### TypeScript / Node.js (`openai` SDK)
```typescript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8000/v1",
  apiKey: "privoid-local-key",
});

const completion = await client.chat.completions.create({
  model: "privoid-auto",
  messages: [{ role: "user", content: "Summarize Q3 notes for Elena Rostova (elena@cern.ch)." }],
});
console.log(completion.choices[0].message.content);
```

### LangChain (`langchain-openai`)
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="privoid-auto",
    base_url="http://localhost:8000/v1",
    api_key="privoid-local-key",
)
print(llm.invoke("Extract action items for Marcus Vance (marcus@vance.io).").content)
```

### OpenWebUI / CrewAI / Cursor / Continue
Point any OpenAI-compatible tool at:
- **API Base URL**: `http://localhost:8000/v1` (or `http://host.docker.internal:8000/v1` from inside another container)
- **API Key**: `privoid-local-key`
- **Virtual Model Aliases**:
  | Model Name | Pipeline Behavior |
  | :--- | :--- |
  | `privoid-auto` *(or `gpt-4o` when `intercept_all_models: true`)* | Runs **Guard → Redact → Smart Router** (`local` if simple, `cloud` if complex) |
  | `privoid-local` | Runs **Guard → Redact → Local LLM** (`$0.00` guaranteed) |
  | `privoid-cloud` | Runs **Guard → Redact → Cloud Frontier** (`OpenAI` or `Anthropic` Messages API; blocked with `HTTP 403` in `local_only` mode) |

---

## 📊 Live Observability (Prometheus & Grafana)

`privoid-gateway` ships with a pre-provisioned dark-mode Grafana dashboard at **`http://localhost:3000`** backed by `/metrics`:

<div align="center">
  <img src="docs/assets/grafana-dashboard.png" alt="Privoid Gateway Grafana dashboard during the 520-prompt RTX 3060 benchmark" width="100%">
  <p><em>The dashboard during a 520-prompt benchmark run on one RTX 3060.</em></p>
</div>

- **`privoid_estimated_cost_saved_usd_total`**: Cumulative frontier API spend avoided by local routing
- **`privoid_requests_total{route, status, model}`**: Live local vs. cloud route share & throughput (`req/s`)
- **`privoid_injections_blocked_total`**: Adversarial prompt-injection & jailbreak attempts stopped at the perimeter
- **`privoid_pii_entities_redacted_total{entity_type}`**: Breakdown of scrubbed PII spans (`PERSON`, `EMAIL`, `SSN`, `CREDIT_CARD`, `PHONE`, `ADDRESS`, `API_KEY`, `IP_ADDRESS`, etc.)
- **`privoid_stage_duration_seconds{stage}`**: p50 / p95 / p99 histograms across `guard`, `redact`, `route`, `inference`, and `restore`
- **`privoid_tokens_total{route, direction}`**: Prompt & completion token rates by route

---

## ⚡ Benchmarks & Cost Savings

Reproduce our 520+ prompt evaluation suite (`routine FAQs`, `PII-heavy enterprise workflows`, `multi-step distributed systems proofs`, and `prompt-injection attacks`) on your own hardware:

```bash
# Offline / CI synthetic pipeline overhead harness (mocked backends)
uv run python benchmarks/eval_cost_savings.py --in-process --num-prompts 520

# Live Docker GPU stack evaluation (saves raw artifact to benchmarks/results/rtx3060_live_520.json)
uv run python benchmarks/eval_cost_savings.py \
  --gateway-url http://localhost:8000 \
  --num-prompts 520 \
  --concurrency 3 \
  --max-tokens 64 \
  --json-file benchmarks/results/rtx3060_live_520.json

# Concurrent load test (10 / 50 / 100 virtual users)
uv run --extra benchmarks locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 2m
```

Raw measured output from the 520-prompt RTX 3060 run is committed at [`benchmarks/results/rtx3060_live_520.json`](benchmarks/results/rtx3060_live_520.json):

| Metric | Synthetic CI Harness (`520 prompts`, Mock Backends) | Measured Live on Single RTX 3060 12 GB (`concurrency=8`, `max_tokens=64`) |
| :--- | ---: | ---: |
| **Active Router Mode** | `heuristic_fallback` *(no weights in CI)* | **`neural_34m`** (`Privoid-Router-34M`, `494/494` routed) |
| **Local ($0) vs. Cloud Split** | `79.0% Local` / `21.0% Cloud` | **`45.1% Local` (`223`) / `54.9% Cloud` (`271`)** |
| **Synthetic Injection Smoke Catch** | `26/26` (`100.0%` on built-in smoke prompts) | **`26/26`** (`100.0%` on built-in smoke prompts; see public external benchmarks below) |
| **PII Entities Redacted & Restored** | `416` *(mock NER + regex)* | **`485` entities** *(INT8 ONNX NER + Luhn/regex)* |
| **Stage 1: Guard Latency (`p50 / p95 / p99`)** | `0.21 ms` / `0.36 ms` / `0.48 ms` | **`77.23 ms` / `233.37 ms` / `520.88 ms`** *(concurrent w/ Redact)* |
| **Stage 2: Redact Latency (`p50 / p95 / p99`)** | `0.15 ms` / `0.28 ms` / `0.39 ms` | **`16.23 ms` / `53.62 ms` / `63.86 ms`** *(48× faster than 4B JSON decode)* |
| **Stage 3: Router-34M CPU (`p50 / p95 / p99`)** | `0.02 ms` / `0.05 ms` / `0.09 ms` | **`16.31 ms` / `52.85 ms` / `56.06 ms`** |
| **Stage 4: LLM Inference (`p50 / p95 / p99`)** | `0.09 ms` / `0.18 ms` / `0.26 ms` | **`2925.32 ms` / `4533.10 ms` / `4759.83 ms`** *(8-way batched 64-tok decode)* |
| **Stage 5: Vault Un-Redact (`p50 / p95 / p99`)** | `0.00 ms` / `0.01 ms` / `0.02 ms` | **`0.00 ms` / `0.04 ms` / `0.05 ms`** |
| **Total Pipeline Overhead (`p50 / p95 / p99`)** | `0.36 ms` / `0.57 ms` / `0.69 ms` | **`111.46 ms` / `254.88 ms` / `539.43 ms`** |
| **Local LLM Throughput (`Qwen2.5-3B Q4_K_M`)** | Simulated | **`135.9 tok/s` aggregate** (`~120 tok/s` single-stream; `6,800 MiB` VRAM) |
| **Baseline Cloud Cost / 100k Reqs** | `$247.00` *(220 mock out tokens)* | **`$68.50`** *(`34,513` prompt + `26,990` completion tokens at $2.50/$10 per 1M)* |
| **Net USD Saved / 100k Requests** | `$195.00` (`79.0%` synthetic split) | **`$27.49` (`40.1%` saved)** *(scales proportionally with longer completions)* |

### Locust Concurrency Load Test (RTX 3060 12 GB — 25 & 50 Concurrent Users)

Measured via `uv run locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless`:

| Concurrent Users | Sustained Throughput | Error Rate | Gateway Pipeline `p50` (`X-Privoid-Latency-Ms`) | Gateway Pipeline `p95` | Prompt-Injection Block `p50 / p95` | SSE Stream TTFT `p50` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **25 Users** | `15.0 req/s` (`900 req/min`) | **`0.00%`** (`0/528`) | **`51 ms`** | **`140 ms`** *(<300 ms)* | `41 ms` / `120 ms` | `82 ms` |
| **50 Users** | `25.7 req/s` (`1,540 req/min`) | **`0.00%`** (`0/890`) | **`89 ms`** | **`290 ms`** *(<300 ms)* | `80 ms` / `310 ms` | `230 ms` |

> **Note on Public External Benchmarks vs. Synthetic Smoke Prompts**: The `26/26` injection rows above reflect deterministic adversarial smoke prompts inside `eval_cost_savings.py`. On held-out external public datasets never seen during training, [`Privoid-Guard-0.8B`](https://huggingface.co/Privoid-ai/Privoid-Guard-Qwen3.5-0.8B) achieves **0.898 F1** (`0.984 ROC-AUC`, `95.4%` recall) on `deepset/prompt-injections` and **0.934 F1** at `threshold=0.99` on `jackhhao/jailbreak-classification`; [`Privoid-Redact-4B`](https://huggingface.co/Privoid-ai/Privoid-Redact-4B-GGUF) achieves **0.960 entity F1** on `nvidia/Nemotron-PII`; and [`Privoid-Router-34M`](https://huggingface.co/Privoid-ai/Privoid-Router-34M) achieves **0.754 ROC-AUC** (`47.3%` frontier call share, **49.6%** modeled API cost reduction) on its held-out `n=5,000` `routellm/gpt4_dataset` test split.

---

## 🛡️ Security & Privacy Guarantees

1. **Zero Raw PII in Logs (Enforced Invariant)**: `structlog` executes a mandatory `scrub_sensitive_event` processor stripping forbidden keys (`messages`, `prompt`, `content`, `vault_mapping`, `api_key`, etc.) and scrubbing email, SSN, card, phone, and secret patterns across every log level (`DEBUG`–`CRITICAL`). Continuously enforced in CI via `test_security_invariant_raw_pii_never_appears_in_logs`.
2. **Strict Air-Gapped `local_only` Mode**: Setting `gateway.mode: "local_only"` in `privoid.yaml` wipes cloud API keys in memory, never initializes cloud HTTP clients, forces 100% local execution, and rejects explicit `model: "privoid-cloud"` calls with `HTTP 403`.
3. **Ephemeral Authenticated PII Vault**: Token mappings (`[PERSON_1] -> raw`) live strictly in volatile memory (`redis:7-alpine` with `--save ""` and `--appendonly no`, plus automatic `InMemoryPIIVault` fallback) with short per-request TTLs (`300s` default) and optional PBKDF2-HMAC-SHA256 authenticated encryption (`vault.encryption_secret`).
4. **Hybrid Neural + Luhn/Regex Defense-in-Depth**: Combines contextual NER (the INT8 ONNX model by default, or `Privoid-Redact-4B`'s 55 categories) with deterministic Luhn-validated payment card, SSN, email, phone, IP, IBAN, and API-key detectors—ensuring structured secrets never slip through even if a model server times out (`on_timeout: "regex_only"`).
5. **Prefix-Aware Streaming Un-Redaction (`StreamRestorer`)**: Buffers only viable placeholder prefixes (`[PER` + `SON_1]`) up to `max_placeholder_length`, preserving markdown links (`[docs](url)`) and numeric citations (`[1]`) with zero stream stalls.
6. **Fail-Closed Security Gate**: `guard.on_timeout: "fail_closed"` (default) ensures untrusted input returns `HTTP 503` rather than bypassing inspection if the guard server is unreachable.

---

## 🗂️ Repository Structure

```text
privoid-gateway/
├── docker-compose.yml               # RTX 3060 GPU default + CPU profile + Redis + Prometheus + Grafana
├── Dockerfile                       # Multi-stage Python 3.12-slim image running as non-root (uid 10001)
├── privoid.example.yaml             # Fully documented gateway, guard, redact, vault & backend config
├── scripts/download_models.py       # Idempotent Hugging Face GGUF downloader
├── scripts/demo/                    # Capture proxy + renderer that produced the README demo GIF
├── src/privoid_gateway/
│   ├── main.py                      # FastAPI app, lifespan, Bearer auth, /v1/*, /health, /ready, /metrics
│   ├── config.py                    # Validated YAML + env-override configuration loader
│   ├── schemas/                     # OpenAI request/response/SSE schemas & domain error envelopes
│   ├── pipeline/                    # GuardService, PIIRedactor, StreamRestorer, ComplexityRouter, Vault
│   ├── backends/                    # OpenAI-compatible & bidirectional Anthropic Messages/SSE backends
│   └── telemetry/                   # PII-scrubbing structlog processor, Prometheus metrics & CostCalculator
├── docs/assets/                     # Adaptive dark/light Privoid.ai brand marks & Grafana telemetry capture
├── deploy/                          # Prometheus scrape config & pre-provisioned 8-panel Grafana dashboard
├── benchmarks/                      # 520-prompt eval harness (eval_cost_savings.py) & Locust load test
└── tests/                           # 61 offline unit & integration tests (>86% pipeline coverage)
```

---

## 🛠️ Local Development & Testing

```bash
# Create Python 3.12+ virtualenv and install dev dependencies
uv sync --extra dev

# Run linter, formatter check, strict static typing, and offline test suite
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
uv run pytest -v --cov=src/privoid_gateway/pipeline --cov-fail-under=85
```

### Re-record the demo GIF

The GIF at the top is rendered from a real run, not mocked. A small proxy sits between the gateway and the local LLM and records what the model receives and streams back:

```bash
uv run python scripts/demo/run_capture.py --config-only
PRIVOID_CONFIG_FILE=./scripts/demo/out/privoid.record.yaml \
  docker compose -f docker-compose.yml -f scripts/demo/compose.record.yml up -d
uv run python scripts/demo/run_capture.py            # writes scripts/demo/out/capture.json
uv run --with pillow python scripts/demo/render_gif.py
```

The renderer replays the captured tokens through the gateway's own `StreamRestorer` and stops if the result differs from what the app actually received.

---

## Contributing

Issues and pull requests are welcome, especially new PII detectors, backend adapters, and benchmark results from other GPUs. If the gateway is useful to you, a ⭐ helps other people find it.

## Running this on regulated data?

[Privoid.ai](https://privoid.ai) builds and benchmarks private AI deployments like this one for teams that can't send data to a third-party API, or want to stop paying frontier prices for routine work. We start with a free cost teardown.

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).

<div align="center">
  <br>
  <strong>Right-Sized AI. Owned by You.</strong><br>
  Built by <strong>Siyam Fahad</strong> at <a href="https://privoid.ai"><strong>Privoid.ai</strong></a> — custom local ML systems, private enterprise deployments, and open-weight privacy & routing models.<br><br>
  <a href="https://privoid.ai">Website</a> · <a href="https://huggingface.co/Privoid-ai">Hugging Face Models</a>
</div>
