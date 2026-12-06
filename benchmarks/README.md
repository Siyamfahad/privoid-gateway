# Privoid Gateway Benchmarks

This directory contains reproducible load-testing and cost/latency evaluation harnesses for `privoid-gateway`.

## 1. Reproducible 500+ Prompt Cost & Privacy Benchmark (`eval_cost_savings.py`)

Evaluates local-vs-cloud routing split, prompt-injection catch rate, reversible PII redaction counts, p50/p95/p99 pipeline overhead, and USD saved per 100,000 requests.

### Run against a live Docker stack (RTX 3060 / CPU)
```bash
uv run python benchmarks/eval_cost_savings.py \
  --gateway-url http://localhost:8000 \
  --num-prompts 520 \
  --concurrency 16
```

### Run offline / in-process pipeline overhead benchmark
```bash
uv run python benchmarks/eval_cost_savings.py --in-process --num-prompts 520
```

### Run with a Hugging Face dataset or custom JSONL
```bash
uv run --extra benchmarks python benchmarks/eval_cost_savings.py \
  --hf-dataset lmsys/lmsys-chat-1m \
  --hf-split train \
  --num-prompts 600
```

Reports are written to `benchmarks/results/eval_report.json` and `benchmarks/results/eval_report.md`.

---

## 2. Concurrency Load Testing (`locustfile.py`)

Simulates mixed production traffic across 4 workload profiles (short FAQs, PII-heavy SSE streams, complex hybrid reasoning prompts, and adversarial prompt-injection attempts).

### Install benchmark extras
```bash
uv sync --extra benchmarks
```

### Run 10 / 50 / 100 concurrent user tiers
```bash
# 10 concurrent users
uv run locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless -u 10 -r 5 -t 1m

# 50 concurrent users
uv run locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 2m

# 100 concurrent users
uv run locust -f benchmarks/locustfile.py --host http://localhost:8000 --headless -u 100 -r 20 -t 3m
```
