"""Integration tests for /health, /ready, /v1/models, and /metrics."""

from __future__ import annotations

import httpx
import respx
from httpx import ASGITransport

from privoid_gateway.config import PrivoidConfig
from privoid_gateway.main import create_app


@respx.mock
async def test_health_ready_models_and_metrics_endpoints(sample_config: PrivoidConfig) -> None:
    respx.get("http://guard.test/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    respx.get("http://redact.test/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )
    respx.get("http://local-llm.test/health").mock(
        return_value=httpx.Response(200, json={"status": "ok"})
    )

    async with httpx.AsyncClient() as upstream_http:
        app = create_app(config=sample_config, http_client=upstream_http)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=ASGITransport(app=app), base_url="http://gateway"
            ) as client,
        ):
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            assert health_resp.json() == {"status": "ok"}

            ready_resp = await client.get("/ready")
            assert ready_resp.status_code == 200
            ready_json = ready_resp.json()
            assert ready_json["status"] == "ready"
            assert ready_json["components"]["guard"] == "healthy"
            assert ready_json["components"]["redact"] == "healthy"
            assert ready_json["components"]["router"] == "heuristic_fallback"
            assert ready_json["components"]["local_llm"] == "healthy"
            assert ready_json["components"]["redis"] == "disabled"

            models_resp = await client.get(
                "/v1/models",
                headers={"Authorization": "Bearer test-privoid-key"},
            )
            assert models_resp.status_code == 200
            model_ids = [m["id"] for m in models_resp.json()["data"]]
            assert model_ids == ["privoid-auto", "privoid-local", "privoid-cloud"]

            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            metrics_text = metrics_resp.text
            assert "privoid_requests_total" in metrics_text
            assert "privoid_injections_blocked_total" in metrics_text
            assert "privoid_pii_entities_redacted_total" in metrics_text
            assert "privoid_stage_duration_seconds" in metrics_text
            assert "privoid_estimated_cost_saved_usd_total" in metrics_text
            assert "privoid_tokens_total" in metrics_text


@respx.mock
async def test_ready_returns_503_when_local_backend_unreachable(
    sample_config: PrivoidConfig,
) -> None:
    respx.get("http://guard.test/health").mock(return_value=httpx.Response(200))
    respx.get("http://redact.test/health").mock(return_value=httpx.Response(200))
    respx.get("http://local-llm.test/health").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )
    respx.get("http://local-llm.test/v1/models").mock(
        side_effect=httpx.ConnectError("Connection refused")
    )

    async with httpx.AsyncClient() as upstream_http:
        app = create_app(config=sample_config, http_client=upstream_http)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=ASGITransport(app=app), base_url="http://gateway"
            ) as client,
        ):
            ready_resp = await client.get("/ready")

    assert ready_resp.status_code == 503
    data = ready_resp.json()
    assert data["status"] == "degraded"
    assert data["components"]["local_llm"] == "unhealthy"
