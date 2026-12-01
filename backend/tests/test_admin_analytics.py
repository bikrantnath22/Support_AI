from datetime import datetime, timezone
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api.routes import admin_analytics
from app.models.chat_turn_usage import ChatTurnUsage
from app.models.model_usage_event import ModelUsageEvent


MODEL_USAGE = "/api/admin/analytics/model-usage"
TURN_USAGE = "/api/admin/analytics/turn-usage"
GRAFANA_ALERTS = "/api/admin/analytics/grafana-alerts"


async def test_model_usage_includes_estimated_cost(client, make_user, engine):
    admin = await make_user("analytics-admin@example.com", role="admin")
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as session:
        session.add(
            ModelUsageEvent(
                provider="groq",
                model_name="openai/gpt-oss-20b",
                agent_name="critic",
                input_tokens=1000,
                output_tokens=500,
                total_tokens=1500,
                usage_available=True,
                latency_ms=1200,
                success=True,
            )
        )
        await session.commit()

    response = await client.get(MODEL_USAGE, headers=admin["headers"])

    assert response.status_code == 200, response.text
    assert response.json()[0]["estimated_cost_usd"] == pytest.approx(0.000225)


async def test_turn_usage_aggregates_tokens_latency_and_cost(
    client,
    make_user,
    engine,
):
    admin = await make_user("turn-analytics-admin@example.com", role="admin")
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    turn_id = uuid4()
    now = datetime.now(timezone.utc)
    async with session_maker() as session:
        session.add(
            ChatTurnUsage(
                id=turn_id,
                route="knowledge_base",
                outcome="no_handoff",
                latency_ms=1200,
                created_at=now,
            )
        )
        session.add(
            ModelUsageEvent(
                turn_id=turn_id,
                provider="groq",
                model_name="openai/gpt-oss-20b",
                agent_name="grounded_answer",
                input_tokens=1000,
                output_tokens=500,
                total_tokens=1500,
                usage_available=True,
                latency_ms=600,
                success=True,
            )
        )
        await session.commit()

    response = await client.get(TURN_USAGE, headers=admin["headers"])

    assert response.status_code == 200, response.text
    report = response.json()
    assert report["overall"] == {
        "key": "all",
        "turns": 1,
        "turns_with_complete_usage": 1,
        "input_tokens": 1000,
        "output_tokens": 500,
        "total_tokens": 1500,
        "p50_tokens_per_turn": 1500.0,
        "p95_tokens_per_turn": 1500.0,
        "p50_latency_ms": 1200.0,
        "p95_latency_ms": 1200.0,
        "estimated_cost_usd": 0.000225,
    }
    assert report["by_route"][0]["key"] == "knowledge_base"
    assert report["by_outcome"][0]["key"] == "no_handoff"


async def test_grafana_alerts_returns_unconfigured_without_token(
    client,
    make_user,
    monkeypatch,
):
    admin = await make_user("grafana-unconfigured-admin@example.com", role="admin")
    monkeypatch.setattr(admin_analytics.settings, "GRAFANA_API_TOKEN", None)
    monkeypatch.setattr(
        admin_analytics.settings,
        "GRAFANA_PUBLIC_URL",
        "http://localhost:3000",
    )

    response = await client.get(GRAFANA_ALERTS, headers=admin["headers"])

    assert response.status_code == 200, response.text
    assert response.json()["configured"] is False
    assert response.json()["available"] is False
    assert response.json()["grafana_url"] == "http://localhost:3000"
    assert response.json()["alerts"] == []


async def test_grafana_alerts_returns_read_only_rules(
    client,
    make_user,
    monkeypatch,
):
    admin = await make_user("grafana-configured-admin@example.com", role="admin")
    monkeypatch.setattr(
        admin_analytics.settings,
        "GRAFANA_API_TOKEN",
        SecretStr("read-only-test-token"),
    )
    monkeypatch.setattr(
        admin_analytics.settings,
        "GRAFANA_URL",
        "http://grafana:3000/",
    )
    monkeypatch.setattr(
        admin_analytics.settings,
        "GRAFANA_PUBLIC_URL",
        "http://localhost:3000",
    )

    async def fake_fetch(grafana_url: str, api_token: str):
        assert grafana_url == "http://grafana:3000/"
        assert api_token == "read-only-test-token"
        return [
            {
                "uid": "api-down",
                "title": "API unavailable",
                "state": "Firing",
                "health": "OK",
                "lastEvaluationTime": "2026-12-01T08:00:00Z",
                "lastError": None,
                "firing_count": 2,
            },
            {"uid": "request-recording", "title": "Recording", "record": {}},
        ]

    monkeypatch.setattr(
        admin_analytics,
        "_fetch_grafana_alert_rules",
        fake_fetch,
    )

    response = await client.get(GRAFANA_ALERTS, headers=admin["headers"])

    assert response.status_code == 200, response.text
    report = response.json()
    assert report["configured"] is True
    assert report["available"] is True
    assert report["grafana_url"] == "http://localhost:3000"
    assert report["alerts"] == [
        {
            "uid": "api-down",
            "title": "API unavailable",
            "state": "firing",
            "health": "OK",
            "last_evaluation_time": "2026-12-01T08:00:00Z",
            "last_error": None,
            "firing_count": 2,
            "pending_count": 0,
        }
    ]


async def test_grafana_alerts_reports_unavailable_instance(
    client,
    make_user,
    monkeypatch,
):
    admin = await make_user("grafana-down-admin@example.com", role="admin")
    monkeypatch.setattr(
        admin_analytics.settings,
        "GRAFANA_API_TOKEN",
        SecretStr("read-only-test-token"),
    )

    async def unavailable_fetch(_grafana_url: str, _api_token: str):
        raise httpx.ConnectError("Grafana is offline")

    monkeypatch.setattr(
        admin_analytics,
        "_fetch_grafana_alert_rules",
        unavailable_fetch,
    )

    response = await client.get(GRAFANA_ALERTS, headers=admin["headers"])

    assert response.status_code == 200, response.text
    assert response.json()["configured"] is True
    assert response.json()["available"] is False
    assert response.json()["alerts"] == []
