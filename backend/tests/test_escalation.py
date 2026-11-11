import asyncio
from uuid import UUID, uuid4

import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.models.ticket import EscalationReason
from app.models.ticket_event import ActorType
from app.models.user import User
from app.services import tickets as ticket_service

TICKETS = "/api/tickets"
PAYLOAD = {"subject": "Refund not received", "description": "Order 123, refund pending 10 days"}


@pytest_asyncio.fixture
async def session(engine):
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as s:
        yield s


async def new_ticket(client, user) -> str:
    r = await client.post(TICKETS, json=PAYLOAD, headers=user["headers"])
    return r.json()["id"]


def escalate_url(tid: str) -> str:
    return f"{TICKETS}/{tid}/escalate"


async def set_status(engine, tid: str, status: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET status = :s WHERE id = CAST(:id AS uuid)"),
            {"s": status, "id": tid},
        )


async def ticket_row(engine, tid: str):
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text(
                    "SELECT status, escalated_at, escalation_reason, ai_summary "
                    "FROM tickets WHERE id = CAST(:id AS uuid)"
                ),
                {"id": tid},
            )
        ).one()


async def escalation_events(engine, tid: str):
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT actor_type, actor_id, from_value, to_value, note "
                    "FROM ticket_events "
                    "WHERE ticket_id = CAST(:id AS uuid) AND event_type = 'escalated' "
                    "ORDER BY created_at, id"
                ),
                {"id": tid},
            )
        ).all()
    return [(r[0], str(r[1]) if r[1] else None, r[2], r[3], r[4]) for r in rows]


async def test_escalate_requires_login(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    assert (await client.post(escalate_url(tid))).status_code == 401


async def test_customer_escalates_own_ticket(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    r = await client.post(escalate_url(tid), headers=c["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "pending_assignment"


async def test_customer_cannot_escalate_someone_elses_ticket(client, make_user, engine):
    a = await make_user("a@test.com")
    b = await make_user("b@test.com")
    tid = await new_ticket(client, a)
    assert (await client.post(escalate_url(tid), headers=b["headers"])).status_code == 404
    assert (await ticket_row(engine, tid))[0] == "open"


async def test_escalate_unknown_ticket_returns_404(client, make_user):
    c = await make_user("c@test.com")
    r = await client.post(escalate_url(str(uuid4())), headers=c["headers"])
    assert r.status_code == 404


async def test_escalation_stores_handoff_fields(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await client.post(escalate_url(tid), headers=c["headers"])

    status, escalated_at, reason, summary = await ticket_row(engine, tid)
    assert status == "pending_assignment"
    assert escalated_at is not None
    assert reason == "user_requested"
    assert summary is None  # customers can't write the AI's briefing


async def test_escalation_writes_audit_event(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await client.post(escalate_url(tid), headers=c["headers"])
    assert await escalation_events(engine, tid) == [
        ("human", c["id"], "open", "pending_assignment", "user_requested")
    ]


async def test_escalation_is_idempotent(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    first = await client.post(escalate_url(tid), headers=c["headers"])
    escalated_at = (await ticket_row(engine, tid))[1]

    second = await client.post(escalate_url(tid), headers=c["headers"])
    assert first.status_code == second.status_code == 200
    assert (await ticket_row(engine, tid))[1] == escalated_at  # unchanged
    assert len(await escalation_events(engine, tid)) == 1


async def test_no_change_when_a_human_already_owns_the_ticket(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await set_status(engine, tid, "in_progress")

    r = await client.post(escalate_url(tid), headers=c["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "in_progress"
    assert await escalation_events(engine, tid) == []
    assert (await ticket_row(engine, tid))[2] is None


async def test_cannot_escalate_resolved_or_closed_ticket(client, make_user, engine):
    c = await make_user("c@test.com")
    for state in ("resolved", "closed"):
        tid = await new_ticket(client, c)
        await set_status(engine, tid, state)
        r = await client.post(escalate_url(tid), headers=c["headers"])
        assert r.status_code == 409
        assert (await ticket_row(engine, tid))[0] == state


async def test_escalation_from_waiting_customer(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await set_status(engine, tid, "waiting_customer")

    r = await client.post(escalate_url(tid), headers=c["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "pending_assignment"
    events = await escalation_events(engine, tid)
    assert events[0][2] == "waiting_customer"


async def test_staff_can_escalate(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    r = await client.post(escalate_url(tid), headers=staff["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "pending_assignment"


async def test_ai_escalation_stores_summary_and_reason(client, make_user, engine, session):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    customer = await session.get(User, UUID(c["id"]))

    ticket = await ticket_service.escalate_ticket(
        session,
        customer,
        UUID(tid),
        EscalationReason.low_confidence,
        "Customer asks about a refund after 10 days; no matching policy found.",
        ActorType.ai,
    )
    assert ticket.status.value == "pending_assignment"

    row = await ticket_row(engine, tid)
    assert row[2] == "low_confidence"
    assert row[3].startswith("Customer asks about a refund")
    assert await escalation_events(engine, tid) == [
        ("ai", None, "open", "pending_assignment", "low_confidence")
    ]


async def test_concurrent_escalations_write_one_event(client, make_user, engine):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)

    results = await asyncio.gather(
        client.post(escalate_url(tid), headers=c["headers"]),
        client.post(escalate_url(tid), headers=c["headers"]),
    )
    assert [r.status_code for r in results] == [200, 200]
    assert len(await escalation_events(engine, tid)) == 1