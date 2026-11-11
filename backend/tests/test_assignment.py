import asyncio
from uuid import uuid4

from sqlalchemy import text

TICKETS = "/api/tickets"
QUEUE = "/api/admin/queue"
PAYLOAD = {"subject": "Payment problem", "description": "My payment is not working."}


def assign_url(tid: str) -> str:
    return f"/api/admin/tickets/{tid}/assign"


async def new_ticket(client, customer) -> str:
    r = await client.post(TICKETS, json=PAYLOAD, headers=customer["headers"])
    return r.json()["id"]


async def escalated_ticket(client, customer) -> str:
    tid = await new_ticket(client, customer)
    r = await client.post(f"{TICKETS}/{tid}/escalate", headers=customer["headers"])
    assert r.status_code == 200
    return tid


async def ticket_row(engine, tid: str):
    async with engine.connect() as conn:
        status, assignee = (
            await conn.execute(
                text("SELECT status, assignee_id FROM tickets WHERE id = CAST(:id AS uuid)"),
                {"id": tid},
            )
        ).one()
    return status, (str(assignee) if assignee else None)


async def assignment_events(engine, tid: str):
    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT event_type, actor_type, actor_id, from_value, to_value "
                    "FROM ticket_events WHERE ticket_id = CAST(:id AS uuid) "
                    "AND event_type IN ('assigned', 'status_changed')"
                ),
                {"id": tid},
            )
        ).all()
    events = [(r[0], r[1], str(r[2]) if r[2] else None, r[3], r[4]) for r in rows]
    return sorted(events, key=lambda e: e[0])


async def test_assign_requires_login(client, make_user):
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)
    r = await client.post(assign_url(tid), json={"assignee_id": str(uuid4())})
    assert r.status_code == 401


async def test_customer_cannot_assign(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await escalated_ticket(client, c)
    r = await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=c["headers"])
    assert r.status_code == 403


async def test_staff_cannot_assign(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await escalated_ticket(client, c)
    r = await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=staff["headers"])
    assert r.status_code == 403


async def test_admin_assigns_escalated_ticket(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)

    r = await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=admin["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "in_progress"
    assert r.json()["assignee_id"] == staff["id"]
    assert await ticket_row(engine, tid) == ("in_progress", staff["id"])


async def test_assigned_ticket_leaves_the_queue(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)
    assert len((await client.get(QUEUE, headers=admin["headers"])).json()) == 1

    await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=admin["headers"])
    assert (await client.get(QUEUE, headers=admin["headers"])).json() == []


async def test_cannot_assign_a_ticket_that_was_not_escalated(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)  # still open: the AI is handling it

    r = await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=admin["headers"])
    assert r.status_code == 409
    assert await ticket_row(engine, tid) == ("open", None)


async def test_cannot_assign_twice(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    first = await make_user("s1@test.com", role="staff")
    second = await make_user("s2@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)

    ok = await client.post(assign_url(tid), json={"assignee_id": first["id"]}, headers=admin["headers"])
    again = await client.post(assign_url(tid), json={"assignee_id": second["id"]}, headers=admin["headers"])
    assert ok.status_code == 200
    assert again.status_code == 409
    assert await ticket_row(engine, tid) == ("in_progress", first["id"])  # unchanged


async def test_assignee_must_be_an_active_staff_member(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    a_customer = await make_user("target@test.com")
    another_admin = await make_user("a2@test.com", role="admin")
    inactive = await make_user("gone@test.com", role="staff")
    async with engine.begin() as conn:
        await conn.execute(text("UPDATE users SET is_active = false WHERE email = 'gone@test.com'"))
    tid = await escalated_ticket(client, c)

    for bad_id in (a_customer["id"], another_admin["id"], inactive["id"], str(uuid4())):
        r = await client.post(assign_url(tid), json={"assignee_id": bad_id}, headers=admin["headers"])
        assert r.status_code == 422

    assert await ticket_row(engine, tid) == ("pending_assignment", None)
    assert await assignment_events(engine, tid) == []  # nothing was written


async def test_assign_unknown_ticket_returns_404(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    r = await client.post(assign_url(str(uuid4())), json={"assignee_id": staff["id"]}, headers=admin["headers"])
    assert r.status_code == 404


async def test_assign_validates_the_request(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)

    for body in ({}, {"assignee_id": "not-a-uuid"}):
        r = await client.post(assign_url(tid), json=body, headers=admin["headers"])
        assert r.status_code == 422
    r = await client.post(assign_url("not-a-uuid"), json={"assignee_id": str(uuid4())}, headers=admin["headers"])
    assert r.status_code == 422


async def test_assignment_writes_audit_events(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)
    await client.post(assign_url(tid), json={"assignee_id": staff["id"]}, headers=admin["headers"])

    assert await assignment_events(engine, tid) == [
        ("assigned", "human", admin["id"], None, staff["id"]),
        ("status_changed", "human", admin["id"], "pending_assignment", "in_progress"),
    ]


async def test_concurrent_assignments_only_one_wins(client, make_user, engine):
    admin1 = await make_user("a1@test.com", role="admin")
    admin2 = await make_user("a2@test.com", role="admin")
    staff1 = await make_user("s1@test.com", role="staff")
    staff2 = await make_user("s2@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await escalated_ticket(client, c)

    results = await asyncio.gather(
        client.post(assign_url(tid), json={"assignee_id": staff1["id"]}, headers=admin1["headers"]),
        client.post(assign_url(tid), json={"assignee_id": staff2["id"]}, headers=admin2["headers"]),
    )
    assert sorted(r.status_code for r in results) == [200, 409]

    winner = next(r for r in results if r.status_code == 200).json()["assignee_id"]
    assert await ticket_row(engine, tid) == ("in_progress", winner)
    events = await assignment_events(engine, tid)
    assert [e[0] for e in events] == ["assigned", "status_changed"]  # exactly one of each