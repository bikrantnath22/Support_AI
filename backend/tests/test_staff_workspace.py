from uuid import uuid4

from sqlalchemy import text

TICKETS = "/api/tickets"
PAYLOAD = {"subject": "Payment problem", "description": "My payment is not working."}


def detail_url(tid: str) -> str:
    return f"/api/staff/tickets/{tid}"


def resolve_url(tid: str) -> str:
    return f"/api/staff/tickets/{tid}/resolve"


async def new_ticket(client, customer) -> str:
    return (await client.post(TICKETS, json=PAYLOAD, headers=customer["headers"])).json()["id"]


async def assigned_ticket(client, customer, admin, staff) -> str:
    tid = await new_ticket(client, customer)
    await client.post(f"{TICKETS}/{tid}/escalate", headers=customer["headers"])
    r = await client.post(
        f"/api/admin/tickets/{tid}/assign",
        json={"assignee_id": staff["id"]},
        headers=admin["headers"],
    )
    assert r.status_code == 200
    return tid


async def ticket_status(engine, tid: str) -> str:
    async with engine.connect() as conn:
        return (
            await conn.execute(
                text("SELECT status FROM tickets WHERE id = CAST(:id AS uuid)"), {"id": tid}
            )
        ).scalar_one()


async def test_my_tickets_filter(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    s1 = await make_user("s1@test.com", role="staff")
    s2 = await make_user("s2@test.com", role="staff")
    c = await make_user("c@test.com")
    mine = await assigned_ticket(client, c, admin, s1)
    await assigned_ticket(client, c, admin, s2)
    await new_ticket(client, c)  # unassigned

    r = await client.get(TICKETS, params={"assignee": "me"}, headers=s1["headers"])
    assert [t["id"] for t in r.json()] == [mine]
    assert len((await client.get(TICKETS, headers=s1["headers"])).json()) == 3  # unfiltered: all


async def test_assignee_me_is_empty_for_customers(client, make_user):
    c = await make_user("c@test.com")
    await new_ticket(client, c)
    r = await client.get(TICKETS, params={"assignee": "me"}, headers=c["headers"])
    assert r.status_code == 200
    assert r.json() == []


async def test_assignee_filter_validates_value(client, make_user):
    s = await make_user("s@test.com", role="staff")
    r = await client.get(TICKETS, params={"assignee": "everyone"}, headers=s["headers"])
    assert r.status_code == 422


async def test_staff_detail_requires_staff(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    assert (await client.get(detail_url(tid))).status_code == 401
    assert (await client.get(detail_url(tid), headers=c["headers"])).status_code == 403


async def test_staff_detail_shows_full_context(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await assigned_ticket(client, c, admin, staff)
    await client.post(
        f"{TICKETS}/{tid}/comments", json={"body": "Customer note"}, headers=c["headers"]
    )
    await client.post(
        f"{TICKETS}/{tid}/comments",
        json={"body": "Internal only", "is_internal": True},
        headers=staff["headers"],
    )
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET ai_summary = 'AI tried the refund policy' WHERE id = CAST(:id AS uuid)"),
            {"id": tid},
        )

    r = await client.get(detail_url(tid), headers=staff["headers"])
    assert r.status_code == 200
    d = r.json()
    assert d["customer_email"] == "c@test.com"
    assert d["assignee_id"] == staff["id"]
    assert d["escalation_reason"] == "user_requested"
    assert d["ai_summary"] == "AI tried the refund policy"
    assert [x["body"] for x in d["comments"]] == ["Customer note", "Internal only"]
    assert d["comments"][1]["is_internal"] is True
    assert {e["event_type"] for e in d["events"]} == {
        "created", "escalated", "assigned", "status_changed", "comment_added"
    }
    assert len(d["events"]) == 6


async def test_staff_detail_unknown_or_malformed_id(client, make_user):
    staff = await make_user("s@test.com", role="staff")
    assert (await client.get(detail_url(str(uuid4())), headers=staff["headers"])).status_code == 404
    assert (await client.get(detail_url("not-a-uuid"), headers=staff["headers"])).status_code == 422


async def test_assignee_resolves_ticket(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await assigned_ticket(client, c, admin, staff)

    r = await client.post(resolve_url(tid), headers=staff["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "resolved"
    assert await ticket_status(engine, tid) == "resolved"

    # the customer sees the new status
    mine = await client.get(f"{TICKETS}/{tid}", headers=c["headers"])
    assert mine.json()["status"] == "resolved"

    # audit trail: the resolution is recorded
    events = (await client.get(detail_url(tid), headers=staff["headers"])).json()["events"]
    resolved = [e for e in events if e["to_value"] == "resolved"]
    assert len(resolved) == 1
    assert resolved[0]["from_value"] == "in_progress"
    assert resolved[0]["actor_id"] == staff["id"]


async def test_other_staff_cannot_resolve(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    owner = await make_user("s1@test.com", role="staff")
    other = await make_user("s2@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await assigned_ticket(client, c, admin, owner)

    r = await client.post(resolve_url(tid), headers=other["headers"])
    assert r.status_code == 403
    assert await ticket_status(engine, tid) == "in_progress"


async def test_admin_can_resolve_any_ticket_in_progress(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await assigned_ticket(client, c, admin, staff)
    r = await client.post(resolve_url(tid), headers=admin["headers"])
    assert r.status_code == 200
    assert r.json()["status"] == "resolved"


async def test_cannot_resolve_in_the_wrong_state(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")

    open_ticket = await new_ticket(client, c)
    pending = await new_ticket(client, c)
    await client.post(f"{TICKETS}/{pending}/escalate", headers=c["headers"])
    closed = await assigned_ticket(client, c, admin, staff)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET status = 'closed' WHERE id = CAST(:id AS uuid)"), {"id": closed}
        )
    done = await assigned_ticket(client, c, admin, staff)
    await client.post(resolve_url(done), headers=staff["headers"])

    for tid in (open_ticket, pending, closed, done):  # done = resolving twice
        r = await client.post(resolve_url(tid), headers=admin["headers"])
        assert r.status_code == 409
    assert await ticket_status(engine, open_ticket) == "open"
    assert await ticket_status(engine, pending) == "pending_assignment"


async def test_resolve_requires_staff(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    staff = await make_user("s@test.com", role="staff")
    c = await make_user("c@test.com")
    tid = await assigned_ticket(client, c, admin, staff)
    assert (await client.post(resolve_url(tid))).status_code == 401
    assert (await client.post(resolve_url(tid), headers=c["headers"])).status_code == 403


async def test_resolve_unknown_ticket_returns_404(client, make_user):
    staff = await make_user("s@test.com", role="staff")
    r = await client.post(resolve_url(str(uuid4())), headers=staff["headers"])
    assert r.status_code == 404