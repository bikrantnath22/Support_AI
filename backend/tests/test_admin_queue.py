from sqlalchemy import text

TICKETS = "/api/tickets"
QUEUE = "/api/admin/queue"
PAYLOAD = {"subject": "Refund not received", "description": "Order 123, refund pending 10 days"}


async def new_ticket(client, user, subject: str = "Refund not received") -> str:
    r = await client.post(TICKETS, json={**PAYLOAD, "subject": subject}, headers=user["headers"])
    return r.json()["id"]


async def escalate(client, user, tid: str) -> None:
    r = await client.post(f"{TICKETS}/{tid}/escalate", headers=user["headers"])
    assert r.status_code == 200


async def test_queue_requires_login(client):
    assert (await client.get(QUEUE)).status_code == 401


async def test_customer_cannot_view_queue(client, make_user):
    c = await make_user("c@test.com")
    assert (await client.get(QUEUE, headers=c["headers"])).status_code == 403


async def test_staff_cannot_view_queue(client, make_user):
    staff = await make_user("s@test.com", role="staff")
    assert (await client.get(QUEUE, headers=staff["headers"])).status_code == 403


async def test_queue_is_empty_by_default(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    r = await client.get(QUEUE, headers=admin["headers"])
    assert r.status_code == 200
    assert r.json() == []


async def test_queue_lists_only_pending_assignment(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    await new_ticket(client, c, "Still open")
    escalated = await new_ticket(client, c, "Needs a human")
    await escalate(client, c, escalated)

    r = await client.get(QUEUE, headers=admin["headers"])
    assert [t["id"] for t in r.json()] == [escalated]


async def test_queue_is_oldest_escalation_first(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    first_created = await new_ticket(client, c, "Created first")
    second_created = await new_ticket(client, c, "Created second")
    # escalate in the opposite order: the queue follows escalation time, not creation time
    await escalate(client, c, second_created)
    await escalate(client, c, first_created)

    r = await client.get(QUEUE, headers=admin["headers"])
    assert [t["id"] for t in r.json()] == [second_created, first_created]


async def test_queue_shows_handoff_context(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await escalate(client, c, tid)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET ai_summary = :s WHERE id = CAST(:id AS uuid)"),
            {"s": "Customer waiting 10 days for a refund; no matching policy found.", "id": tid},
        )

    item = (await client.get(QUEUE, headers=admin["headers"])).json()[0]
    assert item["id"] == tid
    assert item["customer_id"] == c["id"]
    assert item["customer_email"] == "c@test.com"
    assert item["customer_name"] is None
    assert item["escalation_reason"] == "user_requested"
    assert item["ai_summary"].startswith("Customer waiting 10 days")
    assert item["escalated_at"] is not None
    assert item["subject"] == "Refund not received"


async def test_ticket_leaves_queue_when_taken(client, make_user, engine):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    await escalate(client, c, tid)
    assert len((await client.get(QUEUE, headers=admin["headers"])).json()) == 1

    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET status = 'in_progress' WHERE id = CAST(:id AS uuid)"),
            {"id": tid},
        )
    assert (await client.get(QUEUE, headers=admin["headers"])).json() == []


async def test_queue_pagination(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    c = await make_user("c@test.com")
    for i in range(3):
        tid = await new_ticket(client, c, f"Ticket {i}")
        await escalate(client, c, tid)

    page1 = (await client.get(QUEUE, params={"limit": 2}, headers=admin["headers"])).json()
    page2 = (await client.get(QUEUE, params={"limit": 2, "offset": 2}, headers=admin["headers"])).json()
    assert len(page1) == 2
    assert len(page2) == 1
    assert not {t["id"] for t in page1} & {t["id"] for t in page2}


async def test_queue_rejects_invalid_pagination(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    for params in ({"limit": 0}, {"limit": 101}, {"offset": -1}):
        r = await client.get(QUEUE, params=params, headers=admin["headers"])
        assert r.status_code == 422