from sqlalchemy import text

TICKETS = "/api/tickets"
PAYLOAD = {"subject": "Refund not received", "description": "Order 123, refund pending 10 days"}


async def test_create_requires_login(client):
    assert (await client.post(TICKETS, json=PAYLOAD)).status_code == 401


async def test_create_ticket_defaults(client, make_user):
    c = await make_user("c@test.com")
    r = await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "open"
    assert body["priority"] == "medium"
    assert body["customer_id"] == c["id"]
    assert body["assignee_id"] is None


async def test_create_ignores_client_supplied_fields(client, make_user):
    c = await make_user("c@test.com")
    other = await make_user("o@test.com")
    r = await client.post(
        TICKETS,
        json={
            **PAYLOAD,
            "priority": "urgent",
            "status": "resolved",
            "customer_id": other["id"],
            "assignee_id": other["id"],
        },
        headers=c["headers"],
    )
    assert r.status_code == 201
    body = r.json()
    assert body["priority"] == "medium"
    assert body["status"] == "open"
    assert body["customer_id"] == c["id"]
    assert body["assignee_id"] is None


async def test_create_validates_input(client, make_user):
    c = await make_user("c@test.com")
    too_short = await client.post(
        TICKETS, json={"subject": "hi", "description": "ok then"}, headers=c["headers"]
    )
    missing = await client.post(TICKETS, json={"subject": "Valid subject"}, headers=c["headers"])
    assert too_short.status_code == 422
    assert missing.status_code == 422


async def test_create_writes_audit_event(client, make_user, engine):
    c = await make_user("c@test.com")
    ticket_id = (await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])).json()["id"]

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT event_type, actor_type, to_value FROM ticket_events "
                    "WHERE ticket_id = CAST(:id AS uuid)"
                ),
                {"id": ticket_id},
            )
        ).all()
    assert [tuple(r) for r in rows] == [("created", "human", "open")]


async def test_response_hides_internal_fields(client, make_user):
    c = await make_user("c@test.com")
    body = (await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])).json()
    assert "ai_summary" not in body
    assert "escalation_reason" not in body


async def test_list_requires_login(client):
    assert (await client.get(TICKETS)).status_code == 401


async def test_customer_lists_only_own_tickets(client, make_user):
    a = await make_user("a@test.com")
    b = await make_user("b@test.com")
    await client.post(TICKETS, json=PAYLOAD, headers=a["headers"])
    await client.post(TICKETS, json=PAYLOAD, headers=a["headers"])
    await client.post(TICKETS, json=PAYLOAD, headers=b["headers"])

    mine = (await client.get(TICKETS, headers=a["headers"])).json()
    assert len(mine) == 2
    assert all(t["customer_id"] == a["id"] for t in mine)


async def test_staff_and_admin_list_all_tickets(client, make_user):
    a = await make_user("a@test.com")
    b = await make_user("b@test.com")
    staff = await make_user("s@test.com", role="staff")
    admin = await make_user("adm@test.com", role="admin")
    await client.post(TICKETS, json=PAYLOAD, headers=a["headers"])
    await client.post(TICKETS, json=PAYLOAD, headers=b["headers"])

    assert len((await client.get(TICKETS, headers=staff["headers"])).json()) == 2
    assert len((await client.get(TICKETS, headers=admin["headers"])).json()) == 2


async def test_filter_by_status(client, make_user, engine):
    c = await make_user("c@test.com")
    first = (await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])).json()
    await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])

    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET status = 'resolved' WHERE id = CAST(:id AS uuid)"),
            {"id": first["id"]},
        )

    resolved = (await client.get(TICKETS, params={"status": "resolved"}, headers=c["headers"])).json()
    open_ = (await client.get(TICKETS, params={"status": "open"}, headers=c["headers"])).json()
    assert [t["id"] for t in resolved] == [first["id"]]
    assert len(open_) == 1


async def test_pagination(client, make_user):
    c = await make_user("c@test.com")
    for _ in range(3):
        await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])

    page1 = (await client.get(TICKETS, params={"limit": 2}, headers=c["headers"])).json()
    page2 = (await client.get(TICKETS, params={"limit": 2, "offset": 2}, headers=c["headers"])).json()
    assert len(page1) == 2
    assert len(page2) == 1
    assert not {t["id"] for t in page1} & {t["id"] for t in page2}


async def test_invalid_pagination_is_rejected(client, make_user):
    c = await make_user("c@test.com")
    assert (await client.get(TICKETS, params={"limit": 0}, headers=c["headers"])).status_code == 422
    assert (await client.get(TICKETS, params={"limit": 101}, headers=c["headers"])).status_code == 422
    assert (await client.get(TICKETS, params={"offset": -1}, headers=c["headers"])).status_code == 422


async def test_customer_can_get_own_ticket(client, make_user):
    c = await make_user("c@test.com")
    created = (await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])).json()
    r = await client.get(f"{TICKETS}/{created['id']}", headers=c["headers"])
    assert r.status_code == 200
    assert r.json()["id"] == created["id"]


async def test_customer_cannot_get_someone_elses_ticket(client, make_user):
    a = await make_user("a@test.com")
    b = await make_user("b@test.com")
    created = (await client.post(TICKETS, json=PAYLOAD, headers=a["headers"])).json()
    r = await client.get(f"{TICKETS}/{created['id']}", headers=b["headers"])
    assert r.status_code == 404  # 404, not 403: don't reveal that it exists


async def test_staff_can_get_any_ticket(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    created = (await client.post(TICKETS, json=PAYLOAD, headers=c["headers"])).json()
    r = await client.get(f"{TICKETS}/{created['id']}", headers=staff["headers"])
    assert r.status_code == 200


async def test_unknown_ticket_returns_404(client, make_user):
    from uuid import uuid4

    c = await make_user("c@test.com")
    assert (await client.get(f"{TICKETS}/{uuid4()}", headers=c["headers"])).status_code == 404


async def test_malformed_ticket_id_returns_422(client, make_user):
    c = await make_user("c@test.com")
    assert (await client.get(f"{TICKETS}/not-a-uuid", headers=c["headers"])).status_code == 422