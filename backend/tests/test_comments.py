from uuid import uuid4

from sqlalchemy import text

TICKETS = "/api/tickets"
PAYLOAD = {"subject": "Refund not received", "description": "Order 123, refund pending 10 days"}


async def new_ticket(client, user) -> str:
    r = await client.post(TICKETS, json=PAYLOAD, headers=user["headers"])
    return r.json()["id"]


def comments_url(ticket_id: str) -> str:
    return f"{TICKETS}/{ticket_id}/comments"


async def test_comment_requires_login(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    assert (await client.post(comments_url(tid), json={"body": "hi"})).status_code == 401
    assert (await client.get(comments_url(tid))).status_code == 401


async def test_customer_comments_on_own_ticket(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    r = await client.post(comments_url(tid), json={"body": "Any update?"}, headers=c["headers"])
    assert r.status_code == 201
    body = r.json()
    assert body["body"] == "Any update?"
    assert body["is_internal"] is False
    assert body["ticket_id"] == tid


async def test_comment_records_author(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    r = await client.post(comments_url(tid), json={"body": "Hello"}, headers=c["headers"])
    assert r.json()["author_id"] == c["id"]


async def test_customer_cannot_comment_on_someone_elses_ticket(client, make_user):
    a = await make_user("a@test.com")
    b = await make_user("b@test.com")
    tid = await new_ticket(client, a)
    assert (await client.post(comments_url(tid), json={"body": "hi"}, headers=b["headers"])).status_code == 404
    assert (await client.get(comments_url(tid), headers=b["headers"])).status_code == 404


async def test_unknown_ticket_returns_404(client, make_user):
    c = await make_user("c@test.com")
    url = comments_url(str(uuid4()))
    assert (await client.post(url, json={"body": "hi"}, headers=c["headers"])).status_code == 404
    assert (await client.get(url, headers=c["headers"])).status_code == 404


async def test_customer_cannot_add_internal_note(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)

    r = await client.post(
        comments_url(tid), json={"body": "secret", "is_internal": True}, headers=c["headers"]
    )
    assert r.status_code == 403
    assert (await client.get(comments_url(tid), headers=staff["headers"])).json() == []  # nothing stored


async def test_staff_can_reply_publicly(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    r = await client.post(comments_url(tid), json={"body": "We're on it"}, headers=staff["headers"])
    assert r.status_code == 201
    assert r.json()["is_internal"] is False
    assert r.json()["author_id"] == staff["id"]


async def test_staff_can_add_internal_note(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    r = await client.post(
        comments_url(tid),
        json={"body": "Repeat refund case", "is_internal": True},
        headers=staff["headers"],
    )
    assert r.status_code == 201
    assert r.json()["is_internal"] is True


async def test_customer_does_not_see_internal_notes(client, make_user):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    await client.post(comments_url(tid), json={"body": "Customer message"}, headers=c["headers"])
    await client.post(
        comments_url(tid), json={"body": "Internal only", "is_internal": True}, headers=staff["headers"]
    )
    await client.post(comments_url(tid), json={"body": "Staff reply"}, headers=staff["headers"])

    customer_view = (await client.get(comments_url(tid), headers=c["headers"])).json()
    staff_view = (await client.get(comments_url(tid), headers=staff["headers"])).json()

    assert [x["body"] for x in customer_view] == ["Customer message", "Staff reply"]
    assert all(x["is_internal"] is False for x in customer_view)
    assert [x["body"] for x in staff_view] == ["Customer message", "Internal only", "Staff reply"]


async def test_comments_are_in_chronological_order(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    for text_ in ("first", "second", "third"):
        await client.post(comments_url(tid), json={"body": text_}, headers=c["headers"])
    listed = (await client.get(comments_url(tid), headers=c["headers"])).json()
    assert [x["body"] for x in listed] == ["first", "second", "third"]


async def test_closed_ticket_blocks_customer_but_not_staff(client, make_user, engine):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE tickets SET status = 'closed' WHERE id = CAST(:id AS uuid)"), {"id": tid}
        )

    customer = await client.post(comments_url(tid), json={"body": "Hello?"}, headers=c["headers"])
    staff_note = await client.post(
        comments_url(tid), json={"body": "Closing note", "is_internal": True}, headers=staff["headers"]
    )
    assert customer.status_code == 409
    assert staff_note.status_code == 201


async def test_empty_comment_is_rejected(client, make_user):
    c = await make_user("c@test.com")
    tid = await new_ticket(client, c)
    for bad in ({"body": ""}, {"body": "   "}, {}):
        r = await client.post(comments_url(tid), json=bad, headers=c["headers"])
        assert r.status_code == 422


async def test_comment_writes_audit_event(client, make_user, engine):
    c = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    tid = await new_ticket(client, c)
    await client.post(comments_url(tid), json={"body": "Public"}, headers=c["headers"])
    await client.post(
        comments_url(tid), json={"body": "Private"}, headers=staff["headers"]
    )
    await client.post(
        comments_url(tid), json={"body": "Note", "is_internal": True}, headers=staff["headers"]
    )

    async with engine.connect() as conn:
        rows = (
            await conn.execute(
                text(
                    "SELECT actor_type, to_value, note FROM ticket_events "
                    "WHERE ticket_id = CAST(:id AS uuid) AND event_type = 'comment_added' "
                    "ORDER BY created_at, id"
                ),
                {"id": tid},
            )
        ).all()
    assert [tuple(r) for r in rows] == [
        ("human", "public", None),
        ("human", "public", None),
        ("human", "internal", None),
    ]  # the comment text is never copied into the audit log