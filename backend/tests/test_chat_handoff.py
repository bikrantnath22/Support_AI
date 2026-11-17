from sqlalchemy import text

from app.ai.agents.support_graph import SupportAnswer


async def test_chat_handoff_creates_and_links_ai_ticket(
    client,
    make_user,
    engine,
    monkeypatch,
):
    customer = await make_user("chat-handoff@test.com")
    graph_calls = []
    memory_task_calls = []

    async def fake_retrieve_and_answer(
        question,
        customer_id,
        conversation_history,
    ):
        graph_calls.append(
            (question, customer_id, conversation_history)
        )
        return SupportAnswer(
            content="I have sent this to the support team.",
            citations=[],
            model_name="test-router-handoff",
            needs_handoff=True,
            escalation_reason="user_requested",
            ai_summary="The customer asked to speak with a human representative.",
        )

    def fake_memory_task_delay(*args):
        memory_task_calls.append(args)

    monkeypatch.setattr(
        "app.api.routes.chat._retrieve_and_answer",
        fake_retrieve_and_answer,
    )
    monkeypatch.setattr(
        "app.api.routes.chat.process_chat_turn_memory.delay",
        fake_memory_task_delay,
    )

    session_response = await client.post(
        "/api/chat/sessions",
        json={},
        headers=customer["headers"],
    )
    assert session_response.status_code == 201, session_response.text
    session_id = session_response.json()["id"]

    question = "Please connect me to a human support representative."
    response = await client.post(
        f"/api/chat/sessions/{session_id}/messages",
        json={"content": question},
        headers=customer["headers"],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    ticket_id = body["assistant_message"]["content"].split()[-1].rstrip(".")

    assert body["user_message"]["content"] == question
    assert body["assistant_message"]["model_name"] == "test-router-handoff"
    assert ticket_id in body["assistant_message"]["content"]
    assert graph_calls == [(question, customer["id"], [])]

    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text(
                    """
                    SELECT s.ticket_id, t.status, t.escalation_reason, t.ai_summary
                    FROM chat_sessions AS s
                    JOIN tickets AS t ON t.id = s.ticket_id
                    WHERE s.id = CAST(:session_id AS uuid)
                    """
                ),
                {"session_id": session_id},
            )
        ).mappings().one()

        event = (
            await connection.execute(
                text(
                    """
                    SELECT actor_type, from_value, to_value, note
                    FROM ticket_events
                    WHERE ticket_id = CAST(:ticket_id AS uuid)
                      AND event_type = 'escalated'
                    """
                ),
                {"ticket_id": ticket_id},
            )
        ).mappings().one()

    assert str(row["ticket_id"]) == ticket_id
    assert row["status"] == "pending_assignment"
    assert row["escalation_reason"] == "user_requested"
    assert row["ai_summary"] == (
        "The customer asked to speak with a human representative."
    )

    assert event["actor_type"] == "ai"
    assert event["from_value"] == "open"
    assert event["to_value"] == "pending_assignment"
    assert event["note"] == "user_requested"

    messages_response = await client.get(
        f"/api/chat/sessions/{session_id}/messages",
        headers=customer["headers"],
    )
    assert messages_response.status_code == 200, messages_response.text
    messages = messages_response.json()
    assert {message["role"] for message in messages} == {"user", "assistant"}

    assert len(memory_task_calls) == 1
    assert memory_task_calls[0][0] == session_id