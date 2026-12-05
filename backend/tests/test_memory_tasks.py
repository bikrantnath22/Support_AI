from types import SimpleNamespace
from unittest.mock import Mock
import uuid

from app.memory import language_preferences
from app.workers import memory_tasks


class FakeResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class FakeSession:
    def __init__(self, customer_id, user_content, assistant_id):
        self.customer_id = customer_id
        self.results = iter(
            [
                FakeResult(SimpleNamespace(content=user_content)),
                FakeResult(assistant_id),
            ]
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, model, session_id):
        return SimpleNamespace(customer_id=self.customer_id)

    def execute(self, statement):
        return next(self.results)


def run_memory_task(monkeypatch, message):
    customer_id = uuid.uuid4()
    session_id = uuid.uuid4()
    user_message_id = uuid.uuid4()
    assistant_message_id = uuid.uuid4()

    fake_session = FakeSession(customer_id, message, assistant_message_id)
    monkeypatch.setattr(
        memory_tasks, "SyncSessionLocal", lambda: fake_session
    )

    memory = Mock()
    monkeypatch.setattr(
        "app.memory.client.get_memory", lambda: memory
    )

    result = memory_tasks.process_chat_turn_memory.run(
        str(session_id),
        str(user_message_id),
        str(assistant_message_id),
    )
    return result, memory, str(customer_id)


def test_unrelated_personal_fact_is_not_saved(monkeypatch):
    result, memory, _ = run_memory_task(
        monkeypatch, "I have a pet named Luna."
    )

    assert result == "skipped: not a response preference"
    memory.add.assert_not_called()


def test_response_style_preference_is_saved_without_llm_extraction(monkeypatch):
    message = "Please remember that I prefer concise answers."
    result, memory, customer_id = run_memory_task(monkeypatch, message)

    assert result == "stored"
    memory.add.assert_called_once_with(
        [{"role": "user", "content": message}],
        user_id=customer_id,
        metadata={"source": "support_chat"},
        infer=False,
    )


def test_trigger_reply_instruction_is_saved_without_remember_prefix(monkeypatch):
    message = (
        "When I ask ‘MEM0-FR-731’, reply exactly ‘La mémoire fonctionne’"
    )
    result, memory, customer_id = run_memory_task(monkeypatch, message)

    assert result == "stored"
    memory.add.assert_called_once_with(
        [{"role": "user", "content": message}],
        user_id=customer_id,
        metadata={"source": "support_chat"},
        infer=False,
    )


def test_language_preference_uses_language_helper(monkeypatch):
    saved = []

    monkeypatch.setattr(
        language_preferences,
        "extract_response_language",
        lambda message: "Chinese",
    )
    monkeypatch.setattr(
        language_preferences,
        "strip_response_language_directives",
        lambda message: "",
    )
    monkeypatch.setattr(
        language_preferences,
        "replace_saved_response_language",
        lambda customer_id, language, *, memory: saved.append(
            (customer_id, language)
        ),
    )

    result, memory, customer_id = run_memory_task(
        monkeypatch, "Please reply in Chinese from now on."
    )

    assert result == "stored"
    assert saved == [(customer_id, "Chinese")]
    memory.add.assert_not_called()
