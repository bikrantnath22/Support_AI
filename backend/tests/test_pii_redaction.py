from app.ai.pii_redaction import redact_chat_request, redact_pii


def test_redacts_common_pii():
    text = (
        "Email test@example.com, phone (202) 555-0123, "
        "SSN 123-45-6789, card 4111 1111 1111 1111"
    )

    redacted = redact_pii(text)

    for placeholder in ("[EMAIL]", "[PHONE]", "[SSN]", "[PAYMENT_CARD]"):
        assert placeholder in redacted

    for sensitive_value in (
        "test@example.com",
        "(202) 555-0123",
        "123-45-6789",
        "4111 1111 1111 1111",
    ):
        assert sensitive_value not in redacted

def test_redacts_person_and_address():
    text = (
        "My name is Jordan Lee and I live at "
        "123 Main Street, Springfield, VA 22150. Email test@example.com."
    )

    assert redact_pii(text) == (
        "My name is [PERSON] and I live at [ADDRESS]. Email [EMAIL]."
    )


def test_redacts_chat_request_message():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "My name is Jordan Lee, email test@example.com, "
                    "address 123 Main Street."
                ),
            }
        ]
    }

    redacted = redact_chat_request(payload)

    assert redacted["messages"][0]["content"] == (
        "My name is [PERSON], email [EMAIL], address [ADDRESS]."
    )
