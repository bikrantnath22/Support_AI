import hashlib
from uuid import uuid4

import pytest
from sqlalchemy import text

from app.core.config import settings

DOCS = "/api/admin/documents"
CONTENT = b"Refunds are processed within 7 days."


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    """Every test writes into its own temp folder, never into real storage."""
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    return tmp_path


def upload(client, user, name: str, content: bytes):
    return client.post(
        DOCS, files={"file": (name, content, "application/octet-stream")}, headers=user["headers"]
    )


async def test_upload_requires_login(client):
    r = await client.post(DOCS, files={"file": ("a.txt", CONTENT, "text/plain")})
    assert r.status_code == 401


async def test_only_admin_can_upload(client, make_user, upload_dir):
    customer = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    assert (await upload(client, customer, "a.txt", CONTENT)).status_code == 403
    assert (await upload(client, staff, "a.txt", CONTENT)).status_code == 403
    assert list(upload_dir.iterdir()) == []


async def test_admin_uploads_text_file(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    r = await upload(client, admin, "refund-policy.txt", CONTENT)
    assert r.status_code == 201
    d = r.json()
    assert d["filename"] == "refund-policy.txt"
    assert d["file_type"] == "txt"
    assert d["size_bytes"] == len(CONTENT)
    assert d["status"] == "uploaded"
    assert d["chunk_count"] == 0
    assert d["error_message"] is None
    assert d["uploaded_by"] == admin["id"]
    assert "storage_path" not in d
    assert "content_hash" not in d


async def test_file_is_stored_under_a_safe_name(client, make_user, engine, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    d = (await upload(client, admin, "refund-policy.txt", CONTENT)).json()

    files = list(upload_dir.iterdir())
    assert [f.name for f in files] == [f"{d['id']}.txt"]
    assert files[0].read_bytes() == CONTENT

    async with engine.connect() as conn:
        row = (await conn.execute(text("SELECT content_hash, storage_path FROM documents"))).one()
    assert row[0] == hashlib.sha256(CONTENT).hexdigest()
    assert row[1] == f"{d['id']}.txt"


async def test_all_supported_types_are_accepted(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    samples = {
        "policy.pdf": b"%PDF-1.4\n%fake pdf body",
        "guide.docx": b"PK\x03\x04fake docx body",
        "notes.md": b"# Title\n\nSome text",
        "faq.txt": b"Q: How do I reset my password?",
    }
    for name, content in samples.items():
        r = await upload(client, admin, name, content)
        assert r.status_code == 201, name
        assert r.json()["file_type"] == name.rsplit(".", 1)[1]


async def test_unsupported_types_are_rejected(client, make_user, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    for name, content in (("malware.exe", b"MZ\x90\x00"), ("README", b"text"), ("archive.zip", b"PK\x03\x04")):
        r = await upload(client, admin, name, content)
        assert r.status_code == 415, name
    assert list(upload_dir.iterdir()) == []


async def test_empty_file_is_rejected(client, make_user, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    r = await upload(client, admin, "empty.txt", b"")
    assert r.status_code == 422
    assert list(upload_dir.iterdir()) == []


async def test_oversized_file_is_rejected(client, make_user, monkeypatch, upload_dir):
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    admin = await make_user("a@test.com", role="admin")
    r = await upload(client, admin, "big.txt", b"a" * (1024 * 1024 + 1))
    assert r.status_code == 413
    assert list(upload_dir.iterdir()) == []
    assert (await client.get(DOCS, headers=admin["headers"])).json() == []


async def test_content_must_match_type(client, make_user, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    cases = (
        ("fake.pdf", b"just plain text"),
        ("fake.docx", b"not a zip file"),
        ("fake.txt", b"\xff\xfe\x00\x01"),
    )
    for name, content in cases:
        r = await upload(client, admin, name, content)
        assert r.status_code == 422, name
    assert list(upload_dir.iterdir()) == []
    assert (await client.get(DOCS, headers=admin["headers"])).json() == []


async def test_duplicate_content_is_rejected(client, make_user, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    first = await upload(client, admin, "a.txt", b"same content")
    second = await upload(client, admin, "b.txt", b"same content")  # different name, same bytes
    assert first.status_code == 201
    assert second.status_code == 409
    assert first.json()["id"] in second.json()["detail"]
    assert len((await client.get(DOCS, headers=admin["headers"])).json()) == 1
    assert len(list(upload_dir.iterdir())) == 1


async def test_path_in_filename_is_stripped(client, make_user, upload_dir):
    admin = await make_user("a@test.com", role="admin")
    r1 = await upload(client, admin, "../../evil.txt", b"one")
    r2 = await upload(client, admin, "..\\..\\evil2.txt", b"two")
    assert r1.json()["filename"] == "evil.txt"
    assert r2.json()["filename"] == "evil2.txt"
    stored = [f for f in upload_dir.rglob("*") if f.is_file()]
    assert len(stored) == 2
    assert all(f.parent == upload_dir for f in stored)


async def test_list_documents(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    customer = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    for i in range(3):
        await upload(client, admin, f"doc{i}.txt", f"content {i}".encode())

    listed = (await client.get(DOCS, headers=admin["headers"])).json()
    assert [d["filename"] for d in listed] == ["doc2.txt", "doc1.txt", "doc0.txt"]  # newest first

    page = (await client.get(DOCS, params={"limit": 2, "offset": 2}, headers=admin["headers"])).json()
    assert [d["filename"] for d in page] == ["doc0.txt"]

    assert (await client.get(DOCS)).status_code == 401
    assert (await client.get(DOCS, headers=customer["headers"])).status_code == 403
    assert (await client.get(DOCS, headers=staff["headers"])).status_code == 403
    assert (await client.get(DOCS, params={"limit": 0}, headers=admin["headers"])).status_code == 422


async def test_get_document(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    customer = await make_user("c@test.com")
    created = (await upload(client, admin, "a.txt", CONTENT)).json()

    r = await client.get(f"{DOCS}/{created['id']}", headers=admin["headers"])
    assert r.status_code == 200
    assert r.json()["id"] == created["id"]

    assert (await client.get(f"{DOCS}/{uuid4()}", headers=admin["headers"])).status_code == 404
    assert (await client.get(f"{DOCS}/not-a-uuid", headers=admin["headers"])).status_code == 422
    assert (await client.get(f"{DOCS}/{created['id']}", headers=customer["headers"])).status_code == 403