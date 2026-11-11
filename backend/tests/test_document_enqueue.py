import uuid

import pytest
from sqlalchemy import text

from app.core.config import settings

DOCS = "/api/admin/documents"
CONTENT = b"Refunds are processed within 7 days."


@pytest.fixture(autouse=True)
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)


def upload(client, user, name: str, content: bytes):
    return client.post(
        DOCS, files={"file": (name, content, "application/octet-stream")}, headers=user["headers"]
    )


def reindex_url(doc_id) -> str:
    return f"{DOCS}/{doc_id}/reindex"


async def set_status(engine, doc_id: str, status: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            text("UPDATE documents SET status = :s WHERE id = CAST(:id AS uuid)"),
            {"s": status, "id": doc_id},
        )


async def test_upload_queues_ingestion(client, make_user, enqueued):
    admin = await make_user("a@test.com", role="admin")
    r = await upload(client, admin, "policy.txt", CONTENT)
    assert r.status_code == 201
    assert enqueued == [(uuid.UUID(r.json()["id"]), False)]


async def test_rejected_uploads_queue_nothing(client, make_user, enqueued):
    admin = await make_user("a@test.com", role="admin")
    customer = await make_user("c@test.com")
    assert (await upload(client, admin, "a.txt", CONTENT)).status_code == 201
    assert len(enqueued) == 1

    assert (await upload(client, admin, "b.txt", CONTENT)).status_code == 409  # duplicate
    assert (await upload(client, admin, "x.exe", b"MZ")).status_code == 415
    assert (await upload(client, admin, "bad.pdf", b"not a pdf")).status_code == 422
    assert (await upload(client, customer, "c.txt", b"other content")).status_code == 403
    assert len(enqueued) == 1


async def test_upload_still_succeeds_when_the_queue_is_down(client, make_user, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.admin_documents.enqueue_ingestion", lambda document_id, force=False: False
    )
    admin = await make_user("a@test.com", role="admin")
    r = await upload(client, admin, "policy.txt", CONTENT)
    assert r.status_code == 201
    assert r.json()["status"] == "uploaded"  # the sweeper will pick it up later


async def test_reindex_requires_admin(client, make_user, enqueued):
    admin = await make_user("a@test.com", role="admin")
    customer = await make_user("c@test.com")
    staff = await make_user("s@test.com", role="staff")
    doc_id = (await upload(client, admin, "a.txt", CONTENT)).json()["id"]
    enqueued.clear()

    assert (await client.post(reindex_url(doc_id))).status_code == 401
    assert (await client.post(reindex_url(doc_id), headers=customer["headers"])).status_code == 403
    assert (await client.post(reindex_url(doc_id), headers=staff["headers"])).status_code == 403
    assert enqueued == []


async def test_reindex_unknown_or_malformed_id(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    r = await client.post(reindex_url(uuid.uuid4()), headers=admin["headers"])
    assert r.status_code == 404
    r = await client.post(reindex_url("not-a-uuid"), headers=admin["headers"])
    assert r.status_code == 422


@pytest.mark.parametrize("status", ["failed", "ready", "uploaded"])
async def test_reindex_queues_with_force(client, make_user, engine, enqueued, status):
    admin = await make_user("a@test.com", role="admin")
    doc_id = (await upload(client, admin, "a.txt", CONTENT)).json()["id"]
    await set_status(engine, doc_id, status)
    enqueued.clear()

    r = await client.post(reindex_url(doc_id), headers=admin["headers"])
    assert r.status_code == 202
    assert r.json()["status"] == status  # unchanged until a worker picks it up
    assert enqueued == [(uuid.UUID(doc_id), True)]


async def test_reindex_refuses_a_document_being_processed(client, make_user, engine, enqueued):
    admin = await make_user("a@test.com", role="admin")
    doc_id = (await upload(client, admin, "a.txt", CONTENT)).json()["id"]
    await set_status(engine, doc_id, "processing")
    enqueued.clear()

    r = await client.post(reindex_url(doc_id), headers=admin["headers"])
    assert r.status_code == 409
    assert enqueued == []


async def test_reindex_reports_when_the_queue_is_down(client, make_user, monkeypatch):
    admin = await make_user("a@test.com", role="admin")
    doc_id = (await upload(client, admin, "a.txt", CONTENT)).json()["id"]
    monkeypatch.setattr(
        "app.api.routes.admin_documents.enqueue_ingestion", lambda document_id, force=False: False
    )
    r = await client.post(reindex_url(doc_id), headers=admin["headers"])
    assert r.status_code == 503