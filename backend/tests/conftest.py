import pytest
from argon2 import PasswordHasher
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import security

from sqlalchemy import text  # already imported; keep a single copy
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app import models  # noqa: F401  (registers every table with Base)
from app.core.config import settings
from app.db.base import Base
from app.db.session import get_db
from app.main import app as fastapi_app

TEST_DB = "supportai_test"


class _FakeRateLimitRedis:
    def __init__(self):
        self.counts = {}
        self.values = {}
        self.expirations = {}
        self.fail_reads = False
        self.fail_writes = False

    async def eval(self, script, numkeys, key, window_seconds):
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        return [count, window_seconds]

    async def get(self, key):
        if self.fail_reads:
            raise RedisConnectionError("Redis read unavailable")
        return self.values.get(key)

    async def set(self, key, value, *, ex):
        if self.fail_writes:
            raise RedisConnectionError("Redis write unavailable")
        self.values[key] = value
        self.expirations[key] = ex
        return True


def test_database_url() -> URL:
    return settings.database_url.set(database=TEST_DB)


@pytest_asyncio.fixture(scope="session")
async def engine():
    eng = create_async_engine(test_database_url(), poolclass=NullPool)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture(autouse=True)
async def clean_tables(engine):
    yield
    async with engine.begin() as conn:
        names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
        await conn.execute(text(f"TRUNCATE {names} RESTART IDENTITY CASCADE"))


@pytest_asyncio.fixture
async def client(engine, monkeypatch):
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async def override_get_db():
        async with session_maker() as session:
            yield session

    fastapi_app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(
        fastapi_app.state,
        "rate_limit_redis",
        _FakeRateLimitRedis(),
        raising=False,
    )
    transport = ASGITransport(app=fastapi_app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    fastapi_app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def make_user(client, engine):
    """Register a user, optionally set their role directly in the DB, return id + auth headers."""

    async def _make(email: str, role: str = "customer") -> dict:
        r = await client.post(
            "/api/auth/register", json={"email": email, "password": "Password123"}
        )
        assert r.status_code == 201, r.text
        user_id = r.json()["id"]

        if role != "customer":
            async with engine.begin() as conn:
                await conn.execute(
                    text("UPDATE users SET role = :role WHERE email = :email"),
                    {"role": role, "email": email},
                )

        login = await client.post(
            "/api/auth/login", data={"username": email, "password": "Password123"}
        )
        token = login.json()["access_token"]
        return {"id": user_id, "headers": {"Authorization": f"Bearer {token}"}}

    return _make

@pytest.fixture(scope="session", autouse=True)
def fast_password_hashing():
    """Tests only: cheap Argon2 settings. Production keeps the secure defaults."""
    security._hasher = PasswordHasher(time_cost=1, memory_cost=1024, parallelism=1)


@pytest.fixture(autouse=True)
def enqueued(monkeypatch):
    """No test talks to Redis. The list records every (document_id, force) the API tried to queue."""
    calls: list[tuple] = []

    def fake_enqueue(document_id, force=False):
        calls.append((document_id, force))
        return True

    monkeypatch.setattr("app.api.routes.admin_documents.enqueue_ingestion", fake_enqueue)
    return calls
