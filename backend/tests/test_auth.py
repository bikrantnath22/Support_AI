from sqlalchemy import text

from app.core.security import decode_access_token, token_revocation_key
from app.main import app as fastapi_app

REGISTER = "/api/auth/register"
LOGIN = "/api/auth/login"
LOGOUT = "/api/auth/logout"
ME = "/api/auth/me"
PW = "Password123"


async def test_register_creates_customer(client):
    r = await client.post(REGISTER, json={"email": "a@test.com", "password": PW, "full_name": "A"})
    assert r.status_code == 201
    body = r.json()
    assert body["email"] == "a@test.com"
    assert body["role"] == "customer"
    assert "password" not in body
    assert "hashed_password" not in body


async def test_register_ignores_client_supplied_role(client):
    r = await client.post(REGISTER, json={"email": "evil@test.com", "password": PW, "role": "admin"})
    assert r.status_code == 201
    assert r.json()["role"] == "customer"


async def test_register_duplicate_email_conflicts(client):
    payload = {"email": "dup@test.com", "password": PW}
    assert (await client.post(REGISTER, json=payload)).status_code == 201
    assert (await client.post(REGISTER, json=payload)).status_code == 409
    upper = await client.post(REGISTER, json={"email": "DUP@test.com", "password": PW})
    assert upper.status_code == 409


async def test_register_rejects_short_password(client):
    r = await client.post(REGISTER, json={"email": "s@test.com", "password": "short"})
    assert r.status_code == 422


async def test_login_returns_token(client):
    await client.post(REGISTER, json={"email": "l@test.com", "password": PW})
    r = await client.post(LOGIN, data={"username": "l@test.com", "password": PW})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer"
    token = r.json()["access_token"]
    assert token
    assert decode_access_token(token)["jti"]


async def test_login_wrong_password_is_rejected(client):
    await client.post(REGISTER, json={"email": "w@test.com", "password": PW})
    r = await client.post(LOGIN, data={"username": "w@test.com", "password": "WrongPassword"})
    assert r.status_code == 401


async def test_login_errors_do_not_reveal_whether_email_exists(client):
    await client.post(REGISTER, json={"email": "x@test.com", "password": PW})
    wrong_password = await client.post(LOGIN, data={"username": "x@test.com", "password": "nope-nope"})
    unknown_email = await client.post(LOGIN, data={"username": "ghost@test.com", "password": PW})
    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json() == unknown_email.json()


async def test_me_requires_token(client):
    assert (await client.get(ME)).status_code == 401


async def test_me_rejects_garbage_token(client):
    r = await client.get(ME, headers={"Authorization": "Bearer not.a.token"})
    assert r.status_code == 401


async def test_me_returns_current_user(client):
    await client.post(REGISTER, json={"email": "me@test.com", "password": PW})
    token = (await client.post(LOGIN, data={"username": "me@test.com", "password": PW})).json()["access_token"]
    r = await client.get(ME, headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["email"] == "me@test.com"


async def test_logout_revokes_only_the_current_token(client, make_user):
    user = await make_user("logout@test.com")
    first_token = user["headers"]["Authorization"].removeprefix("Bearer ")
    second_token = (await client.post(
        LOGIN,
        data={"username": "logout@test.com", "password": PW},
    )).json()["access_token"]

    response = await client.post(LOGOUT, headers=user["headers"])

    assert response.status_code == 204
    assert (await client.get(ME, headers=user["headers"])).status_code == 401
    assert (
        await client.get(
            ME,
            headers={"Authorization": f"Bearer {second_token}"},
        )
    ).status_code == 200

    token_id = decode_access_token(first_token)["jti"]
    redis = fastapi_app.state.rate_limit_redis
    assert redis.values[token_revocation_key(token_id)] == "1"
    assert redis.expirations[token_revocation_key(token_id)] > 0


async def test_current_user_fails_closed_when_revocation_redis_is_down(
    client,
    make_user,
):
    user = await make_user("redis-down@test.com")
    fastapi_app.state.rate_limit_redis.fail_reads = True

    response = await client.get(ME, headers=user["headers"])

    assert response.status_code == 503


async def test_logout_returns_503_when_revocation_write_fails(client, make_user):
    user = await make_user("logout-redis-down@test.com")
    fastapi_app.state.rate_limit_redis.fail_writes = True

    response = await client.post(LOGOUT, headers=user["headers"])

    assert response.status_code == 503
    assert (await client.get(ME, headers=user["headers"])).status_code == 200


async def test_deactivated_user_token_is_rejected(client, engine):
    await client.post(REGISTER, json={"email": "gone@test.com", "password": PW})
    token = (await client.post(LOGIN, data={"username": "gone@test.com", "password": PW})).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.get(ME, headers=headers)).status_code == 200

    async with engine.begin() as conn:
        await conn.execute(text("UPDATE users SET is_active = false WHERE email = 'gone@test.com'"))

    assert (await client.get(ME, headers=headers)).status_code == 401
