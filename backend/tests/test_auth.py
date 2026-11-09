from sqlalchemy import text

REGISTER = "/api/auth/register"
LOGIN = "/api/auth/login"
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
    assert r.json()["access_token"]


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


async def test_deactivated_user_token_is_rejected(client, engine):
    await client.post(REGISTER, json={"email": "gone@test.com", "password": PW})
    token = (await client.post(LOGIN, data={"username": "gone@test.com", "password": PW})).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.get(ME, headers=headers)).status_code == 200

    async with engine.begin() as conn:
        await conn.execute(text("UPDATE users SET is_active = false WHERE email = 'gone@test.com'"))

    assert (await client.get(ME, headers=headers)).status_code == 401