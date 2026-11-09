from uuid import uuid4

USERS = "/api/admin/users"
ME = "/api/auth/me"


async def test_admin_route_requires_login(client):
    assert (await client.get(USERS)).status_code == 401


async def test_customer_cannot_access_admin_route(client, make_user):
    customer = await make_user("c@test.com")
    r = await client.get(USERS, headers=customer["headers"])
    assert r.status_code == 403


async def test_staff_cannot_access_admin_route(client, make_user):
    staff = await make_user("s@test.com", role="staff")
    r = await client.get(USERS, headers=staff["headers"])
    assert r.status_code == 403


async def test_admin_can_list_users(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    await make_user("c@test.com")
    await make_user("s@test.com", role="staff")

    r = await client.get(USERS, headers=admin["headers"])
    assert r.status_code == 200
    assert len(r.json()) == 3
    assert all("hashed_password" not in u for u in r.json())


async def test_admin_can_filter_users_by_role(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    await make_user("c@test.com")
    await make_user("s@test.com", role="staff")

    r = await client.get(USERS, params={"role": "staff"}, headers=admin["headers"])
    assert r.status_code == 200
    assert [u["email"] for u in r.json()] == ["s@test.com"]


async def test_admin_can_promote_customer_to_staff(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    target = await make_user("t@test.com")

    r = await client.patch(
        f"{USERS}/{target['id']}", json={"role": "staff"}, headers=admin["headers"]
    )
    assert r.status_code == 200
    assert r.json()["role"] == "staff"


async def test_invalid_role_is_rejected(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    target = await make_user("t@test.com")

    r = await client.patch(
        f"{USERS}/{target['id']}", json={"role": "superuser"}, headers=admin["headers"]
    )
    assert r.status_code == 422


async def test_empty_update_is_rejected(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    target = await make_user("t@test.com")

    r = await client.patch(f"{USERS}/{target['id']}", json={}, headers=admin["headers"])
    assert r.status_code == 400


async def test_admin_cannot_change_own_role_or_status(client, make_user):
    admin = await make_user("a@test.com", role="admin")

    demote = await client.patch(
        f"{USERS}/{admin['id']}", json={"role": "customer"}, headers=admin["headers"]
    )
    deactivate = await client.patch(
        f"{USERS}/{admin['id']}", json={"is_active": False}, headers=admin["headers"]
    )
    assert demote.status_code == 400
    assert deactivate.status_code == 400
    assert (await client.get(USERS, headers=admin["headers"])).status_code == 200  # still admin


async def test_update_unknown_user_returns_404(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    r = await client.patch(
        f"{USERS}/{uuid4()}", json={"role": "staff"}, headers=admin["headers"]
    )
    assert r.status_code == 404


async def test_malformed_user_id_returns_422(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    r = await client.patch(
        f"{USERS}/not-a-uuid", json={"role": "staff"}, headers=admin["headers"]
    )
    assert r.status_code == 422


async def test_deactivated_user_is_locked_out_immediately(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    target = await make_user("t@test.com")
    assert (await client.get(ME, headers=target["headers"])).status_code == 200

    r = await client.patch(
        f"{USERS}/{target['id']}", json={"is_active": False}, headers=admin["headers"]
    )
    assert r.status_code == 200
    assert (await client.get(ME, headers=target["headers"])).status_code == 401


async def test_role_change_applies_to_existing_token(client, make_user):
    admin = await make_user("a@test.com", role="admin")
    user = await make_user("u@test.com")  # token issued while still a customer
    assert (await client.get(USERS, headers=user["headers"])).status_code == 403

    await client.patch(
        f"{USERS}/{user['id']}", json={"role": "admin"}, headers=admin["headers"]
    )
    # same old token, new permissions: the database is the source of truth
    assert (await client.get(USERS, headers=user["headers"])).status_code == 200