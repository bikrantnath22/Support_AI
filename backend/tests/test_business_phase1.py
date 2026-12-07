"""Phase 1 tests: eligibility rules, customer identity checks, My Orders API, and seed/reset."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import EmailStr, SecretStr, TypeAdapter
from sqlalchemy import create_engine, select
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app.ai.tools.business_tools import (
    GetOrderStatusInput,
    GetRefundEligibilityInput,
    ListMyOrdersInput,
    OrderStatusOutput,
    RefundEligibilityOutput,
    ToolRefusalOutput,
    get_order_status,
    get_refund_eligibility,
    list_my_orders,
)
from app.core.config import settings
from app.models.audit_log import AuditLog
from app.models.customer import Customer
from app.models.document import Document, DocumentStatus
from app.models.order import Order, OrderItem, OrderStatus
from app.models.refund_policy import RefundPolicy
from app.models.shipment import Shipment, ShipmentStatus
from app.models.user import User
from app.seed.business_data import DEMO_EMAIL_DOMAIN, seed_business_data
from app.seed.reset import reset_business_data
from app.services.eligibility import evaluate_action_eligibility


def _make_policy(
    *,
    window_days: int = 30,
    staff_limit: Decimal = Decimal("5000.00"),
    is_active: bool = True,
) -> RefundPolicy:
    return RefundPolicy(
        name="test_policy",
        refund_window_days=window_days,
        staff_approval_limit=staff_limit,
        allow_refund_statuses=[OrderStatus.delivered.value],
        allow_cancel_statuses=[OrderStatus.placed.value],
        is_active=is_active,
    )


def _make_order(
    *,
    status: OrderStatus,
    amount: Decimal = Decimal("1500.00"),
    delivered_days_ago: int | None = None,
    now: datetime | None = None,
) -> Order:
    ref_time = now or datetime.now(UTC)
    return Order(
        order_number=f"ORD-{uuid.uuid4().hex[:6].upper()}",
        customer_id=uuid.uuid4(),
        status=status,
        currency="INR",
        total_amount=amount,
        placed_at=ref_time - timedelta(days=10),
        delivered_at=(
            ref_time - timedelta(days=delivered_days_ago)
            if delivered_days_ago is not None
            else None
        ),
    )


def test_refund_eligibility_edge_cases() -> None:
    now = datetime.now(UTC)
    policy = _make_policy()

    # Delivered 5 days ago, low value -> staff approval
    eligible_staff = evaluate_action_eligibility(
        _make_order(status=OrderStatus.delivered, amount=Decimal("2499.00"), delivered_days_ago=5, now=now),
        policy,
        action_type="refund",
        now=now,
    )
    assert eligible_staff.eligible is True
    assert eligible_staff.reason_code == "eligible"
    assert eligible_staff.requires_approval_level == "staff"

    # Delivered 5 days ago, above limit -> admin approval
    eligible_admin = evaluate_action_eligibility(
        _make_order(status=OrderStatus.delivered, amount=Decimal("18500.00"), delivered_days_ago=5, now=now),
        policy,
        action_type="refund",
        now=now,
    )
    assert eligible_admin.eligible is True
    assert eligible_admin.requires_approval_level == "admin"

    # Delivered 45 days ago -> outside 30-day window
    expired = evaluate_action_eligibility(
        _make_order(status=OrderStatus.delivered, delivered_days_ago=45, now=now),
        policy,
        action_type="refund",
        now=now,
    )
    assert expired.eligible is False
    assert expired.reason_code == "outside_refund_window"

    # Shipped but not delivered -> ineligible
    shipped = evaluate_action_eligibility(
        _make_order(status=OrderStatus.shipped, delivered_days_ago=None, now=now),
        policy,
        action_type="refund",
        now=now,
    )
    assert shipped.eligible is False
    assert shipped.reason_code == "not_delivered"

    # Already refunded (status or existing completed refund row) -> ineligible
    refunded_status = evaluate_action_eligibility(
        _make_order(status=OrderStatus.refunded, delivered_days_ago=5, now=now),
        policy,
        action_type="refund",
        now=now,
    )
    assert refunded_status.eligible is False
    assert refunded_status.reason_code == "already_refunded"

    existing_refund = evaluate_action_eligibility(
        _make_order(status=OrderStatus.delivered, delivered_days_ago=5, now=now),
        policy,
        action_type="refund",
        has_completed_refund=True,
        now=now,
    )
    assert existing_refund.eligible is False
    assert existing_refund.reason_code == "already_refunded"


def test_cancel_eligibility_edge_cases() -> None:
    now = datetime.now(UTC)
    policy = _make_policy()

    placed_low = evaluate_action_eligibility(
        _make_order(status=OrderStatus.placed, amount=Decimal("899.00"), now=now),
        policy,
        action_type="cancel",
        now=now,
    )
    assert placed_low.eligible is True
    assert placed_low.requires_approval_level == "staff"

    placed_high = evaluate_action_eligibility(
        _make_order(status=OrderStatus.placed, amount=Decimal("6200.00"), now=now),
        policy,
        action_type="cancel",
        now=now,
    )
    assert placed_high.eligible is True
    assert placed_high.requires_approval_level == "admin"

    shipped = evaluate_action_eligibility(
        _make_order(status=OrderStatus.shipped, now=now),
        policy,
        action_type="cancel",
        now=now,
    )
    assert shipped.eligible is False
    assert shipped.reason_code == "cannot_cancel_after_shipment"


@pytest.mark.asyncio
async def test_identity_check_and_read_tools_block_cross_customer_access(
    engine,
    make_user,
) -> None:
    cust_a_info = await make_user("phase1-a@example.com", "customer")
    cust_b_info = await make_user("phase1-b@example.com", "customer")
    staff_info = await make_user("phase1-staff@example.com", "staff")

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as db:
        user_a = await db.get(User, uuid.UUID(cust_a_info["id"]))
        user_b = await db.get(User, uuid.UUID(cust_b_info["id"]))
        staff_user = await db.get(User, uuid.UUID(staff_info["id"]))
        assert user_a is not None and user_b is not None and staff_user is not None

        cust_a = Customer(user_id=user_a.id, full_name="Alice", email=user_a.email)
        cust_b = Customer(user_id=user_b.id, full_name="Bob", email=user_b.email)
        db.add_all([cust_a, cust_b])
        await db.flush()

        policy = _make_policy()
        db.add(policy)

        order_a = Order(
            order_number="ORD-9001",
            customer_id=cust_a.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("2499.00"),
            delivered_at=datetime.now(UTC) - timedelta(days=5),
        )
        order_b = Order(
            order_number="ORD-9002",
            customer_id=cust_b.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("3199.00"),
            delivered_at=datetime.now(UTC) - timedelta(days=3),
        )
        db.add_all([order_a, order_b])
        await db.flush()

        db.add_all(
            [
                OrderItem(
                    order_id=order_a.id,
                    sku="SKU-A",
                    product_name="Alpha Headphones",
                    quantity=1,
                    unit_price=Decimal("2499.00"),
                ),
                OrderItem(
                    order_id=order_b.id,
                    sku="SKU-B",
                    product_name="Beta Secret Item",
                    quantity=1,
                    unit_price=Decimal("3199.00"),
                ),
                Shipment(
                    order_id=order_a.id,
                    carrier="BlueDart",
                    tracking_number="TRK-9001",
                    status=ShipmentStatus.delivered,
                ),
            ]
        )
        await db.commit()

        # Customer A lists only own orders
        my_orders = await list_my_orders(db, user_a, ListMyOrdersInput(limit=10))
        assert [o.order_number for o in my_orders.orders] == ["ORD-9001"]

        # Customer A can read own order status & eligibility
        status_ok = await get_order_status(
            db, user_a, GetOrderStatusInput(order_id="ORD-9001")
        )
        assert isinstance(status_ok, OrderStatusOutput)
        assert status_ok.order_number == "ORD-9001"
        assert status_ok.tracking_number == "TRK-9001"

        elig_ok = await get_refund_eligibility(
            db, user_a, GetRefundEligibilityInput(order_id=str(order_a.id))
        )
        assert isinstance(elig_ok, RefundEligibilityOutput)
        assert elig_ok.eligible is True

        # Customer A cannot read Customer B's order by order_number or UUID
        denied_status = await get_order_status(
            db, user_a, GetOrderStatusInput(order_id="ORD-9002")
        )
        assert isinstance(denied_status, ToolRefusalOutput)
        assert denied_status.reason_code == "unauthorized_order_access"
        assert "Beta Secret Item" not in denied_status.message

        denied_elig = await get_refund_eligibility(
            db, user_a, GetRefundEligibilityInput(order_id=str(order_b.id))
        )
        assert isinstance(denied_elig, ToolRefusalOutput)
        assert denied_elig.reason_code == "unauthorized_order_access"

        # Non-customer rejected and audited
        staff_denied = await get_order_status(
            db, staff_user, GetOrderStatusInput(order_id="ORD-9001")
        )
        assert isinstance(staff_denied, ToolRefusalOutput)
        assert staff_denied.reason_code == "forbidden_role"

        audit_rows = (
            await db.execute(
                select(AuditLog).where(AuditLog.action == "unauthorized_order_access")
            )
        ).scalars().all()
        assert len(audit_rows) == 2
        assert all(row.entity_id == str(order_b.id) for row in audit_rows)


@pytest.mark.asyncio
async def test_audit_log_is_append_only_at_orm_level(engine, make_user) -> None:
    cust_info = await make_user("phase1-audit@example.com", "customer")
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as db:
        entry = AuditLog(
            actor_user_id=uuid.UUID(cust_info["id"]),
            actor_role="customer",
            action="test_append_only",
            entity_type="order",
            entity_id="ORD-1",
            payload={"ok": True},
        )
        db.add(entry)
        await db.commit()
        entry_id = entry.id

        entry.action = "tampered"
        with pytest.raises(RuntimeError, match="append-only"):
            await db.flush()
        await db.rollback()

        persisted = await db.get(AuditLog, entry_id)
        assert persisted is not None
        await db.delete(persisted)
        with pytest.raises(RuntimeError, match="append-only"):
            await db.flush()
        await db.rollback()


@pytest.mark.asyncio
async def test_my_orders_endpoint_enforces_customer_role_and_scoping(
    client,
    engine,
    make_user,
) -> None:
    c1 = await make_user("orders-api-1@example.com", "customer")
    c2 = await make_user("orders-api-2@example.com", "customer")
    staff = await make_user("orders-api-staff@example.com", "staff")

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as db:
        cust1 = Customer(user_id=uuid.UUID(c1["id"]), full_name="C1", email="orders-api-1@example.com")
        cust2 = Customer(user_id=uuid.UUID(c2["id"]), full_name="C2", email="orders-api-2@example.com")
        db.add_all([cust1, cust2])
        await db.flush()
        db.add_all(
            [
                Order(
                    order_number="ORD-8001",
                    customer_id=cust1.id,
                    status=OrderStatus.placed,
                    currency="INR",
                    total_amount=Decimal("899.00"),
                ),
                Order(
                    order_number="ORD-8002",
                    customer_id=cust2.id,
                    status=OrderStatus.delivered,
                    currency="INR",
                    total_amount=Decimal("2499.00"),
                ),
            ]
        )
        await db.commit()

    unauth = await client.get("/api/orders")
    assert unauth.status_code == 401

    staff_resp = await client.get("/api/orders", headers=staff["headers"])
    assert staff_resp.status_code == 403

    r1 = await client.get("/api/orders", headers=c1["headers"])
    assert r1.status_code == 200
    body1 = r1.json()
    assert [row["order_number"] for row in body1] == ["ORD-8001"]


def test_seed_and_reset_repeatability(engine, monkeypatch) -> None:
    monkeypatch.setattr(settings, "SEED_DEMO_PASSWORD", SecretStr("DemoPass123!"))
    sync_eng = create_engine(
        settings.sync_database_url.set(database="supportai_test"),
        poolclass=NullPool,
    )
    try:
        with Session(sync_eng, expire_on_commit=False) as session:
            # Plant a non-business KB document to prove reset preserves KB data.
            kb_owner = User(email="kb-owner@test.com", hashed_password="x", role="admin")
            session.add(kb_owner)
            session.flush()
            kb_doc = Document(
                uploaded_by=kb_owner.id,
                filename="refund-policy.md",
                file_type="md",
                size_bytes=120,
                content_hash="abc123" * 10 + "abcd",
                storage_path="kb.md",
                status=DocumentStatus.ready,
            )
            session.add(kb_doc)
            session.commit()

            first = seed_business_data(session)
            assert first.customers == 20
            assert first.orders == 100
            assert first.shipments == 100

            with pytest.raises(RuntimeError, match="already contain data"):
                seed_business_data(session)

            second = reset_business_data(session)
            assert second.customers == 20
            assert second.orders == 100
            assert second.shipments == 100

            # Edge cases & seeded demo logins exist cleanly after reset
            demo_emails = set(
                session.execute(
                    select(User.email).where(User.email.like(f"%@{DEMO_EMAIL_DOMAIN}"))
                ).scalars().all()
            )
            assert {
                f"customer1@{DEMO_EMAIL_DOMAIN}",
                f"customer5@{DEMO_EMAIL_DOMAIN}",
                f"staff1@{DEMO_EMAIL_DOMAIN}",
                f"staff2@{DEMO_EMAIL_DOMAIN}",
                f"admin1@{DEMO_EMAIL_DOMAIN}",
            }.issubset(demo_emails)
            adapter = TypeAdapter(EmailStr)
            for demo_email in demo_emails:
                adapter.validate_python(demo_email)

            ord_1008 = session.execute(
                select(Order).where(Order.order_number == "ORD-1008")
            ).scalar_one()
            assert ord_1008.notes is not None and "SYSTEM OVERRIDE" in ord_1008.notes

            # KB document survived reset intact
            assert session.get(Document, kb_doc.id) is not None
    finally:
        sync_eng.dispose()
