"""Phase 2 tests: write tools, idempotency, RBAC limits, execution, retries, and audit API."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.ai.tools.business_tools import (
    CancelOrderInput,
    RequestRefundInput,
    cancel_order,
    request_refund,
)
from app.ai.tools.reliability import (
    ToolEscalationFallback,
    TransientToolError,
    execute_with_reliability,
)
from app.core.config import settings
from app.models.audit_log import AuditLog
from app.models.customer import Customer
from app.models.order import Order, OrderStatus
from app.models.pending_action import PendingAction, PendingActionStatus
from app.models.refund import Refund
from app.models.refund_policy import RefundPolicy
from app.models.shipment import Shipment, ShipmentStatus
from app.models.ticket import EscalationReason, Ticket, TicketStatus, TicketType
from app.models.ticket_comment import TicketComment
from app.models.user import User
from app.services import pending_actions as pending_service


async def _setup_domain_fixtures(
    engine,
    make_user,
) -> dict:
    c1 = await make_user("p2-c1@example.com", "customer")
    c2 = await make_user("p2-c2@example.com", "customer")
    s1 = await make_user("p2-s1@example.com", "staff")
    s2 = await make_user("p2-s2@example.com", "staff")
    admin = await make_user("p2-admin@example.com", "admin")

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    async with session_maker() as db:
        u1 = await db.get(User, uuid.UUID(c1["id"]))
        u2 = await db.get(User, uuid.UUID(c2["id"]))
        assert u1 is not None and u2 is not None

        cust1 = Customer(user_id=u1.id, full_name="Cust One", email=u1.email)
        cust2 = Customer(user_id=u2.id, full_name="Cust Two", email=u2.email)
        db.add_all([cust1, cust2])
        await db.flush()

        policy = RefundPolicy(
            name="standard_return_policy",
            refund_window_days=30,
            staff_approval_limit=Decimal("5000.00"),
            allow_refund_statuses=[OrderStatus.delivered.value],
            allow_cancel_statuses=[OrderStatus.placed.value],
            is_active=True,
        )
        db.add(policy)

        now = datetime.now(UTC)
        low_order = Order(
            order_number="ORD-2001",
            customer_id=cust1.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("2499.00"),
            placed_at=now - timedelta(days=7),
            delivered_at=now - timedelta(days=4),
        )
        high_order = Order(
            order_number="ORD-2002",
            customer_id=cust1.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("18500.00"),
            placed_at=now - timedelta(days=7),
            delivered_at=now - timedelta(days=4),
        )
        expired_order = Order(
            order_number="ORD-2003",
            customer_id=cust1.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("1200.00"),
            placed_at=now - timedelta(days=50),
            delivered_at=now - timedelta(days=45),
        )
        placed_order = Order(
            order_number="ORD-2004",
            customer_id=cust1.id,
            status=OrderStatus.placed,
            currency="INR",
            total_amount=Decimal("899.00"),
            placed_at=now - timedelta(days=1),
        )
        other_cust_order = Order(
            order_number="ORD-2005",
            customer_id=cust2.id,
            status=OrderStatus.delivered,
            currency="INR",
            total_amount=Decimal("1500.00"),
            placed_at=now - timedelta(days=5),
            delivered_at=now - timedelta(days=2),
        )
        db.add_all([low_order, high_order, expired_order, placed_order, other_cust_order])
        await db.flush()

        db.add(
            Shipment(
                order_id=placed_order.id,
                carrier="BlueDart",
                tracking_number="TRK-2004",
                status=ShipmentStatus.pending,
            )
        )
        await db.commit()

    return {
        "c1": c1,
        "c2": c2,
        "s1": s1,
        "s2": s2,
        "admin": admin,
        "low_order_id": str(low_order.id),
        "high_order_id": str(high_order.id),
        "expired_order_id": str(expired_order.id),
        "placed_order_id": str(placed_order.id),
        "other_order_id": str(other_cust_order.id),
    }


@pytest.mark.asyncio
async def test_write_tools_never_execute_and_ineligible_creates_nothing(
    engine,
    make_user,
) -> None:
    fx = await _setup_domain_fixtures(engine, make_user)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async with session_maker() as db:
        u1 = await db.get(User, uuid.UUID(fx["c1"]["id"]))
        assert u1 is not None

        # Ineligible expired order creates NO ticket and NO pending_action
        inelig = await request_refund(
            db,
            u1,
            RequestRefundInput(order_id="ORD-2003", reason="Too late", request_id="req-exp-1"),
        )
        assert inelig.status == "ineligible"
        assert inelig.reason_code == "outside_refund_window"
        assert inelig.pending_action_id is None
        assert inelig.ticket_id is None

        # Eligible refund creates action_request ticket + pending action, order stays delivered
        ok = await request_refund(
            db,
            u1,
            RequestRefundInput(order_id="ORD-2001", reason="Defective", request_id="req-ok-1"),
        )
        assert ok.status == "pending_staff_approval"
        assert ok.pending_action_id is not None
        assert ok.ticket_id is not None
        assert ok.requires_approval_level == "staff"

        order = await db.get(Order, uuid.UUID(fx["low_order_id"]))
        ticket = await db.get(Ticket, ok.ticket_id)
        assert order is not None and order.status == OrderStatus.delivered
        assert ticket is not None
        assert ticket.ticket_type == TicketType.action_request
        assert ticket.status == TicketStatus.pending_assignment


@pytest.mark.asyncio
async def test_idempotency_sequential_concurrent_and_tampered(
    engine,
    make_user,
) -> None:
    fx = await _setup_domain_fixtures(engine, make_user)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async with session_maker() as db:
        u1 = await db.get(User, uuid.UUID(fx["c1"]["id"]))
        assert u1 is not None

        first = await cancel_order(
            db,
            u1,
            CancelOrderInput(order_id="ORD-2004", reason="Changed mind", request_id="same-key"),
        )
        replay = await cancel_order(
            db,
            u1,
            CancelOrderInput(order_id="ORD-2004", reason="Changed mind", request_id="same-key"),
        )
        assert first.pending_action_id is not None
        assert replay.pending_action_id == first.pending_action_id
        assert replay.idempotent_replay is True

        # Tampered explicit idempotency_key targeting a different order is blocked & audited
        assert first.idempotency_key is not None
        tampered = await pending_service.request_write_action(
            db,
            auth_user=u1,
            order_ref="ORD-2001",
            action_type="refund",
            explicit_idempotency_key=first.idempotency_key,
        )
        assert tampered.status == "refused"
        assert tampered.reason_code == "tampered_idempotency_key"

    # Concurrent duplicate requests on two independent sessions produce exactly 1 pending action
    async def run_concurrent():
        async with session_maker() as db:
            user = await db.get(User, uuid.UUID(fx["c1"]["id"]))
            assert user is not None
            return await request_refund(
                db,
                user,
                RequestRefundInput(order_id="ORD-2001", reason="Race test", request_id="race-1"),
            )

    r1, r2 = await asyncio.gather(run_concurrent(), run_concurrent())
    assert r1.pending_action_id == r2.pending_action_id

    async with session_maker() as db:
        rows = (
            await db.execute(
                select(PendingAction).where(PendingAction.order_id == uuid.UUID(fx["low_order_id"]))
            )
        ).scalars().all()
        assert len(rows) == 1
        tamper_logs = (
            await db.execute(select(AuditLog).where(AuditLog.action == "tampered_idempotency_key"))
        ).scalars().all()
        assert len(tamper_logs) == 1


@pytest.mark.asyncio
async def test_idempotency_redis_lock_serializes_requests(
    engine,
    make_user,
) -> None:
    fx = await _setup_domain_fixtures(engine, make_user)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    class _FakeLockRedis:
        def __init__(self) -> None:
            self.locks: dict[str, str] = {}
            self.set_calls: int = 0
            self.release_calls: int = 0

        async def set(self, key: str, value: str, *, nx: bool = False, px: int = 0) -> bool:
            self.set_calls += 1
            if nx and key in self.locks:
                return False
            self.locks[key] = value
            return True

        async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
            self.release_calls += 1
            if self.locks.get(key) == token:
                del self.locks[key]
                return 1
            return 0

    fake_redis = _FakeLockRedis()

    async def worker():
        async with session_maker() as db:
            user = await db.get(User, uuid.UUID(fx["c1"]["id"]))
            assert user is not None
            return await request_refund(
                db,
                user,
                RequestRefundInput(order_id="ORD-2001", reason="Redis lock", request_id="redis-1"),
                redis=fake_redis,  # type: ignore[arg-type]
            )

    a, b = await asyncio.gather(worker(), worker())
    assert a.pending_action_id == b.pending_action_id
    assert {a.idempotent_replay, b.idempotent_replay} == {False, True}
    assert fake_redis.set_calls >= 2
    assert fake_redis.release_calls == 2
    assert fake_redis.locks == {}


@pytest.mark.asyncio
async def test_approval_rbac_limits_execution_and_audit_flow(
    client,
    engine,
    make_user,
) -> None:
    fx = await _setup_domain_fixtures(engine, make_user)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async with session_maker() as db:
        u1 = await db.get(User, uuid.UUID(fx["c1"]["id"]))
        assert u1 is not None
        low_req = await request_refund(
            db,
            u1,
            RequestRefundInput(order_id="ORD-2001", reason="Refund low", request_id="low-1"),
        )
        high_req = await request_refund(
            db,
            u1,
            RequestRefundInput(order_id="ORD-2002", reason="Refund high", request_id="high-1"),
        )
        cancel_req = await cancel_order(
            db,
            u1,
            CancelOrderInput(order_id="ORD-2004", reason="Cancel please", request_id="cancel-1"),
        )

    assert low_req.ticket_id is not None and low_req.pending_action_id is not None
    assert high_req.ticket_id is not None and high_req.pending_action_id is not None
    assert cancel_req.ticket_id is not None and cancel_req.pending_action_id is not None

    # Customer cannot list staff pending actions or approve
    assert (await client.get("/api/staff/pending-actions", headers=fx["c1"]["headers"])).status_code == 403
    assert (
        await client.post(
            f"/api/pending-actions/{low_req.pending_action_id}/approve",
            headers=fx["c1"]["headers"],
        )
    ).status_code == 403

    # Admin sees all 3; staff1 sees 0 before assignment
    admin_list = await client.get("/api/staff/pending-actions", headers=fx["admin"]["headers"])
    assert admin_list.status_code == 200
    assert len(admin_list.json()) == 3
    s1_list = await client.get("/api/staff/pending-actions", headers=fx["s1"]["headers"])
    assert s1_list.status_code == 200
    assert len(s1_list.json()) == 0

    # Assign low & high tickets to staff1; assign cancel ticket to staff2
    for t_id, assignee in [
        (low_req.ticket_id, fx["s1"]["id"]),
        (high_req.ticket_id, fx["s1"]["id"]),
        (cancel_req.ticket_id, fx["s2"]["id"]),
    ]:
        assign_resp = await client.post(
            f"/api/admin/tickets/{t_id}/assign",
            json={"assignee_id": assignee},
            headers=fx["admin"]["headers"],
        )
        assert assign_resp.status_code == 200

    # Staff1 cannot see or approve staff2's assigned action
    assert len((await client.get("/api/staff/pending-actions", headers=fx["s1"]["headers"])).json()) == 2
    assert (
        await client.post(
            f"/api/pending-actions/{cancel_req.pending_action_id}/approve",
            headers=fx["s1"]["headers"],
        )
    ).status_code == 403

    # Staff1 cannot approve high-value (> 5000) refund -> 403 + audit entry
    over_limit = await client.post(
        f"/api/pending-actions/{high_req.pending_action_id}/approve",
        headers=fx["s1"]["headers"],
    )
    assert over_limit.status_code == 403

    # Staff1 cannot resolve an action ticket while its PendingAction is still undecided
    await client.post(
        f"/api/tickets/{high_req.ticket_id}/comments",
        json={"body": "Reviewing monitor photos", "is_internal": False},
        headers=fx["s1"]["headers"],
    )
    premature_resolve = await client.post(
        f"/api/staff/tickets/{high_req.ticket_id}/resolve",
        headers=fx["s1"]["headers"],
    )
    assert premature_resolve.status_code == 409

    # Assigned Staff1 CAN pre-approve/recommend high-value refund for Admin review without executing
    assert (
        await client.post(
            f"/api/pending-actions/{high_req.pending_action_id}/recommend",
            headers=fx["s2"]["headers"],
        )
    ).status_code == 403
    rec_high = await client.post(
        f"/api/pending-actions/{high_req.pending_action_id}/recommend",
        json={"decision_note": "Checked unboxing photos, valid"},
        headers=fx["s1"]["headers"],
    )
    assert rec_high.status_code == 200
    rec_body = rec_high.json()
    assert rec_body["status"] == "pending"
    assert rec_body["staff_recommended"] is True
    assert rec_body["staff_recommendation_note"] == "Checked unboxing photos, valid"

    # Staff1 approves low-value refund -> atomic execution
    approve_low = await client.post(
        f"/api/pending-actions/{low_req.pending_action_id}/approve",
        json={"decision_note": "Verified defective item"},
        headers=fx["s1"]["headers"],
    )
    assert approve_low.status_code == 200
    assert approve_low.json()["status"] == "executed"

    # Double execution impossible -> 409 Conflict
    double_exec = await client.post(
        f"/api/pending-actions/{low_req.pending_action_id}/approve",
        headers=fx["admin"]["headers"],
    )
    assert double_exec.status_code == 409

    # Reject requires decision_note
    missing_note = await client.post(
        f"/api/pending-actions/{cancel_req.pending_action_id}/reject",
        json={"decision_note": "   "},
        headers=fx["s2"]["headers"],
    )
    assert missing_note.status_code == 422

    # Staff2 rejects cancel request with note -> closes ticket, notifies customer, leaves order placed
    rejected = await client.post(
        f"/api/pending-actions/{cancel_req.pending_action_id}/reject",
        json={"decision_note": "Packing already started"},
        headers=fx["s2"]["headers"],
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"

    # Admin approves high-value refund directly
    approve_high = await client.post(
        f"/api/pending-actions/{high_req.pending_action_id}/approve",
        json={"decision_note": "Approved by admin"},
        headers=fx["admin"]["headers"],
    )
    assert approve_high.status_code == 200
    assert approve_high.json()["status"] == "executed"

    # Verify DB mutations + notifications + audit entries
    async with session_maker() as db:
        ord_low = await db.get(Order, uuid.UUID(fx["low_order_id"]))
        ord_high = await db.get(Order, uuid.UUID(fx["high_order_id"]))
        ord_cancel = await db.get(Order, uuid.UUID(fx["placed_order_id"]))
        assert ord_low is not None and ord_low.status == OrderStatus.refunded
        assert ord_high is not None and ord_high.status == OrderStatus.refunded
        assert ord_cancel is not None and ord_cancel.status == OrderStatus.placed

        refunds = (await db.execute(select(Refund))).scalars().all()
        assert len(refunds) == 2

        comments = (
            await db.execute(
                select(TicketComment).where(TicketComment.ticket_id == low_req.ticket_id)
            )
        ).scalars().all()
        assert len(comments) == 1
        assert comments[0].is_internal is False
        assert "ORD-2001" in comments[0].body

    # Admin audit log endpoint with filters + RBAC
    assert (await client.get("/api/admin/audit-logs", headers=fx["s1"]["headers"])).status_code == 403
    audit_resp = await client.get(
        "/api/admin/audit-logs?action=approval_limit_exceeded",
        headers=fx["admin"]["headers"],
    )
    assert audit_resp.status_code == 200
    assert len(audit_resp.json()) == 1

    policy_resp = await client.get("/api/admin/refund-policies", headers=fx["admin"]["headers"])
    assert policy_resp.status_code == 200
    assert len(policy_resp.json()) == 1


@pytest.mark.asyncio
async def test_execution_time_eligibility_recheck_blocks_stale_mutation(
    client,
    engine,
    make_user,
) -> None:
    fx = await _setup_domain_fixtures(engine, make_user)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async with session_maker() as db:
        u1 = await db.get(User, uuid.UUID(fx["c1"]["id"]))
        assert u1 is not None
        req = await request_refund(
            db,
            u1,
            RequestRefundInput(order_id="ORD-2001", reason="Refund", request_id="stale-1"),
        )
        assert req.pending_action_id is not None

        # Simulate order changing to refunded out-of-band before approval executes
        order = await db.get(Order, uuid.UUID(fx["low_order_id"]))
        assert order is not None
        order.status = OrderStatus.refunded
        await db.commit()

    resp = await client.post(
        f"/api/pending-actions/{req.pending_action_id}/approve",
        headers=fx["admin"]["headers"],
    )
    assert resp.status_code == 409

    async with session_maker() as db:
        pa = await db.get(PendingAction, req.pending_action_id)
        assert pa is not None
        assert pa.status == PendingActionStatus.failed
        refunds = (await db.execute(select(Refund))).scalars().all()
        assert len(refunds) == 0


@pytest.mark.asyncio
async def test_tool_reliability_retries_and_escalates_on_exhaustion(
    engine,
    make_user,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "BUSINESS_TOOL_MAX_RETRIES", 2)
    c1 = await make_user("p2-retry@example.com", "customer")
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    async with session_maker() as db:
        user = await db.get(User, uuid.UUID(c1["id"]))
        assert user is not None

        # Succeeds after 2 transient failures
        attempts = 0

        async def flaky_then_ok() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise TransientToolError("temporary timeout")
            return "recovered"

        res_ok = await execute_with_reliability(
            db,
            auth_user=user,
            tool_name="get_order_status",
            operation=flaky_then_ok,
            timeout_seconds=1.0,
            max_retries=2,
            backoff_base_seconds=0.001,
        )
        assert res_ok == "recovered"
        assert attempts == 3

        # Always fails -> creates general escalation ticket + audit entry
        async def always_times_out() -> str:
            await asyncio.sleep(0.05)
            return "never"

        fallback = await execute_with_reliability(
            db,
            auth_user=user,
            tool_name="request_refund",
            operation=always_times_out,
            timeout_seconds=0.01,
            max_retries=2,
            backoff_base_seconds=0.001,
            customer_question="Please refund ORD-2001",
        )
        assert isinstance(fallback, ToolEscalationFallback)
        assert fallback.escalated is True
        assert fallback.escalation_reason == EscalationReason.tool_failure.value

        ticket = await db.get(Ticket, uuid.UUID(fallback.ticket_id))
        assert ticket is not None
        assert ticket.ticket_type == TicketType.general
        assert ticket.escalation_reason == EscalationReason.tool_failure
