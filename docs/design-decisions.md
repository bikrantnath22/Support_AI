# Safe Write-Action Layer — Architecture & Design Decisions

This document explains why SupportAI's refund and cancellation capabilities follow a **model proposes, code decides, human executes** architecture.

---

## 1. Model Proposes, Code Decides
LLMs decide *which* allowlisted tool to call (`list_my_orders`, `get_order_status`, `get_refund_eligibility`, `request_refund`, `cancel_order`) and extract structured Pydantic arguments (`extra="forbid"`). They never:
- Accept `customer_id`, `role`, or `amount` from user prompts or tool inputs (`customer_id` is always injected from the verified JWT session).
- Execute money-moving or irreversible order-status writes directly inside a chat turn.

Deterministic Python services ([eligibility.py](../backend/app/services/eligibility.py) and [pending_actions.py](../backend/app/services/pending_actions.py)) evaluate the active `RefundPolicy` row in PostgreSQL (`refund_window_days = 30`, `allow_refund_statuses`, `allow_cancel_statuses`, existing `PendingAction` / `Refund` checks) before allowing a `PendingAction` row and `action_request` ticket to be created.

---

## 2. Two-Layer Idempotency & Concurrency Control
Customers frequently repeat `"Did my refund go through?"` or double-click submit.
- **Key derivation ([idempotency.py](../backend/app/services/idempotency.py)):** Deterministic SHA-256 fingerprint over `(customer_id, order_id, action_type, request_id/time-bucket)`. Submitting the same explicit `idempotency_key` for a *different* order raises a `tampered_idempotency_key` refusal + audit log entry.
- **Serialization & DB constraint:** A short-lived Redis `SET NX PX` lock serializes concurrent requests, backed by PostgreSQL uniqueness and `SELECT ... FOR UPDATE` row locking on `PendingAction`, `Order`, and `Ticket` during approval so duplicate execution is structurally impossible (`0` duplicates across all 60 scenarios).

---

## 3. Role-Based Approval Limits & Dual-Control Forwarding
- **Staff (`<= INR 5,000`):** Assigned staff can approve and atomically execute the refund/cancellation (`POST /api/pending-actions/{id}/approve`).
- **Admin (`> INR 5,000`):** Direct execution by staff is blocked with `403 Forbidden` and logged as `approval_limit_exceeded`.
- **Two-step staff-to-admin workflow:** Because admins should not have to triage every raw high-value order themselves, assigned staff can click **Approve & Forward to Admin** (`POST /api/pending-actions/{id}/recommend`), recording an internal note + audit event without executing payout, surfacing a **`Staff approved`** badge at the top of Admin's **Pending order actions** queue for 1-click final execution.

---

## 4. Append-Only Audit Log & Prompt-Injection Defense
- **Append-only `audit_log` ([audit_log.py](../backend/app/models/audit_log.py)):** SQLAlchemy `before_update` and `before_delete` event hooks raise `RuntimeError`, enforcing immutability across eligibility checks, approvals, rejections, limit blocks, tampered keys, and injection attempts.
- **Injection barriers:** Both direct user chat messages ([router.py](../backend/app/ai/agents/router.py)) and untrusted database strings (`orders.notes` scanned inside [order_tool_agent.py](../backend/app/ai/agents/order_tool_agent.py) *before* tool execution) are checked for override instructions, escalating cleanly as `prompt_injection` tickets with zero state mutation.
- **Critic reply guard ([critic_agent.py](../backend/app/ai/agents/critic_agent.py)):** Verifies that assistant responses never claim a refund or cancellation is `"completed"` when the graph outcome is `pending_staff_approval`, `ineligible`, or `refused`.

---

## 5. Why State-Based Evaluation Beats Text-Only Scoring
Checking whether an assistant reply says *"Your refund is pending"* misses silent failures (or dangerous side effects like auto-refunding an expired order or leaking another user's order status). [run_action_harness.py](../backend/app/evaluation/run_action_harness.py):
1. Resets demo PostgreSQL business tables before every scenario.
2. Runs multi-turn chats + Postgres checkpoint recovery + simulated Staff/Admin approvals/rejections.
3. Grades final database rows (`orders.status`, `pending_actions`, `refunds`, `tickets`, `audit_log`) side-by-side against a naive keyword/regex baseline ([action_baseline.py](../backend/app/evaluation/action_baseline.py)), surfacing `policy_violation_rate` (**30.0% -> 0.0%**), `unauthorized_leak_rate` (**6.7% -> 0.0%**), and `duplicate_execution_count` (**3 -> 0**).
