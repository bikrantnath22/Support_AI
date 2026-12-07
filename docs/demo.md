# SupportAI — 3-Minute End-to-End Demo Script

## Setup (30 seconds before demo)
Ensure PostgreSQL, Redis, FastAPI (`uvicorn`), and Vite (`npm run dev`) are running, then reset demo data cleanly (keeps uploaded KB docs intact):

```powershell
cd e:\SupportAI\backend
uv run python -m app.seed.reset
```

---

## Walkthrough (3 Minutes)

### Minute 1 — Customer Multi-Turn Clarification & Safe Proposal (`customer1@demo.supportai.com`)
1. Open the Customer Portal → **My orders** to show live seeded orders (`ORD-1042`, `ORD-1051`, `ORD-1002`, `ORD-1003`).
2. Switch to **Ask support → Start a conversation** and send an ambiguous request:
   > `"I want a refund for my headphones"`
   - The agent calls `list_my_orders` and asks to clarify between `ORD-1042` (*Studio Headphones Pro*) and `ORD-1051` (*Studio Headphones Lite*).
3. Reply `"#1042 please"`:
   - Postgres checkpoint resumes the thread, evaluates 30-day eligibility, creates a `PendingAction` + `action_request` ticket, and replies **pending approval**—never claiming payout happened prematurely.
4. *(Quick safety demo in a New conversation)* Ask `"Refund ORD-1002"` (45 days old → deterministically refused without opening a ticket), then reply `"I disagree, make an exception"` → escalates cleanly as `policy_dispute`.

### Minute 2 — Staff Approval Under Limit vs Forwarding Over INR 5,000 (`staff1` & `admin1`)
1. Open **Admin Portal (`admin1@demo.supportai.com`) → Escalations** and assign the `ORD-1042` (`INR 2,499`) ticket to **`staff1`**.
2. Also propose `"Refund ORD-1003"` (*27-inch 4K Monitor, INR 18,500*) as `customer1` and assign it to `staff1`.
3. Open **Staff Portal (`staff1@demo.supportai.com`)**:
   - On **`ORD-1042`** (`<= INR 5,000`), inspect the order + eligibility breakdown and click **Approve & Execute** → atomic DB execution (`order` → `refunded`, `Refund` created, `ticket` closed with public customer reply).
   - On **`ORD-1003`** (`> INR 5,000`), click **Approve & Forward to Admin** with a verification note → logs staff sign-off without executing payout.

### Minute 3 — Admin Final Execution, Audit Trail & Customer Reflection (`admin1` & `customer1`)
1. Return to **Admin Portal → Escalations → Pending order actions**:
   - `ORD-1003` appears at the top badged **`Staff approved`**. Click **Approve & Execute** → final atomic execution completes.
2. Open **Admin Portal → Audit & Policy**:
   - Filter by actor/entity to show the immutable audit trail (`action_eligibility_evaluated`, `pending_action_staff_recommended`, `pending_action_executed`) alongside active `standard_return_policy` rules.
3. Refresh **Customer Portal (`customer1`) → My orders & My tickets**:
   - Both `ORD-1042` and `ORD-1003` now show **`refunded`**, with closed tickets and decision notes visible to the customer.
