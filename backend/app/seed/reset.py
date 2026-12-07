"""Reset mock business tables and re-seed repeatable demo data (preserving KB docs)."""

from __future__ import annotations

import logging

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from app.db.sync_session import SyncSessionLocal
from app.models.chat_session import ChatSession
from app.models.graph_checkpoint import GraphCheckpoint, GraphCheckpointWrite
from app.models.ticket import Ticket
from app.models.user import User
from app.seed.business_data import DEMO_EMAIL_DOMAIN, SeedSummary, seed_business_data

logger = logging.getLogger(__name__)

_BUSINESS_TABLES = (
    "audit_log",
    "refunds",
    "pending_actions",
    "shipments",
    "order_items",
    "orders",
    "customers",
    "refund_policies",
)


def reset_business_data(session: Session, *, clear_demo_tickets: bool = True) -> SeedSummary:
    """Wipe business/action tables (and optional demo tickets/chats) and re-seed."""
    if clear_demo_tickets:
        demo_user_ids = (
            session.execute(
                select(User.id).where(
                    User.email.like(f"%@{DEMO_EMAIL_DOMAIN}")
                    | User.email.like("%@demo.supportai.local")
                )
            )
            .scalars()
            .all()
        )
        if demo_user_ids:
            demo_session_ids = [
                str(sid)
                for sid in session.execute(
                    select(ChatSession.id).where(ChatSession.customer_id.in_(demo_user_ids))
                )
                .scalars()
                .all()
            ]
            if demo_session_ids:
                session.execute(
                    delete(GraphCheckpointWrite).where(
                        GraphCheckpointWrite.thread_id.in_(demo_session_ids)
                    )
                )
                session.execute(
                    delete(GraphCheckpoint).where(
                        GraphCheckpoint.thread_id.in_(demo_session_ids)
                    )
                )
            session.execute(
                delete(ChatSession).where(ChatSession.customer_id.in_(demo_user_ids))
            )
            session.execute(
                delete(Ticket).where(Ticket.customer_id.in_(demo_user_ids))
            )
            session.commit()

    table_list = ", ".join(_BUSINESS_TABLES)
    session.execute(text(f"TRUNCATE TABLE {table_list} RESTART IDENTITY CASCADE"))
    session.execute(delete(User).where(User.email.like("%@demo.supportai.local")))
    session.commit()
    return seed_business_data(session)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    with SyncSessionLocal() as session:
        summary = reset_business_data(session)
    print(
        f"Reset complete: {summary.customers} customers, {summary.orders} orders, "
        f"{summary.shipments} shipments, {summary.refund_policies} policy."
    )


if __name__ == "__main__":
    main()
