import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from prometheus_fastapi_instrumentator import Instrumentator
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.langfuse_tracing import get_langfuse_client
from app.api.routes import (
    admin_analytics,
    admin_audit,
    admin_documents,
    admin_tickets,
    admin_users,
    auth,
    chat,
    customer_memories,
    orders,
    pending_actions,
    staff_tickets,
    tickets,
)

# from app.api.routes import admin_documents, admin_tickets, admin_users, auth, staff_tickets, tickets
from app.core.config import settings
from app.db.session import get_db
from app.middleware.rate_limit import RateLimitMiddleware

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    rate_limit_redis = Redis.from_url(
        settings.RATE_LIMIT_REDIS_URL or settings.REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
        health_check_interval=30,
    )
    app.state.rate_limit_redis = rate_limit_redis
    try:
        yield
    finally:
        await rate_limit_redis.aclose()
        try:
            langfuse = get_langfuse_client()
            if langfuse is not None:
                await asyncio.to_thread(langfuse.flush)
        except Exception:
            logger.warning(
                "Could not flush Langfuse traces during shutdown.",
                exc_info=True,
            )


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)
app.add_middleware(RateLimitMiddleware)
app.include_router(auth.router)
app.include_router(admin_users.router)
app.include_router(admin_analytics.router)
app.include_router(admin_audit.router)
app.include_router(tickets.router)
app.include_router(orders.router)
app.include_router(pending_actions.router)
app.include_router(admin_tickets.router)
app.include_router(staff_tickets.router)
app.include_router(admin_documents.router)
app.include_router(chat.router)
app.include_router(customer_memories.router)


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "environment": settings.ENVIRONMENT, "database": "ok"}

Instrumentator().instrument(app).expose(app, include_in_schema=False)
