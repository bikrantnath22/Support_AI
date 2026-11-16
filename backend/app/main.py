from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# from app.api.routes import admin_documents, admin_tickets, admin_users, auth, staff_tickets, tickets
from app.core.config import settings
from app.db.session import get_db
from app.api.routes import admin_documents, admin_tickets, admin_users, auth, chat, staff_tickets, tickets ,customer_memories

app = FastAPI(title=settings.APP_NAME)
app.include_router(auth.router)
app.include_router(admin_users.router)
app.include_router(tickets.router)
app.include_router(admin_tickets.router)
app.include_router(staff_tickets.router)
app.include_router(admin_documents.router)
app.include_router(chat.router)
app.include_router(customer_memories.router)


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "environment": settings.ENVIRONMENT, "database": "ok"}