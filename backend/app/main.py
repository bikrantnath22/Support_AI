from fastapi import Depends, FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes import admin_users, auth, tickets
from app.core.config import settings
from app.db.session import get_db

app = FastAPI(title=settings.APP_NAME)
app.include_router(auth.router)
app.include_router(admin_users.router)
app.include_router(tickets.router)


@app.get("/health")
async def health(db: AsyncSession = Depends(get_db)):
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "environment": settings.ENVIRONMENT, "database": "ok"}