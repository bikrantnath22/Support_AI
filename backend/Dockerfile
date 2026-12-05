FROM python:3.12-slim

# uv binary copied from the official image
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv

RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser \
        --create-home --home-dir /home/appuser appuser \
    && mkdir -p /app/storage/uploads /app/storage/models \
    && chown -R appuser:appuser /app

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    HOME=/home/appuser

WORKDIR /app

# 1) dependencies first: this layer is cached until pyproject/uv.lock change
COPY --chown=appuser:appuser pyproject.toml uv.lock .python-version ./
USER appuser
RUN uv sync --frozen --no-dev --no-install-project \
    && rm -rf "$HOME/.cache/uv"

# 2) then our code: changes often, so it comes last
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser alembic.ini ./alembic.ini
COPY --chown=appuser:appuser alembic ./alembic

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
