"""SQLAlchemy/PostgreSQL LangGraph checkpoint saver keyed by thread_id (chat session)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    PendingWrite,
    get_checkpoint_id,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import SessionLocal
from app.models.graph_checkpoint import GraphCheckpoint, GraphCheckpointWrite


class SqlAlchemyCheckpointSaver(BaseCheckpointSaver[str]):
    """Persist LangGraph state and pending writes in PostgreSQL."""

    def __init__(
        self,
        session_factory: Callable[[], AsyncSession] = SessionLocal,
    ) -> None:
        super().__init__(serde=JsonPlusSerializer(pickle_fallback=True))
        self._session_factory = session_factory

    def _to_tuple(
        self,
        row: GraphCheckpoint,
        writes: list[GraphCheckpointWrite],
    ) -> CheckpointTuple:
        checkpoint: Checkpoint = self.serde.loads_typed(
            (row.checkpoint_type, row.checkpoint_blob)
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            (row.metadata_type, row.metadata_blob)
        )
        pending_writes: list[PendingWrite] = [
            (
                w.task_id,
                w.channel,
                self.serde.loads_typed((w.value_type, w.value_blob)),
            )
            for w in writes
        ]
        parent_config: RunnableConfig | None = None
        if row.parent_checkpoint_id:
            parent_config = {
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.parent_checkpoint_id,
                }
            }
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": row.thread_id,
                    "checkpoint_ns": row.checkpoint_ns,
                    "checkpoint_id": row.checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if not thread_id:
            return None

        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        async with self._session_factory() as db:
            stmt = select(GraphCheckpoint).where(
                GraphCheckpoint.thread_id == str(thread_id),
                GraphCheckpoint.checkpoint_ns == checkpoint_ns,
            )
            if checkpoint_id:
                stmt = stmt.where(GraphCheckpoint.checkpoint_id == checkpoint_id)
            else:
                stmt = stmt.order_by(
                    GraphCheckpoint.created_at.desc(),
                    GraphCheckpoint.checkpoint_id.desc(),
                ).limit(1)

            row = (await db.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None

            writes = list(
                (
                    await db.execute(
                        select(GraphCheckpointWrite)
                        .where(
                            GraphCheckpointWrite.thread_id == row.thread_id,
                            GraphCheckpointWrite.checkpoint_ns == row.checkpoint_ns,
                            GraphCheckpointWrite.checkpoint_id == row.checkpoint_id,
                        )
                        .order_by(GraphCheckpointWrite.idx.asc())
                    )
                )
                .scalars()
                .all()
            )
            return self._to_tuple(row, writes)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            return
        configurable = config.get("configurable", {})
        thread_id = configurable.get("thread_id")
        if not thread_id:
            return
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))

        async with self._session_factory() as db:
            stmt = (
                select(GraphCheckpoint)
                .where(
                    GraphCheckpoint.thread_id == str(thread_id),
                    GraphCheckpoint.checkpoint_ns == checkpoint_ns,
                )
                .order_by(
                    GraphCheckpoint.created_at.desc(),
                    GraphCheckpoint.checkpoint_id.desc(),
                )
            )
            if before and (before_id := get_checkpoint_id(before)):
                stmt = stmt.where(GraphCheckpoint.checkpoint_id < before_id)
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = list((await db.execute(stmt)).scalars().all())
            for row in rows:
                writes = list(
                    (
                        await db.execute(
                            select(GraphCheckpointWrite)
                            .where(
                                GraphCheckpointWrite.thread_id == row.thread_id,
                                GraphCheckpointWrite.checkpoint_ns == row.checkpoint_ns,
                                GraphCheckpointWrite.checkpoint_id == row.checkpoint_id,
                            )
                            .order_by(GraphCheckpointWrite.idx.asc())
                        )
                    )
                    .scalars()
                    .all()
                )
                tup = self._to_tuple(row, writes)
                if filter and not all(
                    tup.metadata.get(k) == v for k, v in filter.items()
                ):
                    continue
                yield tup

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])
        parent_checkpoint_id = configurable.get("checkpoint_id")

        ckpt_type, ckpt_blob = self.serde.dumps_typed(checkpoint)
        meta_type, meta_blob = self.serde.dumps_typed(metadata)

        stmt = (
            insert(GraphCheckpoint)
            .values(
                thread_id=thread_id,
                checkpoint_ns=checkpoint_ns,
                checkpoint_id=checkpoint_id,
                parent_checkpoint_id=str(parent_checkpoint_id) if parent_checkpoint_id else None,
                checkpoint_type=ckpt_type,
                checkpoint_blob=ckpt_blob,
                metadata_type=meta_type,
                metadata_blob=meta_blob,
            )
            .on_conflict_do_update(
                index_elements=["thread_id", "checkpoint_ns", "checkpoint_id"],
                set_={
                    "checkpoint_type": ckpt_type,
                    "checkpoint_blob": ckpt_blob,
                    "metadata_type": meta_type,
                    "metadata_blob": meta_blob,
                },
            )
        )
        async with self._session_factory() as db:
            await db.execute(stmt)
            await db.commit()

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config.get("configurable", {})
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])

        async with self._session_factory() as db:
            for idx, (channel, value) in enumerate(writes):
                val_type, val_blob = self.serde.dumps_typed(value)
                stmt = (
                    insert(GraphCheckpointWrite)
                    .values(
                        thread_id=thread_id,
                        checkpoint_ns=checkpoint_ns,
                        checkpoint_id=checkpoint_id,
                        task_id=task_id,
                        idx=idx,
                        channel=channel,
                        value_type=val_type,
                        value_blob=val_blob,
                        task_path=task_path,
                    )
                    .on_conflict_do_nothing()
                )
                await db.execute(stmt)
            await db.commit()

    async def adelete_thread(self, thread_id: str) -> None:
        async with self._session_factory() as db:
            await db.execute(
                delete(GraphCheckpointWrite).where(GraphCheckpointWrite.thread_id == str(thread_id))
            )
            await db.execute(
                delete(GraphCheckpoint).where(GraphCheckpoint.thread_id == str(thread_id))
            )
            await db.commit()

    # Sync interface stubs for BaseCheckpointSaver completeness
    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError("Use async execution with aget_tuple.")

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async execution with alist.")

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError("Use async execution with aput.")

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError("Use async execution with aput_writes.")
