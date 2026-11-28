from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import BaseTable
from task_portal_ai.services.embeddings import EMBEDDING_DIM


class TaskChunk(BaseTable):
    """Searchable piece of a portal task (title, description, comments).

    Rebuilt from Node whenever the task changes. team_id limits search to the
    user's teams; content_hash skips re-embedding a task that didn't change.
    """

    __tablename__ = "task_chunks"
    __table_args__ = (
        Index(
            "ix_task_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    task_id: Mapped[int] = mapped_column(index=True)
    team_id: Mapped[int] = mapped_column(index=True)
    task_code: Mapped[str] = mapped_column(String(50))
    title: Mapped[str] = mapped_column(String(500))
    chunk_index: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
