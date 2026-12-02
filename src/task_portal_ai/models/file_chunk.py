from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import BaseTable
from task_portal_ai.services.embeddings import EMBEDDING_DIM


class FileChunk(BaseTable):
    """Searchable piece of a project file (PDF, Word, text), with its page number.

    Rebuilt from Node's file when it is added; removed when the file is deleted. team_id
    limits search to the user's teams; project_id lets the project assistant search one project.
    """

    __tablename__ = "file_chunks"
    __table_args__ = (
        Index(
            "ix_file_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    file_id: Mapped[int] = mapped_column(index=True)
    project_id: Mapped[int] = mapped_column(index=True)
    team_id: Mapped[int] = mapped_column(index=True)
    project_code: Mapped[str] = mapped_column(String(50))
    file_name: Mapped[str] = mapped_column(String(500))
    page: Mapped[int | None]  # None for Word and text files
    chunk_index: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64))
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
