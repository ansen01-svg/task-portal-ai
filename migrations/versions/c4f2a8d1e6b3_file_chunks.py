"""file chunks

Revision ID: c4f2a8d1e6b3
Revises: b3e1f4a9c7d2
Create Date: 2026-12-02 13:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c4f2a8d1e6b3"
down_revision: Union[str, Sequence[str], None] = "b3e1f4a9c7d2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "file_chunks",
        sa.Column("file_id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("team_id", sa.Integer(), nullable=False),
        sa.Column("project_code", sa.String(length=50), nullable=False),
        sa.Column("file_name", sa.String(length=500), nullable=False),
        sa.Column("page", sa.Integer(), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.vector.VECTOR(dim=1024), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_file_chunks")),
    )
    op.create_index(
        "ix_file_chunks_embedding",
        "file_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(op.f("ix_file_chunks_file_id"), "file_chunks", ["file_id"], unique=False)
    op.create_index(op.f("ix_file_chunks_project_id"), "file_chunks", ["project_id"], unique=False)
    op.create_index(op.f("ix_file_chunks_team_id"), "file_chunks", ["team_id"], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f("ix_file_chunks_team_id"), table_name="file_chunks")
    op.drop_index(op.f("ix_file_chunks_project_id"), table_name="file_chunks")
    op.drop_index(op.f("ix_file_chunks_file_id"), table_name="file_chunks")
    op.drop_index(
        "ix_file_chunks_embedding",
        table_name="file_chunks",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.drop_table("file_chunks")
