"""ai spend

Revision ID: d5a9c3e7f1b4
Revises: c4f2a8d1e6b3
Create Date: 2026-12-03 12:00:00.000000

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d5a9c3e7f1b4"
down_revision: Union[str, Sequence[str], None] = "c4f2a8d1e6b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "ai_spend",
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.PrimaryKeyConstraint("day", "user_id", name=op.f("pk_ai_spend")),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("ai_spend")
