"""agent runs epic_id

Revision ID: b3e1f4a9c7d2
Revises: a1d0c5e7b2f3
Create Date: 2026-12-02 11:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b3e1f4a9c7d2'
down_revision: Union[str, Sequence[str], None] = 'a1d0c5e7b2f3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('agent_runs', sa.Column('epic_id', sa.Integer(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('agent_runs', 'epic_id')
