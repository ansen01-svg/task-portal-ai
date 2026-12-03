from datetime import date
from decimal import Decimal

from sqlalchemy import Date, Numeric
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import Base


class AiSpend(Base):
    """What the model has cost so far on one day, per portal user (see services/spend.py)."""

    __tablename__ = "ai_spend"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    user_id: Mapped[int] = mapped_column(primary_key=True)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=0)
