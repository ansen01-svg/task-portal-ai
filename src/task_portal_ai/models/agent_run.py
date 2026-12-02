from datetime import date
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import Date, Numeric, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from task_portal_ai.db.base import BaseTable

AgentKind = Literal["kickoff", "rebalance"]
RunStatus = Literal["gathering", "awaiting_approval", "creating", "done", "failed", "cancelled"]


class AgentRun(BaseTable):
    """One agent run: goal → gather → plan → check → (user approves) → apply.

    The model only reads and proposes. Changes (new tasks for kickoff, reassignments for
    rebalance) are made by plain code, after the user approves, with their own token.
    """

    __tablename__ = "agent_runs"

    user_id: Mapped[int] = mapped_column(index=True)
    team_id: Mapped[int]
    project_id: Mapped[int | None]  # kickoff only
    epic_id: Mapped[int | None]  # kickoff only: new tasks go into this epic
    kind: Mapped[AgentKind] = mapped_column(String(30))
    goal: Mapped[str] = mapped_column(Text)  # kickoff: the goal; rebalance: the note (or "")
    end_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[RunStatus] = mapped_column(String(30), default="gathering")
    # What the agent did, shown live: [{"at", "kind": "tool" | "note", "text"}]
    steps: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list)
    # The checked plan the user reviews: {"summary", "tasks" (kickoff) or "moves", "problems"}
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # Per approved item: {"index", "status": created | moved | failed | skipped, "task_code",
    # "error"}
    results: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(default=0)
    output_tokens: Mapped[int] = mapped_column(default=0)
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 6))
