"""AI helpers for one task: label suggestions and likely duplicates.

Both only suggest. The user applies a suggestion in the UI, which calls Node directly.
"""

import asyncio
import json
from typing import Any

from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.core.config import settings
from task_portal_ai.services import indexing, llm, portal
from task_portal_ai.services.redact import redact
from task_portal_ai.services.tools import EPIC_DONE, MAX_LABELS_PER_TASK

MAX_SUGGESTED_LABELS = 3
DESCRIPTION_CHARS = 2000

MAX_DUPLICATES = 5
# Rerank score (0-1) a task needs to count as a likely duplicate
DUPLICATE_MIN_RELEVANCE = 0.5

LABEL_SYSTEM = (
    "You tag tasks in a team's task portal. Pick the labels from the list that clearly fit "
    f"the task, at most {MAX_SUGGESTED_LABELS}. Use only ids from the list. Pick none if "
    "nothing clearly fits."
)


class LabelPick(BaseModel):
    label_ids: list[int]


EPIC_SYSTEM = (
    "You file tasks into epics (big goals) in a team's task portal. Pick the one epic from "
    "the list that the task clearly belongs to. Pick none if nothing clearly fits."
)


class EpicPick(BaseModel):
    epic_id: int | None


async def _get_task(token: str, task_id: int) -> dict[str, Any]:
    """As the user, so they must be able to see the task (403/404 otherwise)."""
    return (await portal.request(token, "GET", f"/tasks/{task_id}"))["data"]


async def suggest_labels(token: str, task_id: int) -> list[dict[str, Any]]:
    """Team labels that fit the task and aren't on it yet. [] when there's nothing to pick."""
    task = await _get_task(token, task_id)
    current = {label["id"] for label in task.get("labels") or []}
    room = MAX_LABELS_PER_TASK - len(current)
    team_labels = (await portal.request(token, "GET", f"/teams/{task['team_id']}/labels"))["data"]
    choices = [
        {"id": label["id"], "name": label["name"]}
        for label in team_labels
        if label.get("is_active", True) and label["id"] not in current
    ]
    if room <= 0 or not choices:
        return []

    description = (task.get("description") or "")[:DESCRIPTION_CHARS]
    prompt = (
        f"Labels: {json.dumps(choices, ensure_ascii=False)}\n"
        f"Already on the task: {[label['name'] for label in task.get('labels') or []]}\n\n"
        f"<task>\nTitle: {task['title']}\nType: {task.get('type_name') or ''}\n"
        f"Description: {description}\n</task>"
    )
    pick = await llm.generate_structured(
        [{"role": "user", "content": redact(prompt)}],
        output_type=LabelPick,
        model=settings.title_model,  # small, fast model is enough here
        system=LABEL_SYSTEM,
        max_tokens=200,
    )

    # Never trust ids from the model: keep only ones offered, in team order
    picked = set(pick.label_ids)
    by_id = {label["id"]: label for label in team_labels}
    ids = [c["id"] for c in choices if c["id"] in picked]
    limit = min(room, MAX_SUGGESTED_LABELS)
    return [
        {"id": i, "name": by_id[i]["name"], "color": by_id[i].get("color")} for i in ids[:limit]
    ]


async def find_duplicates(db: AsyncSession, token: str, task_id: int) -> list[dict[str, Any]]:
    """Tasks in the same team that look like the same work (search by meaning).

    Skips the task itself and tasks already linked to it."""
    task, links = await asyncio.gather(
        _get_task(token, task_id),
        portal.request(token, "GET", f"/tasks/{task_id}/links"),
    )
    skip = {task_id} | {link["task"]["id"] for link in links["data"]}
    query = f"{task['title']}\n{(task.get('description') or '')[:DESCRIPTION_CHARS]}".strip()

    hits = await indexing.search(db, [task["team_id"]], query, MAX_DUPLICATES + len(skip))
    return [
        hit
        for hit in hits
        if hit["task_id"] not in skip and hit["relevance"] >= DUPLICATE_MIN_RELEVANCE
    ][:MAX_DUPLICATES]


async def suggest_epic(token: str, task_id: int) -> dict[str, Any] | None:
    """The open epic of the task's project that fits it, or None. Suggests only."""
    task = await _get_task(token, task_id)
    if not task.get("project_id") or task.get("epic_id"):
        return None  # no project, or already in an epic
    epics = (await portal.request(token, "GET", f"/projects/{task['project_id']}/epics"))["data"]
    choices = [
        {"id": e["id"], "name": e["name"], "description": (e.get("description") or "")[:300]}
        for e in epics
        if e.get("status") != EPIC_DONE
    ]
    if not choices:
        return None

    description = (task.get("description") or "")[:DESCRIPTION_CHARS]
    prompt = (
        f"Epics: {json.dumps(choices, ensure_ascii=False)}\n\n"
        f"<task>\nTitle: {task['title']}\nDescription: {description}\n</task>"
    )
    pick = await llm.generate_structured(
        [{"role": "user", "content": redact(prompt)}],
        output_type=EpicPick,
        model=settings.title_model,
        system=EPIC_SYSTEM,
        max_tokens=100,
    )
    # Never trust ids from the model: only an epic that was offered
    match = next((e for e in epics if e["id"] == pick.epic_id), None)
    if match is None or match["id"] not in {c["id"] for c in choices}:
        return None
    return {"id": match["id"], "name": match["name"], "color": match.get("color")}
