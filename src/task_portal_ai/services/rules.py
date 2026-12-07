"""Turns an admin's words into an automation rule. Suggests only: nothing is saved here.

The model fills in a flat draft; code maps it to the portal's rule format and keeps only
ids from the team's own lists. The portal validates the rule again when it is saved.
"""

import asyncio
from typing import Any

from task_portal_ai.core.config import settings
from task_portal_ai.schemas.rules import RuleDraft
from task_portal_ai.services import llm, portal
from task_portal_ai.services.redact import redact

MAX_MESSAGE_CHARS = 200

SYSTEM = """You turn a team admin's words into one automation rule for a task portal.
A rule has conditions (all must hold) and ONE action. It runs once a day on the team's open tasks.

Conditions (set the ones the words ask for; leave the rest at 0 / false / []):
- overdue_days_min: deadline passed at least N days ago (1-365)
- due_within_days: deadline is within the next N days (1-60); do not combine with overdue_days_min
- unassigned: true for tasks nobody is assigned to
- assignee_id: only tasks of this person (id from the member list)
- assignee_open_min: the assignee has at least N open tasks
  (use for "overloaded" / "more than N tasks")
- status_ids: only tasks in these statuses (ids from the status list)
- priority_min: 1 Low, 2 Medium, 3 High, 4 Urgent
- label_id: only tasks with this label (id from the label list)

Actions (pick exactly one):
- assign_user: give the task to one named person (action_user_id from the member list)
- assign_least_loaded: give the task to the member with the fewest open tasks (workload balancing)
- postpone_deadline: move the deadline later by action_days (1-30)
- change_status: move the task to action_status_id (id from the status list)
- notify: tell the assignee (team leads if unassigned); action_message is the text
  (max 200 characters)

Rules for you:
- Use only ids from the lists. Never invent an id. If the words name a person, status or
  label that is not in the lists, set problem to a short sentence saying what is missing
  and set action_type to none.
- If the words ask for something the conditions and actions above cannot do, set problem to a short
  sentence saying what cannot be done and set action_type to none.
- Always require at least one condition. name is a short title (max 60 characters).
- Do not decide prices, budgets or anything outside the lists above."""


def build_definition(
    draft: RuleDraft,
    status_ids: set[int],
    member_ids: set[int],
    label_ids: set[int],
) -> tuple[dict[str, Any] | None, str | None]:
    """The draft as the portal's rule format, or (None, problem). Drops nothing silently:
    an id outside the team's lists is a problem, not something to guess around."""
    if draft.problem.strip() or draft.action_type == "none":
        return None, draft.problem.strip() or "That cannot be turned into a rule."

    conditions: dict[str, Any] = {}
    if draft.overdue_days_min > 0:
        conditions["overdue_days_min"] = draft.overdue_days_min
    if draft.due_within_days > 0:
        conditions["due_within_days"] = draft.due_within_days
    if draft.unassigned:
        conditions["unassigned"] = True
    if draft.assignee_id:
        if draft.assignee_id not in member_ids:
            return None, "The person named in the conditions is not in this team."
        conditions["assignee_id"] = draft.assignee_id
    if draft.assignee_open_min > 0:
        conditions["assignee_open_min"] = draft.assignee_open_min
    if draft.status_ids:
        if not set(draft.status_ids) <= status_ids:
            return None, "A status in the conditions is not in this team."
        conditions["status_ids"] = sorted(set(draft.status_ids))
    if draft.priority_min > 0:
        conditions["priority_min"] = draft.priority_min
    if draft.label_id:
        if draft.label_id not in label_ids:
            return None, "The label in the conditions is not in this team."
        conditions["label_id"] = draft.label_id
    if not conditions:
        return None, "Say which tasks the rule is about (for example overdue, unassigned)."

    action: dict[str, Any] = {"type": draft.action_type}
    if draft.action_type == "assign_user":
        if draft.action_user_id not in member_ids:
            return None, "The person to assign to is not in this team."
        action["user_id"] = draft.action_user_id
    elif draft.action_type == "postpone_deadline":
        if not 1 <= draft.action_days <= 30:
            return None, "Say how many days to postpone (1 to 30)."
        action["days"] = draft.action_days
    elif draft.action_type == "change_status":
        if draft.action_status_id not in status_ids:
            return None, "The status to move tasks to is not in this team."
        action["status_id"] = draft.action_status_id
    elif draft.action_type == "notify":
        message = draft.action_message.strip()[:MAX_MESSAGE_CHARS]
        if not message:
            return None, "Say what the notification should say."
        action["message"] = message

    return {"conditions": conditions, "action": action}, None


async def parse_rule(
    token: str, team_id: int, text: str
) -> tuple[str, dict[str, Any] | None, str | None]:
    """(name, definition, problem). Raises portal.PortalError (403 for non-admins), llm.LLMError."""
    # Only admins can read the rules list, so this doubles as the admin check
    await portal.request(token, "GET", f"/admin/rules?team_id={team_id}")
    statuses, members, labels = await asyncio.gather(
        portal.request(token, "GET", f"/teams/{team_id}/task-statuses"),
        portal.request(token, "GET", f"/teams/{team_id}/members"),
        portal.request(token, "GET", f"/teams/{team_id}/labels"),
    )
    status_list = [
        {"id": s["id"], "name": s["name"]} for s in statuses["data"] if s.get("is_active", True)
    ]
    member_list = [{"id": m["user_id"], "name": m["name"]} for m in members["data"]]
    label_list = [
        {"id": x["id"], "name": x["name"]} for x in labels["data"] if x.get("is_active", True)
    ]

    prompt = (
        f"Statuses: {status_list}\nMembers: {member_list}\nLabels: {label_list}\n\n"
        f"<words>\n{text}\n</words>"
    )
    draft = await llm.generate_structured(
        [{"role": "user", "content": redact(prompt)}],
        output_type=RuleDraft,
        model=settings.chat_model,
        system=SYSTEM,
        max_tokens=600,
    )
    definition, problem = build_definition(
        draft,
        {s["id"] for s in status_list},
        {m["id"] for m in member_list},
        {x["id"] for x in label_list},
    )
    return draft.name.strip()[:100] or "New rule", definition, problem
