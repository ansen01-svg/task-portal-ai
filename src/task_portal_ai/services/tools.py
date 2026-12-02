"""Tools the assistant can use. They all go through the Node API as the logged-in user.

Read tools run right away. Write tools never run from the model: they only create a
pending action, and the user must click Confirm in the UI (see services/actions.py).
"""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.services import embeddings, file_indexing, indexing, llm, portal, project_files
from task_portal_ai.services.llm import ToolSpec
from task_portal_ai.services.redact import redact

CATEGORY = {1: "todo", 2: "in_progress", 3: "done"}
CATEGORY_ID = {v: k for k, v in CATEGORY.items()}
PRIORITY = {1: "low", 2: "medium", 3: "high", 4: "urgent"}
PRIORITY_ID = {v: k for k, v in PRIORITY.items()}
TEAM_ROLE = {1: "lead", 2: "member"}
# Node's TaskLinkType: "this task <link> the other task"
EPIC_DONE = 2  # Node: epics.status 1 = open, 2 = done
LINK_TYPE_ID = {"blocks": 1, "relates_to": 2, "duplicates": 3}
MAX_LABELS_PER_TASK = 5

TASK_FIELDS = (
    "id",
    "task_code",
    "title",
    "team_id",
    "project_name",
    "status_name",
    "type_name",
    "assignee_id",
    "assignee_name",
    "due_date",
    "is_overdue",
    "parent_id",
    "epic_id",
    "epic_name",
)

LIST_LIMIT_MAX = 50


class ToolInputError(Exception):
    pass


def to_json(data: Any) -> str:
    """Compact JSON for the model, with contact details removed."""
    return redact(json.dumps(data, ensure_ascii=False, default=str))


def slim_task(task: dict[str, Any]) -> dict[str, Any]:
    out = {k: task.get(k) for k in TASK_FIELDS}
    out["status"] = CATEGORY.get(task.get("status_category") or 0)
    out["priority"] = PRIORITY.get(task.get("priority") or 0)
    out["is_overdue"] = bool(task.get("is_overdue"))
    out["is_blocked"] = bool(task.get("is_blocked"))  # an open task "blocks" it
    out["labels"] = [label["name"] for label in task.get("labels") or []]
    return out


# ---------- Read tools ----------


async def get_workspace(token: str, _input: dict[str, Any]) -> Any:
    teams = (await portal.request(token, "GET", "/teams"))["data"]
    projects = (await portal.request(token, "GET", "/projects", params={"status": 1}))["data"]

    async def team_details(team: dict[str, Any]) -> dict[str, Any]:
        tid = team["id"]
        members, statuses, types, labels = await asyncio.gather(
            portal.request(token, "GET", f"/teams/{tid}/members"),
            portal.request(token, "GET", f"/teams/{tid}/task-statuses"),
            portal.request(token, "GET", f"/teams/{tid}/task-types"),
            portal.request(token, "GET", f"/teams/{tid}/labels"),
        )
        return {
            "id": tid,
            "name": team["name"],
            # No phone numbers: only what the assistant needs to assign work
            "members": [
                {"user_id": m["user_id"], "name": m["name"], "role": TEAM_ROLE.get(m["role"])}
                for m in members["data"]
            ],
            "statuses": [
                {"id": s["id"], "name": s["name"], "category": CATEGORY.get(s["category"])}
                for s in statuses["data"]
                if s.get("is_active", True)
            ],
            "task_types": [
                {"id": t["id"], "name": t["name"]}
                for t in types["data"]
                if t.get("is_active", True)
            ],
            "labels": [
                {"id": label["id"], "name": label["name"]}
                for label in labels["data"]
                if label.get("is_active", True)
            ],
            "projects": [
                {"id": p["id"], "code": p["code"], "name": p["name"]}
                for p in projects
                if p["team_id"] == tid
            ],
        }

    return {"teams": await asyncio.gather(*(team_details(t) for t in teams))}


async def list_tasks(token: str, data: dict[str, Any]) -> Any:
    limit = min(int(data.get("limit") or 20), LIST_LIMIT_MAX)
    params: dict[str, Any] = {"limit": limit}
    for key in ("team_id", "project_id", "due_date", "search", "type_id", "label_id", "epic_id"):
        if data.get(key) not in (None, ""):
            params[key] = data[key]
    if data.get("status") in CATEGORY_ID:
        params["category"] = CATEGORY_ID[data["status"]]
    if data.get("priority") in PRIORITY_ID:
        params["priority"] = PRIORITY_ID[data["priority"]]
    if data.get("open"):
        params["open"] = "true"
    if data.get("overdue"):
        params["overdue"] = "true"

    path = "/tasks"
    assignee = data.get("assignee")
    if assignee == "me":
        path = "/tasks/my"
    elif assignee == "unassigned":
        params["assignee_id"] = "none"
    elif assignee not in (None, ""):
        params["assignee_id"] = assignee

    body = await portal.request(token, "GET", path, params=params)
    return {
        "total": body["pagination"]["total"],
        "showing": len(body["data"]),
        "tasks": [slim_task(t) for t in body["data"]],
    }


TASK_CODE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)-(\d+)$")


async def resolve_task_id(token: str, ref: str | int) -> int:
    """Accepts a numeric id, TASK-57 or a project code like CRRMS-42."""
    ref = str(ref).strip()
    if ref.isdigit():
        return int(ref)
    match = TASK_CODE.match(ref)
    if not match:
        raise ToolInputError(f"'{ref}' is not a task id or code like CRRMS-42")
    code, number = match.group(1).upper(), int(match.group(2))
    if code == "TASK":
        return number

    projects = (await portal.request(token, "GET", "/projects"))["data"]
    project = next((p for p in projects if p["code"].upper() == code), None)
    if project is None:
        raise ToolInputError(f"No project with code {code} that you can see")
    body = await portal.request(
        token, "GET", "/tasks", params={"project_id": project["id"], "limit": 200}
    )
    task = next((t for t in body["data"] if t.get("task_code", "").upper() == ref.upper()), None)
    if task is None:
        raise ToolInputError(f"Task {ref} not found")
    return task["id"]


async def get_task(token: str, data: dict[str, Any]) -> Any:
    task_id = await resolve_task_id(token, data["task"])
    task, comments, links = await asyncio.gather(
        portal.request(token, "GET", f"/tasks/{task_id}"),
        portal.request(token, "GET", f"/tasks/{task_id}/comments"),
        portal.request(token, "GET", f"/tasks/{task_id}/links"),
    )
    t = task["data"]
    return {
        **slim_task(t),
        "description": t.get("description"),
        "creator_name": t.get("creator_name"),
        "created_at": t.get("created_at"),
        "watchers": [w.get("name") for w in t.get("watchers") or []],
        # Worded from this task's side, e.g. "is blocked by CRRMS-12 Set up DB (done)"
        "links": [
            {
                "link": link["label"],
                "task_id": link["task"]["id"],
                "task_code": link["task"].get("task_code"),
                "title": link["task"].get("title"),
                "status": CATEGORY.get(link["task"].get("status_category") or 0),
            }
            for link in links["data"]
        ],
        "comments": [
            {"by": c.get("user_name"), "at": c.get("created_at"), "text": c.get("comment")}
            for c in comments["data"]
        ],
    }


SEARCH_LIMIT_MAX = 10


async def search_tasks(token: str, data: dict[str, Any]) -> Any:
    query = str(data.get("query") or "").strip()
    if not query:
        raise ToolInputError("query is empty")
    limit = min(int(data.get("limit") or 6), SEARCH_LIMIT_MAX)
    # Live from Node, so someone removed from a team stops seeing its tasks at once
    team_ids = [t["id"] for t in (await portal.request(token, "GET", "/teams"))["data"]]
    async with AsyncSessionLocal() as db:
        results = await indexing.search(db, team_ids, query, limit)
    return {"results": results}


WORKLOAD_PAGE_SIZE = 200  # Node's max page size
WORKLOAD_MAX_PAGES = 5


async def fetch_open_tasks(token: str, team_id: Any = None) -> tuple[list[dict[str, Any]], int]:
    """Open tasks (all the user's teams, or one), a few pages at most. Returns (tasks, total)."""
    params: dict[str, Any] = {"open": "true", "limit": WORKLOAD_PAGE_SIZE}
    if team_id not in (None, ""):
        params["team_id"] = team_id

    tasks: list[dict[str, Any]] = []
    total = 0
    for page in range(1, WORKLOAD_MAX_PAGES + 1):
        body = await portal.request(token, "GET", "/tasks", params={**params, "page": page})
        tasks += body["data"]
        total = body["pagination"]["total"]
        if len(tasks) >= total or not body["data"]:
            break
    return tasks, total


async def get_workload(token: str, data: dict[str, Any]) -> Any:
    """Open tasks per assignee: total, overdue, due in the next 7 days, high/urgent."""
    today = date.fromisoformat(str(data["today"]))
    week_end = today + timedelta(days=7)
    tasks, total = await fetch_open_tasks(token, data.get("team_id"))

    people: dict[Any, dict[str, Any]] = {}
    for t in tasks:
        key = t.get("assignee_id")
        row = people.setdefault(
            key,
            {
                "assignee_id": key,
                "name": t.get("assignee_name") if key else "Unassigned",
                "open": 0,
                "overdue": 0,
                "due_next_7_days": 0,
                "high_or_urgent": 0,
            },
        )
        row["open"] += 1
        if t.get("is_overdue"):
            row["overdue"] += 1
        due = t.get("due_date")
        if due and today <= date.fromisoformat(str(due)[:10]) <= week_end:
            row["due_next_7_days"] += 1
        if (t.get("priority") or 0) >= PRIORITY_ID["high"]:
            row["high_or_urgent"] += 1

    return {
        "open_tasks": total,
        "counted": len(tasks),  # less than open_tasks only for very large teams
        "people": sorted(people.values(), key=lambda r: (-r["overdue"], -r["open"])),
    }


DOC_CHARS_MAX = 20_000


async def list_epics(token: str, data: dict[str, Any]) -> Any:
    """A project's epics with progress (done of total tasks)."""
    project_id = int(data["project_id"])
    epics = (await portal.request(token, "GET", f"/projects/{project_id}/epics"))["data"]
    return {
        "epics": [
            {
                "id": e["id"],
                "name": e["name"],
                "description": (e.get("description") or "")[:300],
                "status": "done" if e.get("status") == EPIC_DONE else "open",
                "due_date": e.get("due_date"),
                "total_tasks": e.get("total_tasks", 0),
                "done_tasks": e.get("done_tasks", 0),
            }
            for e in epics
        ]
    }


async def search_docs(token: str, data: dict[str, Any]) -> Any:
    query = str(data.get("query") or "").strip()
    if not query:
        raise ToolInputError("query is empty")
    limit = min(int(data.get("limit") or 5), SEARCH_LIMIT_MAX)
    project_id = data.get("project_id")
    team_ids = [t["id"] for t in (await portal.request(token, "GET", "/teams"))["data"]]
    async with AsyncSessionLocal() as db:
        results = await indexing.search_docs(
            db, team_ids, query, limit, int(project_id) if project_id else None
        )
    return {"results": results}


async def get_doc(token: str, data: dict[str, Any]) -> Any:
    """A whole doc, as the user (the portal checks they can see the project)."""
    project_id, doc_id = int(data["project_id"]), int(data["doc_id"])
    doc = (await portal.request(token, "GET", f"/projects/{project_id}/docs/{doc_id}"))["data"]
    content = doc.get("content") or ""
    return {
        "doc_id": doc["id"],
        "project_id": project_id,
        "title": doc["title"],
        "updated_at": doc.get("updated_at"),
        "updated_by": doc.get("updated_by_name"),
        "content": content[:DOC_CHARS_MAX],
        "truncated": len(content) > DOC_CHARS_MAX,
    }


async def search_files(token: str, data: dict[str, Any]) -> Any:
    query = str(data.get("query") or "").strip()
    if not query:
        raise ToolInputError("query is empty")
    limit = min(int(data.get("limit") or 8), SEARCH_LIMIT_MAX)
    project_id = data.get("project_id")
    team_ids = [t["id"] for t in (await portal.request(token, "GET", "/teams"))["data"]]
    async with AsyncSessionLocal() as db:
        results = await file_indexing.search_files(
            db, team_ids, query, limit, int(project_id) if project_id else None
        )
    return {"results": results}


async def list_project_files(token: str, data: dict[str, Any]) -> Any:
    return await project_files.list_files(token, int(data["project_id"]))


async def read_project_file(token: str, data: dict[str, Any]) -> Any:
    """Text, Word, PDF or image from a project's Files / Gallery, read as the user."""
    try:
        return await project_files.read_file(
            token,
            int(data["project_id"]),
            int(data["file_id"]),
            str(data["question"]) if data.get("question") else None,
        )
    except (project_files.FileError, llm.LLMError) as exc:
        raise ToolInputError(str(exc)) from exc


READ_TOOLS: dict[str, Callable[[str, dict[str, Any]], Awaitable[Any]]] = {
    "get_workspace": get_workspace,
    "list_tasks": list_tasks,
    "get_task": get_task,
    "search_tasks": search_tasks,
    "get_workload": get_workload,
    "search_docs": search_docs,
    "get_doc": get_doc,
    "search_files": search_files,
    "list_epics": list_epics,
    "list_project_files": list_project_files,
    "read_project_file": read_project_file,
}


# ---------- Write tools (run only after the user confirms) ----------


@dataclass
class WriteTool:
    method: str
    path: Callable[[dict[str, Any]], str]
    body: Callable[[dict[str, Any]], dict[str, Any]]


def _only(data: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: data[k] for k in keys if k in data}


def _create_body(data: dict[str, Any]) -> dict[str, Any]:
    body = _only(
        data,
        "team_id",
        "project_id",
        "title",
        "description",
        "type_id",
        "status_id",
        "assignee_id",
        "due_date",
        "parent_id",
        "epic_id",
    )
    if data.get("priority") in PRIORITY_ID:
        body["priority"] = PRIORITY_ID[data["priority"]]
    return body


def _update_body(data: dict[str, Any]) -> dict[str, Any]:
    body = _only(data, "title", "description", "type_id")
    if data.get("priority") in PRIORITY_ID:
        body["priority"] = PRIORITY_ID[data["priority"]]
    return body


WRITE_TOOLS: dict[str, WriteTool] = {
    "create_task": WriteTool("POST", lambda d: "/tasks", _create_body),
    "update_task": WriteTool("PUT", lambda d: f"/tasks/{d['task_id']}", _update_body),
    "change_status": WriteTool(
        "PATCH", lambda d: f"/tasks/{d['task_id']}/status", lambda d: _only(d, "status_id")
    ),
    "assign_task": WriteTool(
        "PATCH",
        lambda d: f"/tasks/{d['task_id']}/assign",
        lambda d: {"assignee_id": d.get("assignee_id")},
    ),
    "change_deadline": WriteTool(
        "PATCH",
        lambda d: f"/tasks/{d['task_id']}/deadline",
        lambda d: {"due_date": d.get("due_date"), **_only(d, "reason")},
    ),
    "add_comment": WriteTool(
        "POST", lambda d: f"/tasks/{d['task_id']}/comments", lambda d: _only(d, "comment")
    ),
    "set_labels": WriteTool(
        "PUT", lambda d: f"/tasks/{d['task_id']}/labels", lambda d: _only(d, "label_ids")
    ),
    "set_epic": WriteTool(
        "PUT", lambda d: f"/tasks/{d['task_id']}/epic", lambda d: {"epic_id": d.get("epic_id")}
    ),
    "link_tasks": WriteTool(
        "POST",
        lambda d: f"/tasks/{d['task_id']}/links",
        lambda d: {"task_ref": str(d["other_task"]), "type": LINK_TYPE_ID[d["link"]]},
    ),
}


async def execute_write(token: str, tool: str, data: dict[str, Any]) -> dict[str, Any]:
    """Runs a confirmed write against Node. Raises portal.PortalError on failure."""
    spec = WRITE_TOOLS[tool]
    body = await portal.request(token, spec.method, spec.path(data), json=spec.body(data))
    if isinstance(body, dict) and isinstance(body.get("data"), dict):
        return body["data"]  # e.g. {"id": 12, "task_code": "CRRMS-43"} for create_task
    return {}


# ---------- Specs sent to the model ----------

SUMMARY = {
    "type": "string",
    "description": "One line shown to the user on the Confirm button, using names "
    "(e.g. 'Assign CRRMS-42 Fix login to Ravi'), not ids.",
}
TASK_ID = {"type": "integer", "description": "Numeric task id (from list_tasks / get_task)."}
PRIORITY_SCHEMA = {"type": "string", "enum": list(PRIORITY_ID)}
DATE = {"type": "string", "description": "YYYY-MM-DD"}


def _write_spec(name: str, description: str, props: dict[str, Any], required: list[str]):
    return ToolSpec(
        name=name,
        description=description + " Needs the user's confirmation in the UI before it runs.",
        input_schema={
            "type": "object",
            "properties": {**props, "summary": SUMMARY},
            "required": [*required, "summary"],
            "additionalProperties": False,
        },
    )


TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="get_workspace",
        description="The user's teams with members (user_id, name, lead/member), statuses, "
        "task types, labels and active projects. Call this first to find ids for filters "
        "and changes.",
        input_schema={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="list_tasks",
        description="List tasks the user can see, live from the portal. Use for exact questions "
        "(my tasks, overdue, due on a date, a project's open tasks). Search matches titles only.",
        input_schema={
            "type": "object",
            "properties": {
                "assignee": {
                    "description": "'me', 'unassigned' or a user_id",
                    "anyOf": [{"type": "string"}, {"type": "integer"}],
                },
                "team_id": {"type": "integer"},
                "project_id": {
                    "description": "Project id, or 'none' for tasks without a project",
                    "anyOf": [{"type": "integer"}, {"type": "string", "enum": ["none"]}],
                },
                "status": {"type": "string", "enum": list(CATEGORY_ID)},
                "open": {"type": "boolean", "description": "Only tasks not done"},
                "overdue": {"type": "boolean"},
                "due_date": {**DATE, "description": "Tasks due exactly on this day (YYYY-MM-DD)"},
                "priority": PRIORITY_SCHEMA,
                "search": {"type": "string", "description": "Words in the title"},
                "label_id": {"type": "integer", "description": "From get_workspace labels"},
                "epic_id": {"type": "integer", "description": "From list_epics"},
                "limit": {"type": "integer", "minimum": 1, "maximum": LIST_LIMIT_MAX},
            },
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_task",
        description="One task with its description, comments, labels, watchers and links "
        "(blocks / is blocked by, relates to, duplicates).",
        input_schema={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Task code like CRRMS-42 or TASK-57, or the numeric id",
                }
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="search_tasks",
        description="Search the user's teams' tasks by meaning: titles, descriptions, comments "
        "and attachment names. Use for 'what did we decide about X', 'any task about Y', "
        "'who worked on Z'. Results can be a few seconds old; use get_task for current details.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words"},
                "limit": {"type": "integer", "minimum": 1, "maximum": SEARCH_LIMIT_MAX},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="search_docs",
        description="Search project docs (written notes, specs, decisions, how-tos) by meaning. "
        "Use for questions about how something works or was decided. Results are snippets: "
        "call get_doc for the full text. Cite the doc title in your answer.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words"},
                "project_id": {"type": "integer", "description": "Limit to one project"},
                "limit": {"type": "integer", "minimum": 1, "maximum": SEARCH_LIMIT_MAX},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_doc",
        description="The full text of one project doc (ids come from search_docs).",
        input_schema={
            "type": "object",
            "properties": {"project_id": {"type": "integer"}, "doc_id": {"type": "integer"}},
            "required": ["project_id", "doc_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="search_files",
        description="Search the text inside project files (PDF, Word, text; scanned PDFs too) by "
        "meaning. Use for questions about a tender, contract, spec or report that was uploaded. "
        "Results are snippets with file name and page: always cite them like (file, p. 12). "
        "For more of a file call read_project_file.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in plain words"},
                "project_id": {"type": "integer", "description": "Limit to one project"},
                "limit": {"type": "integer", "minimum": 1, "maximum": SEARCH_LIMIT_MAX},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="list_project_files",
        description="The files and images uploaded to a project (Files and Gallery): name, "
        "type, size. Use to find a file before reading it.",
        input_schema={
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
            "required": ["project_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="read_project_file",
        description="Read one project file: text, Word, PDF (scanned too) or an image "
        "(photo, screenshot, diagram). Ids come from list_project_files. For images and "
        "scanned PDFs pass a specific question when the user asked one.",
        input_schema={
            "type": "object",
            "properties": {
                "project_id": {"type": "integer"},
                "file_id": {"type": "integer"},
                "question": {
                    "type": "string",
                    "description": "What to look for in an image or scanned PDF",
                },
            },
            "required": ["project_id", "file_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="list_epics",
        description="A project's epics (big goals that group tasks) with progress: done and "
        "total tasks. Use for 'how is epic X going', 'what epics do we have'. Then use "
        "list_tasks with epic_id for the tasks.",
        input_schema={
            "type": "object",
            "properties": {"project_id": {"type": "integer"}},
            "required": ["project_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="get_workload",
        description="Open-task counts per person (open, overdue, due in the next 7 days, "
        "high/urgent), most overdue first. Use for 'who is overloaded', 'team workload', "
        "'how busy is X'. Then use list_tasks for the actual tasks.",
        input_schema={
            "type": "object",
            "properties": {
                "today": {**DATE, "description": "Today's date (YYYY-MM-DD)"},
                "team_id": {"type": "integer", "description": "Omit for all the user's teams"},
            },
            "required": ["today"],
            "additionalProperties": False,
        },
    ),
    _write_spec(
        "create_task",
        "Create a task in a project (project_id) or directly in a team (team_id). "
        "Members can only assign to themselves; leads can assign to anyone in the team.",
        {
            "project_id": {"type": "integer"},
            "team_id": {"type": "integer", "description": "Only when there is no project"},
            "title": {"type": "string"},
            "description": {"type": "string"},
            "type_id": {"type": "integer"},
            "status_id": {"type": "integer"},
            "priority": PRIORITY_SCHEMA,
            "assignee_id": {"type": "integer"},
            "due_date": DATE,
            "parent_id": {"type": "integer", "description": "Makes it a subtask"},
            "epic_id": {"type": "integer", "description": "Epic of the project (list_epics)"},
        },
        ["title"],
    ),
    _write_spec(
        "update_task",
        "Edit a task's title, description, type or priority. Keep existing description text "
        "unless the user asks to replace it.",
        {
            "task_id": TASK_ID,
            "title": {"type": "string"},
            "description": {"type": "string"},
            "type_id": {"type": "integer"},
            "priority": PRIORITY_SCHEMA,
        },
        ["task_id"],
    ),
    _write_spec(
        "change_status",
        "Move a task to another status of its team (assignee or lead only).",
        {"task_id": TASK_ID, "status_id": {"type": "integer"}},
        ["task_id", "status_id"],
    ),
    _write_spec(
        "assign_task",
        "Assign a task (leads), pick up an unassigned task yourself, or unassign (null).",
        {"task_id": TASK_ID, "assignee_id": {"type": ["integer", "null"]}},
        ["task_id", "assignee_id"],
    ),
    _write_spec(
        "change_deadline",
        "Set, change or remove (null) a deadline. Leads only. Changing an existing deadline "
        "needs a reason: ask the user for it.",
        {
            "task_id": TASK_ID,
            "due_date": {"type": ["string", "null"], "description": "YYYY-MM-DD or null"},
            "reason": {"type": "string"},
        },
        ["task_id", "due_date"],
    ),
    _write_spec(
        "add_comment",
        "Add a comment to a task as the user.",
        {"task_id": TASK_ID, "comment": {"type": "string"}},
        ["task_id", "comment"],
    ),
    _write_spec(
        "set_labels",
        f"Replace a task's labels with this list (max {MAX_LABELS_PER_TASK}). To add one, "
        "send the current labels plus the new one; [] removes all. Label ids come from "
        "get_workspace. Any team member can do this.",
        {
            "task_id": TASK_ID,
            "label_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "maxItems": MAX_LABELS_PER_TASK,
            },
        },
        ["task_id", "label_ids"],
    ),
    _write_spec(
        "set_epic",
        "Put a task in an epic of its project, or take it out (null). Epic ids come from "
        "list_epics. Any team member can do this.",
        {"task_id": TASK_ID, "epic_id": {"type": ["integer", "null"]}},
        ["task_id", "epic_id"],
    ),
    _write_spec(
        "link_tasks",
        "Link two tasks of the same team: task_id blocks / relates_to / duplicates "
        "other_task. Use search_tasks to find likely duplicates first.",
        {
            "task_id": TASK_ID,
            "link": {"type": "string", "enum": list(LINK_TYPE_ID)},
            "other_task": {
                "type": "string",
                "description": "The other task's code like CRRMS-42, or its numeric id",
            },
        },
        ["task_id", "link", "other_task"],
    ),
]


async def run_read_tool(token: str, name: str, data: dict[str, Any]) -> tuple[str, bool]:
    """Runs a read tool. Returns (output for the model, is_error)."""
    try:
        return to_json(await READ_TOOLS[name](token, data)), False
    except portal.PortalError as exc:
        return f"Portal error {exc.status}: {exc.message}", True
    except embeddings.EmbeddingError:
        return "Search is not available right now. Use list_tasks instead.", True
    except (ToolInputError, KeyError, ValueError, TypeError) as exc:
        return f"Invalid input: {exc}", True
