"""A tiny fake of task-portal-api (Node) for tests, served through httpx.MockTransport."""

import json
from typing import Any

import httpx
import jwt

TASK = {
    "id": 7,
    "task_code": "CRRMS-42",
    "title": "Fix renewal fee",
    "team_id": 1,
    "project_name": "CRRMS",
    "status_name": "In Progress",
    "status_category": 2,
    "type_name": "Task",
    "priority": 3,
    "assignee_id": 1,
    "assignee_name": "Ansen",
    "due_date": "2026-11-20",
    "is_overdue": 1,
    "parent_id": None,
    "description": "Call Ravi on 9876543210 or mail ravi@example.com",
    "creator_name": "Lead",
    "created_at": "2026-11-01T10:00:00Z",
    "is_blocked": 1,
    "project_id": 3,
    "epic_id": None,
    "epic_name": None,
    "labels": [{"id": 21, "name": "backend", "color": "blue"}],
    "watchers": [{"id": 1, "name": "Ansen"}],
}

LABELS = [
    {"id": 21, "name": "backend", "color": "blue", "is_active": True},
    {"id": 22, "name": "billing", "color": "gold", "is_active": True},
    {"id": 23, "name": "ui", "color": "cyan", "is_active": True},
    {"id": 24, "name": "old", "color": "red", "is_active": False},
]

EPICS = [
    {
        "id": 31,
        "project_id": 3,
        "name": "Renewals revamp",
        "description": "Fees, reminders and receipts for renewals",
        "color": "blue",
        "status": 1,
        "due_date": "2026-12-31",
        "total_tasks": 4,
        "done_tasks": 1,
    },
    {"id": 32, "project_id": 3, "name": "Old work", "color": "red", "status": 2},
    {"id": 33, "project_id": 3, "name": "Login", "description": "", "color": "cyan", "status": 1},
]

LINKS = [
    {
        "id": 1,
        "type": 1,
        "label": "is blocked by",
        "task": {"id": 9, "task_code": "CRRMS-40", "title": "Set up DB", "status_category": 2},
    }
]


INTERNAL_KEY = "test-internal-key"


def _user_id(request: httpx.Request) -> int:
    token = request.headers["authorization"][7:]
    return int(jwt.decode(token, options={"verify_signature": False})["id"])


class FakePortal:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.fail_with: tuple[int, str] | None = None  # make every write fail
        # What /internal/tasks/:id/full serves (tests add/remove tasks)
        self.full_tasks: dict[int, dict[str, Any]] = {}
        self.full_docs: dict[int, dict[str, Any]] = {}  # /internal/docs/:id/full
        self.deactivated: set[int] = set()  # /auth/account says 401 for these users
        self.roles: dict[int, int] = {}  # current role per user (default member)
        self.members: list[dict[str, Any]] = [
            {"user_id": 1, "name": "Ansen", "role": 1, "phone": "9876543210"}
        ]
        self.tasks: list[dict[str, Any]] = [dict(TASK)]  # what GET /tasks lists
        self.fail_titles: set[str] = set()  # POST /tasks with these titles fails
        self.created = 0  # tasks created so far (each gets the next code)
        # Project 3's files: id -> (name, bytes); served as a signed link, like S3
        self.files: dict[int, tuple[str, bytes]] = {}
        # /internal/files/:id: details of each project file (same ids as `files`)
        self.file_meta: dict[int, dict[str, Any]] = {}
        # Project 3's saved tender (what GET /projects/3/tender serves; None = not saved)
        self.tender: dict[str, Any] | None = None
        # Admin-only company records: companies, and items per company id (files in `files`)
        self.companies: list[dict[str, Any]] = []
        self.items: dict[int, list[dict[str, Any]]] = {}
        self.admins: set[int] = {1}  # users who may call /admin/*

    def internal(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-internal-key") != INTERNAL_KEY:
            return httpx.Response(401, json={"status": False, "message": "Invalid internal key"})
        path = request.url.path
        if path == "/internal/tasks/ids":
            return httpx.Response(200, json={"data": sorted(self.full_tasks)})
        if path == "/internal/docs/ids":
            return httpx.Response(200, json={"data": sorted(self.full_docs)})
        if path == "/internal/files/ids":
            return httpx.Response(200, json={"data": sorted(self.file_meta)})
        if path.startswith("/internal/files/"):
            file_id = int(path.split("/")[3])
            if file_id not in self.file_meta:
                return httpx.Response(404, json={"status": False, "message": "File not found"})
            if path.endswith("/download"):
                url = f"https://files.example.com/signed/{file_id}?sig=abc"
                return httpx.Response(200, json={"data": {"url": url}})
            return httpx.Response(200, json={"data": self.file_meta[file_id]})
        if path.startswith("/internal/docs/"):
            doc_id = int(path.split("/")[3])
            if doc_id not in self.full_docs:
                return httpx.Response(404, json={"status": False, "message": "Doc not found"})
            return httpx.Response(200, json={"data": self.full_docs[doc_id]})
        task_id = int(path.split("/")[3])
        if task_id not in self.full_tasks:
            return httpx.Response(404, json={"status": False, "message": "Task not found"})
        return httpx.Response(200, json={"data": self.full_tasks[task_id]})

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method

        if path.startswith("/internal/"):
            return self.internal(request)
        if request.url.host == "files.example.com":
            assert "authorization" not in request.headers  # never send the token to storage
            return httpx.Response(200, content=self.files[int(path.split("/")[2])][1])
        if not request.headers.get("authorization", "").startswith("Bearer "):
            return httpx.Response(401, json={"status": False, "message": "Unauthorized"})
        if method != "GET" and self.fail_with:
            status, message = self.fail_with
            return httpx.Response(status, json={"status": False, "message": message})

        if (method, path) == ("POST", "/tasks"):
            return self.create_task(request)
        if method == "PATCH" and path.endswith("/assign"):
            return self.assign_task(request)

        if path == "/projects/3/files":
            data = [
                {"id": i, "file_name": name, "mime_type": "x", "file_size": len(raw)}
                for i, (name, raw) in self.files.items()
            ]
            return httpx.Response(200, json={"data": data})
        if path.startswith("/projects/3/files/") and path.endswith("/download"):
            file_id = int(path.split("/")[4])
            url = f"https://files.example.com/signed/{file_id}?sig=abc"
            return httpx.Response(200, json={"data": {"url": url}})

        if path == "/projects/3/tender":
            return httpx.Response(200, json={"status": True, "data": self.tender})
        if path.startswith("/admin/"):
            return self.admin(request)

        if path == "/auth/account":
            user_id = _user_id(request)
            if user_id in self.deactivated:
                return httpx.Response(401, json={"status": False, "message": "User not found"})
            return httpx.Response(
                200, json={"data": {"id": user_id, "role": self.roles.get(user_id, 2)}}
            )

        routes: dict[tuple[str, str], Any] = {
            ("GET", "/teams"): {"data": [{"id": 1, "name": "Dev"}]},
            ("GET", "/projects"): {
                "data": [{"id": 3, "team_id": 1, "code": "CRRMS", "name": "CRRMS"}]
            },
            ("GET", "/projects/3"): {
                "data": {
                    "id": 3,
                    "team_id": 1,
                    "code": "CRRMS",
                    "name": "CRRMS",
                    "description": "Renewals system",
                }
            },
            ("GET", "/projects/3/docs/5"): {
                "data": {
                    "id": 5,
                    "title": "Fee rules",
                    "content": "Renewal fee is 500 for two years. " + "x" * 30_000,
                    "updated_at": "2026-12-01T10:00:00Z",
                    "updated_by_name": "Lead",
                }
            },
            ("GET", "/teams/1/members"): {"data": self.members},
            ("GET", "/teams/1/task-statuses"): {
                "data": [{"id": 11, "name": "Done", "category": 3, "is_active": True}]
            },
            ("GET", "/teams/1/task-types"): {"data": [{"id": 5, "name": "Task", "is_active": 1}]},
            ("GET", "/teams/1/labels"): {"data": LABELS},
            ("GET", "/tasks/7/links"): {"data": LINKS},
            ("GET", "/projects/3/epics"): {"data": EPICS},
            ("PUT", "/tasks/7/epic"): {"status": True},
            ("PUT", "/tasks/7/labels"): {"status": True},
            ("POST", "/tasks/7/links"): {"status": True, "data": {"id": 2}},
            ("GET", "/tasks"): {"data": self.tasks, "pagination": {"total": len(self.tasks)}},
            ("GET", "/tasks/my"): {"data": [TASK], "pagination": {"total": 1}},
            ("GET", "/tasks/7"): {"data": TASK},
            ("GET", "/tasks/7/comments"): {
                "data": [{"user_name": "Lead", "comment": "Any update?", "created_at": "x"}]
            },
            ("PATCH", "/tasks/7/status"): {"status": True},
            ("POST", "/tasks/7/comments"): {"status": True, "data": {"id": 1}},
        }
        body = routes.get((method, path))
        if body is None:
            return httpx.Response(404, json={"status": False, "message": "Not found"})
        return httpx.Response(200, json=body)

    def admin(self, request: httpx.Request) -> httpx.Response:
        """Companies and their records; admins only (the token's id says who is asking)."""
        if _user_id(request) not in self.admins:
            return httpx.Response(403, json={"status": False, "message": "Admins only"})
        path = request.url.path
        if path == "/admin/companies":
            return httpx.Response(200, json={"data": self.companies})
        if path == "/admin/items":
            company_id = int(request.url.params["company_id"])
            return httpx.Response(200, json={"data": self.items.get(company_id, [])})
        file_id = int(path.split("/")[5])  # /admin/items/:id/files/:fileId/download
        url = f"https://files.example.com/signed/{file_id}?sig=abc"
        return httpx.Response(200, json={"data": {"url": url}})

    def create_task(self, request: httpx.Request) -> httpx.Response:
        if self.body(request).get("title") in self.fail_titles:
            return httpx.Response(400, json={"status": False, "message": "Could not create"})
        self.created += 1
        task_id = 7 + self.created
        data = {"id": task_id, "task_code": f"CRRMS-{42 + self.created}"}
        return httpx.Response(200, json={"status": True, "data": data})

    def assign_task(self, request: httpx.Request) -> httpx.Response:
        """Reassigns a task from self.tasks, so later GET /tasks see the change."""
        task_id = int(request.url.path.split("/")[2])
        task = next((t for t in self.tasks if t["id"] == task_id), None)
        if task is None:
            return httpx.Response(404, json={"status": False, "message": "Task not found"})
        task["assignee_id"] = self.body(request)["assignee_id"]
        return httpx.Response(200, json={"status": True})

    def last(self, method: str, path: str) -> httpx.Request:
        return next(r for r in reversed(self.requests) if (r.method, r.url.path) == (method, path))

    @staticmethod
    def body(request: httpx.Request) -> Any:
        return json.loads(request.content)
