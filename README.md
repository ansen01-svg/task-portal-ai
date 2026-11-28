# task-portal-ai

AI service for the Task Portal (Workboard): chat, tool calling, RAG, agents.
FastAPI + SQLAlchemy async + Postgres/pgvector + Anthropic.

- The Node API (task-portal-api) is the source of truth. This service never touches MySQL.
- Auth: verifies the portal's `access_token` cookie (JWT signed by Node with `ACCESS_TOKEN_SECRET`).
- Own Postgres stores only conversations, messages and embeddings.

## Run locally

```bash
cp .env.example .env        # set ACCESS_TOKEN_SECRET to the Node API's value
./run.sh                    # Postgres on :5434, API on :8001
```

- http://localhost:8001/health
- http://localhost:8001/docs
- `GET /api/v1/me` — the logged-in portal user (from the cookie or `Authorization: Bearer`)

## Checks

```bash
./scripts/check.sh          # ruff, format, pyright, alembic check, pytest
```

Tests use the `task_portal_ai_test` database (created by `docker/init-db.sql`).
