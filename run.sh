#!/usr/bin/env bash
set -e
docker compose up -d
uv run alembic upgrade head
uv run uvicorn task_portal_ai.main:app --reload --host 0.0.0.0 --port 8001  # Bobby uses 8000
