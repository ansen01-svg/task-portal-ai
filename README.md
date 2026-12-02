# task-portal-ai

AI service for the Task Portal (Workboard): chat, tool calling, RAG, agents.
FastAPI + SQLAlchemy async + Postgres/pgvector + Anthropic.

- The Node API (task-portal-api) is the source of truth. This service never touches MySQL.
- Auth: verifies the portal's `access_token` cookie (JWT signed by Node with `ACCESS_TOKEN_SECRET`).
- Own Postgres stores only conversations, messages, embeddings and agent runs.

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

## MCP server (Claude Desktop / Claude Code)

`POST /mcp` exposes the assistant's tools over MCP (Streamable HTTP, stateless).
Auth is a personal access token. Each token acts as its owner, and Node decides what
that user can see (their teams only).

1. Create a token in the portal: sidebar → **Connect Claude** → New token (calls
   `POST /api/v1/mcp/tokens` with the portal cookie). The `tpai_...` token is shown once,
   with ready-to-copy commands. Revoke tokens on the same page.
2. Claude Code:
   ```bash
   claude mcp add --transport http workboard https://ai.workboard.goodair.ai/mcp \
     --header "Authorization: Bearer tpai_..."
   ```
3. Claude Desktop (`claude_desktop_config.json`):
   ```json
   {"mcpServers": {"workboard": {
     "command": "npx",
     "args": ["-y", "mcp-remote", "https://ai.workboard.goodair.ai/mcp",
              "--header", "Authorization: Bearer tpai_..."]}}}
   ```

claude.ai web/desktop custom connector (if your account shows **Request headers**):
Settings → Connectors → Add custom connector → URL `https://ai.workboard.goodair.ai/mcp`,
no sign-in, request header `x-api-key` = `tpai_...` (no "Bearer").

Every request also checks `GET /auth/account` on Node (cached 60 s), so a deactivated user's
tokens stop working and role changes apply. `read` tokens get the 5 read tools; `read_write` tokens also get the write tools, which run
after the client's own approval prompt.

## Agent (v6): project kickoff planner

Goal → gather → plan → check → approve → create. The model only reads and proposes;
plain code creates the tasks after the user approves.

1. `POST /api/v1/agent/runs` `{kind: "kickoff", team_id, project_id?, goal, end_date?, today}`
   streams SSE events: `run {id}`, `step {kind, text}`…, `plan {plan}`, `done {status}`
   (or `error {detail}` then `done`).
   - **Gather**: the model uses the 5 read tools only (as the user), max 12 rounds / 20 calls.
   - **Plan**: structured output (`KickoffPlan`) from the gathered notes + team facts.
   - **Check** (plain code, `services/kickoff.py`): assignee in the team, members assign only
     themselves, valid task type, due between today and the end date, no duplicate of an
     open task, max 4 new tasks per person per week. Problems → one fix pass; whatever is
     still wrong is dropped or cleared and listed in `plan.problems`.
   - Limits: $0.50 and 120 s per run, then the run fails with a clear error.
2. The user edits the plan, then `POST /agent/runs/{id}/approve` `{tasks: [...]}`. The tasks
   are checked again (ids, permissions) and created one by one in Node with the approving
   user's token. Per task result: `created` (task code), `failed` (Node's message) or
   `skipped`. Runs once (row lock + status), a second approve is 409.
3. `GET /agent/runs/{id}` (owner only), `POST /agent/runs/{id}/cancel` (while gathering or
   awaiting approval).

Runs are saved in `agent_runs` (steps, plan, results, tokens, cost).

## Rebalance agent (6d)

A team lead asks the AI to even out the team's open work. Same loop as kickoff
(gather → plan → check → one fix pass → approve), reassignments only, no deadline changes.

1. `POST /api/v1/agent/runs` `{kind: "rebalance", team_id, goal?, today}`; `goal` is an
   optional note, e.g. "Nomita is on leave next week". Same SSE events as kickoff.
   - **Leads only** (team lead, or portal admin): others get 403 before the model runs.
   - **Gather**: `get_workspace`, `get_workload`, `list_tasks`, `get_task`; same limits.
   - **Plan** (`RebalancePlan`): a summary and up to 15 moves
     `{task_id, task_code, title, from_user_id, to_user_id, reason}`.
   - **Check** (plain code, `services/rebalance.py`, on fresh data from Node): the task is
     open in the team and assigned to `from_user_id`, `to_user_id` is another active member,
     no task moves twice, and nobody ends up with more open tasks than the busiest member
     has now (at least 5). One fix pass; moves still wrong are removed and listed in
     `plan.problems`. Code and title come from Node, not the model.
2. `POST /agent/runs/{id}/approve` `{moves: [{task_id, from_user_id, to_user_id}]}`. Each
   move is checked again; one whose task was reassigned (or closed) since planning is
   `skipped` with the reason. The rest are reassigned in Node as the approving lead:
   `moved` or `failed`. Same row lock, 409 on a second approve, cancel as kickoff. The load
   limit is advisory on approve (the lead may knowingly keep it).

## Project assistant (Batch 2.2)

The Assistant tab of a project workspace chats about that project.

- Docs are indexed like tasks: Node queues `POST /index/doc/{id}` when a doc is saved or
  deleted, and the nightly `/index/all` also covers docs (table `doc_chunks`).
- `POST /chat/stream` with `project_id` starts a project chat (the portal must let the user
  see the project). The prompt carries the project; `search_docs` is forced to that project.
  Continuing a conversation keeps its project. `GET /conversations?project_id=N` lists a
  project's chats; without it you get the general assistant's chats only.
- New read tools (chat, agents and MCP): `search_docs` (by meaning, user's teams only) and
  `get_doc` (full text as the user, capped at 20,000 characters).
- Migration `a1d0c5e7b2f3` adds `doc_chunks` and `conversations.project_id`. After deploying,
  run `POST /index/all` once to index the existing docs.

## Deploy (next to Bobby on the Lightsail server)

Runs as one container, `ai-api`, on Bobby's Docker network. It uses Bobby's Postgres
(its own database and user) and Bobby's Caddy for HTTPS at `ai.workboard.goodair.ai`.

**One-time setup** (on the server):

```bash
# 1. Own database + user in Bobby's Postgres (run in Bobby's folder)
cd ~/ai-assistant-server
docker compose -f compose.prod.yaml exec db psql -U postgres \
  -c "CREATE USER task_portal_ai WITH PASSWORD '<password>';" \
  -c "CREATE DATABASE task_portal_ai OWNER task_portal_ai;"
# pgvector needs a superuser, so create it here once
docker compose -f compose.prod.yaml exec db psql -U postgres -d task_portal_ai \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 2. HTTPS: add to Bobby's Caddyfile, then reload Caddy
#    ai.workboard.goodair.ai {
#        reverse_proxy ai-api:8000
#    }
docker compose -f compose.prod.yaml exec caddy caddy reload --config /etc/caddy/Caddyfile

# 3. Code + config
cd ~ && git clone https://github.com/ansen01-svg/task-portal-ai.git
cd ~/task-portal-ai && cp .env.prod.example .env.prod   # fill it in
docker network ls                                      # put Bobby's network in BOBBY_NETWORK
```

**Deploy / update:**

```bash
cd ~/task-portal-ai && git pull
docker compose --env-file .env.prod -f compose.prod.yaml up -d --build   # runs migrations
docker compose -f compose.prod.yaml logs -f ai-api
```

**First index** (once, after Node has `AI_SERVICE_URL` + `INTERNAL_API_KEY`):

```bash
curl -X POST https://ai.workboard.goodair.ai/api/v1/index/all -H "X-Internal-Key: <key>"
```
