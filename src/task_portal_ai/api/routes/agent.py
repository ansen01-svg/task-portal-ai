import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import StreamingResponse

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.api.routes.chat import sse
from task_portal_ai.models import AgentRun
from task_portal_ai.schemas.agent import AgentApproveRequest, AgentRunCreate, AgentRunResponse
from task_portal_ai.services import agent as agent_service
from task_portal_ai.services import kickoff, portal

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", tags=["agent"])


def _errors(exc: Exception) -> HTTPException:
    if isinstance(exc, agent_service.RunNotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, "Run not found")
    if isinstance(exc, kickoff.NotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, str(exc))
    if isinstance(exc, portal.PortalError):
        logger.warning("Agent: portal error %s %s", exc.status, exc.message)
        return HTTPException(status.HTTP_502_BAD_GATEWAY, "The portal is not reachable")
    return HTTPException(status.HTTP_409_CONFLICT, "This run can't do that any more")


HANDLED = (
    agent_service.RunNotFoundError,
    agent_service.RunStateError,
    kickoff.NotFoundError,
    portal.PortalError,
)


@router.post("/runs")
async def start_run(data: AgentRunCreate, user: CurrentUser, db: DbSession):
    """Starts a kickoff plan. Streams events: run, step…, plan, done (or error, done).
    Reads only; nothing is created until the plan is approved."""
    try:
        ctx = await kickoff.load_context(
            user, data.team_id, data.project_id, data.today, data.end_date
        )
    except HANDLED as exc:
        raise _errors(exc) from None

    run = AgentRun(
        user_id=user.id,
        team_id=data.team_id,
        project_id=data.project_id,
        kind=data.kind,
        goal=data.goal,
        end_date=data.end_date,
        status="gathering",
        steps=[],
    )
    db.add(run)
    await db.commit()
    run_id = run.id
    job = kickoff.build_job(ctx, user.token, data.goal)

    async def event_stream():
        yield sse("run", {"id": str(run_id)})
        async for event, payload in agent_service.run(run_id, job):
            yield sse(event, payload)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs/{run_id}", response_model=AgentRunResponse)
async def get_run(run_id: UUID, user: CurrentUser, db: DbSession):
    try:
        return await agent_service.get_run(db, user.id, run_id)
    except HANDLED as exc:
        raise _errors(exc) from None


@router.post("/runs/{run_id}/approve", response_model=AgentRunResponse)
async def approve_run(run_id: UUID, data: AgentApproveRequest, user: CurrentUser, db: DbSession):
    """Creates the tasks the user kept (checked again here), as the current user."""
    try:
        return await kickoff.approve(db, user, run_id, data.tasks)
    except HANDLED as exc:
        raise _errors(exc) from None


@router.post("/runs/{run_id}/cancel", response_model=AgentRunResponse)
async def cancel_run(run_id: UUID, user: CurrentUser, db: DbSession):
    try:
        return await agent_service.cancel(db, user.id, run_id)
    except HANDLED as exc:
        raise _errors(exc) from None
