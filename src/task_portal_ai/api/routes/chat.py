import asyncio
import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from task_portal_ai.api.dependencies import CurrentUser, DbSession
from task_portal_ai.core.config import settings
from task_portal_ai.models import PendingAction
from task_portal_ai.schemas.action import PendingActionResponse
from task_portal_ai.schemas.chat import ChatRequest
from task_portal_ai.services import actions as action_service
from task_portal_ai.services import chat as chat_service
from task_portal_ai.services import portal, tools
from task_portal_ai.services.conversation import ConversationNotFoundError
from task_portal_ai.services.llm import LLMResponse, ToolCall, stream_chat
from task_portal_ai.services.spend import enforce_daily_limit

logger = logging.getLogger(__name__)

DailyLimit = Depends(enforce_daily_limit)
router = APIRouter(prefix="/chat", tags=["chat"])

# A project chat stays inside its project for these tools
PROJECT_SCOPED_TOOLS = {"search_docs", "search_files", "list_project_files", "read_project_file"}

WAITING_FOR_USER = (
    "Not done yet: the user now sees this change with a Confirm button. "
    "Do not call the tool again for this change. Tell the user in one line what will "
    "happen and ask them to click Confirm."
)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/stream", dependencies=[DailyLimit])
async def chat_stream(data: ChatRequest, user: CurrentUser, db: DbSession):
    try:
        conversation, history = await chat_service.prepare_chat(
            db, user.id, data.conversation_id, data.message, data.project_id
        )
    except ConversationNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found") from None

    conversation_id = conversation.id
    project_id = conversation.project_id
    project_part = ""
    if project_id is not None:
        try:
            project_part = await chat_service.project_prompt(user.token, project_id)
        except portal.PortalError as exc:
            if exc.status in (403, 404):
                raise HTTPException(exc.status, "Project not found") from None
            logger.warning("Project chat: portal error %s %s", exc.status, exc.message)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "The portal is not reachable"
            ) from None
    is_new = data.conversation_id is None
    now = datetime.now(ZoneInfo(data.timezone))
    system = (
        f"{chat_service.SYSTEM_PROMPT}{project_part}\n\n"
        f"Now: {now:%A, %Y-%m-%d %H:%M} ({data.timezone}, UTC{now:%z}). "
        f"The user's portal user_id is {user.id}."
    )
    proposed: list[PendingAction] = []  # filled by run_tool, sent as "confirm" events

    async def run_tool(call: ToolCall) -> tuple[str, bool]:
        # Bound to this user: every portal call uses their own token and permissions
        if call.name in tools.READ_TOOLS:
            data = call.input
            if project_id is not None and call.name in PROJECT_SCOPED_TOOLS:
                data = {**data, "project_id": project_id}  # a project chat stays in its project
            return await tools.run_read_tool(user.token, call.name, data)
        if call.name in tools.WRITE_TOOLS:
            action = await action_service.propose(user.id, conversation_id, call.name, call.input)
            proposed.append(action)
            return WAITING_FOR_USER, False
        return f"Unknown tool {call.name}", True

    def confirm_events():
        while proposed:
            action = proposed.pop(0)
            yield sse("confirm", PendingActionResponse.model_validate(action).model_dump())

    async def event_stream():
        # Generate the title in parallel with the reply
        title_task = (
            asyncio.create_task(chat_service.generate_title(data.message)) if is_new else None
        )
        yield sse("start", {"conversation_id": str(conversation_id)})
        try:
            async for chunk in stream_chat(
                history,
                model=settings.chat_model,
                system=system,
                tools=tools.TOOLS,
                run_tool=run_tool,
            ):
                for event in confirm_events():
                    yield event
                if isinstance(chunk, LLMResponse):
                    title = await title_task if title_task else None
                    message = await chat_service.save_assistant_message(
                        conversation_id, chunk, title=title
                    )
                    if title:
                        yield sse("title", {"title": title})
                    yield sse(
                        "done",
                        {
                            "message_id": str(message.id),
                            "input_tokens": chunk.input_tokens,
                            "output_tokens": chunk.output_tokens,
                            "stop_reason": chunk.stop_reason,
                        },
                    )
                elif isinstance(chunk, ToolCall):
                    yield sse("tool", {"name": chunk.name})
                else:
                    yield sse("delta", {"text": chunk})
        except Exception:
            # Headers are already sent, so report the error in the stream
            logger.exception("Chat stream failed (conversation=%s)", conversation_id)
            for event in confirm_events():
                yield event
            yield sse("error", {"detail": "Something went wrong. Please try again."})
        finally:
            if title_task:
                title_task.cancel()  # client disconnected or error: don't leave it running

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
