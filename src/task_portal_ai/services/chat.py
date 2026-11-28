import logging
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.core.config import settings
from task_portal_ai.db.database import AsyncSessionLocal
from task_portal_ai.models import Conversation, Message
from task_portal_ai.schemas.conversation import ConversationTitle
from task_portal_ai.services import llm
from task_portal_ai.services.conversation import ConversationNotFoundError
from task_portal_ai.services.llm import ChatMessage, LLMResponse
from task_portal_ai.services.pricing import calculate_cost

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Workboard Assistant, the AI helper inside the team's task portal.
Be concise and practical. Use short paragraphs or bullet lists.

You can't see or change tasks yet. If the user asks about their tasks, projects or deadlines,
say that task access is coming soon, and help with what they tell you directly
(planning, writing task descriptions, breaking work into steps, drafting comments)."""

HISTORY_LIMIT = 50

TITLE_SYSTEM = (
    "You write short, specific titles for chat conversations, "
    "in the language of the user's message."
)


async def prepare_chat(
    db: AsyncSession, user_id: int, conversation_id: UUID | None, message: str
) -> tuple[Conversation, list[ChatMessage]]:
    """Get or create the conversation, save the user message, return the history."""
    if conversation_id is None:
        conversation = Conversation(user_id=user_id, title=message[:60])
        db.add(conversation)
        await db.flush()
    else:
        conversation = await db.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id, Conversation.user_id == user_id
            )
        )
        if conversation is None:
            raise ConversationNotFoundError

    db.add(Message(conversation_id=conversation.id, role="user", content=message))
    await db.commit()

    rows = await db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.desc())
        .limit(HISTORY_LIMIT)
    )
    messages = list(reversed(rows.all()))  # newest N, back in chronological order
    history: list[ChatMessage] = [{"role": m.role, "content": m.content} for m in messages]

    # The API requires the first message to be from the user
    while history and history[0]["role"] != "user":
        history.pop(0)
    return conversation, history


async def save_assistant_message(
    conversation_id: UUID, response: LLMResponse, title: str | None = None
) -> Message:
    # Own session: this runs inside the streaming response, after the request session is done
    async with AsyncSessionLocal() as db:
        message = Message(
            conversation_id=conversation_id,
            role="assistant",
            content=response.text,
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=calculate_cost(response.model, response.input_tokens, response.output_tokens),
        )
        db.add(message)

        values: dict = {"updated_at": func.now()}
        if title:
            values["title"] = title
        await db.execute(
            update(Conversation).where(Conversation.id == conversation_id).values(**values)
        )
        await db.commit()
        return message


async def generate_title(user_message: str) -> str | None:
    """AI title for a new conversation. Never raises: None keeps the default title."""
    try:
        result = await llm.generate_structured(
            [
                {
                    "role": "user",
                    "content": f"Write a title for a conversation that starts with:\n\n"
                    f"{user_message[:2000]}",
                }
            ],
            output_type=ConversationTitle,
            model=settings.title_model,
            system=TITLE_SYSTEM,
        )
    except Exception:
        logger.warning("Title generation failed", exc_info=True)
        return None
    return result.title.strip() or None
