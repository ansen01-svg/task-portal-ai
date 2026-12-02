"""The only module that talks to the LLM provider.

Everything else uses the types defined here (ChatMessage, ToolSpec, ToolCall, LLMResponse),
so swapping Anthropic for another provider (e.g. a local model behind an OpenAI-compatible
API) means rewriting this file only.

History format (plain dicts, stored as JSON in Message.tool_messages):
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [{"id", "name", "input"}]}
    {"role": "tool", "results": [{"tool_call_id", "content", "is_error"}]}
"""

import base64
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict, cast

import anthropic
from anthropic.types import MessageParam, ToolParam
from pydantic import BaseModel, ValidationError

from task_portal_ai.core.config import settings

logger = logging.getLogger(__name__)

client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())

MAX_TOOL_ROUNDS = 8


class LLMError(Exception):
    pass


class ToolCallDict(TypedDict):
    id: str
    name: str
    input: dict[str, Any]


class ToolResultDict(TypedDict):
    tool_call_id: str
    content: str
    is_error: bool


class ChatMessage(TypedDict):
    role: Literal["user", "assistant", "tool"]
    content: NotRequired[str]
    tool_calls: NotRequired[list[ToolCallDict]]
    results: NotRequired[list[ToolResultDict]]


class ToolSpec(TypedDict):
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    # The full exchange for a turn that used tools (our format); None for plain replies
    tool_messages: list[ChatMessage] | None = None


@dataclass
class Usage:
    """Token counter that callers pass in to add up several calls (e.g. one agent run)."""

    input_tokens: int = 0
    output_tokens: int = 0


# (tool_call) -> (output text, is_error)
type ToolRunner = Callable[[ToolCall], Awaitable[tuple[str, bool]]]


def to_provider(messages: list[ChatMessage]) -> list[MessageParam]:
    """Our history format → Anthropic messages."""
    out: list[MessageParam] = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m.get("content", "")})
        elif m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            if not calls:
                out.append({"role": "assistant", "content": m.get("content", "")})
                continue
            blocks: list[Any] = []
            if text := m.get("content"):
                blocks.append({"type": "text", "text": text})
            blocks += [
                {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"]}
                for c in calls
            ]
            out.append({"role": "assistant", "content": blocks})
        else:  # tool results go back as a user turn
            results: list[Any] = [
                {
                    "type": "tool_result",
                    "tool_use_id": r["tool_call_id"],
                    "content": r["content"],
                    "is_error": r["is_error"],
                }
                for r in m.get("results", [])
            ]
            out.append({"role": "user", "content": results})
    return out


async def stream_chat(
    messages: list[ChatMessage],
    *,
    model: str,
    system: str,
    tools: list[ToolSpec] | None = None,
    run_tool: ToolRunner | None = None,
    max_rounds: int = MAX_TOOL_ROUNDS,
) -> AsyncGenerator[str | ToolCall | LLMResponse]:
    """Yields text chunks and ToolCalls (before each tool runs), then one final LLMResponse."""
    new_messages: list[ChatMessage] = []
    texts: list[str] = []
    input_tokens = output_tokens = 0

    for round_ in range(max_rounds):
        last_round = round_ == max_rounds - 1
        separator = "\n\n" if any(texts) else ""
        extra: dict[str, Any] = {}
        if tools:
            extra["tools"] = cast(list[ToolParam], tools)
            # Last round: force a text answer so the loop always ends
            extra["tool_choice"] = {"type": "none"} if last_round else {"type": "auto"}
        try:
            async with client.messages.stream(
                model=model,
                max_tokens=settings.max_output_tokens,
                system=system,
                messages=to_provider([*messages, *new_messages]),
                **extra,
            ) as stream:
                async for text in stream.text_stream:
                    yield separator + text
                    separator = ""
                final = await stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(exc.message) from exc

        input_tokens += final.usage.input_tokens
        output_tokens += final.usage.output_tokens
        text = "".join(b.text for b in final.content if b.type == "text")
        texts.append(text)
        calls = [
            ToolCall(id=b.id, name=b.name, input=cast(dict[str, Any], b.input))
            for b in final.content
            if b.type == "tool_use"
        ]

        if final.stop_reason != "tool_use" or not calls or run_tool is None:
            new_messages.append({"role": "assistant", "content": text})
            yield LLMResponse(
                text="\n\n".join(t for t in texts if t),
                model=final.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                stop_reason=final.stop_reason,
                tool_messages=new_messages if len(new_messages) > 1 else None,
            )
            return

        new_messages.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [{"id": c.id, "name": c.name, "input": c.input} for c in calls],
            }
        )
        results: list[ToolResultDict] = []
        for call in calls:
            yield call
            output, is_error = await run_tool(call)
            results.append({"tool_call_id": call.id, "content": output, "is_error": is_error})
        new_messages.append({"role": "tool", "results": results})

    raise LLMError("Tool loop did not finish")


@dataclass
class Attachment:
    """A file the model reads directly: a PDF or an image."""

    media_type: str  # application/pdf, image/png, image/jpeg, image/webp, image/gif
    data: bytes


def _attachment_block(attachment: Attachment) -> dict[str, Any]:
    kind = "document" if attachment.media_type == "application/pdf" else "image"
    return {
        "type": kind,
        "source": {
            "type": "base64",
            "media_type": attachment.media_type,
            "data": base64.b64encode(attachment.data).decode(),
        },
    }


async def generate_structured[T: BaseModel](
    messages: list[ChatMessage],
    *,
    output_type: type[T],
    model: str,
    system: str,
    max_tokens: int = 1024,
    attachments: list[Attachment] | None = None,
    usage: Usage | None = None,
) -> T:
    """Returns the model's reply parsed and validated as `output_type`.

    Attachments go into the last (user) message, before its text.
    Pass `usage` to add this call's tokens to it."""
    provider_messages = to_provider(messages)
    if attachments:
        last = provider_messages[-1]
        blocks: list[Any] = [_attachment_block(a) for a in attachments]
        blocks.append({"type": "text", "text": last["content"]})
        provider_messages[-1] = {"role": "user", "content": blocks}
    try:
        response = await client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=provider_messages,
            output_format=output_type,
        )
    except anthropic.APIError as exc:
        raise LLMError(f"Structured output failed: {exc.message}") from exc
    except ValidationError as exc:
        raise LLMError(f"Invalid structured output: {exc}") from exc

    if usage is not None:
        usage.input_tokens += response.usage.input_tokens
        usage.output_tokens += response.usage.output_tokens
    if response.parsed_output is None:
        raise LLMError(f"No structured output (stop_reason={response.stop_reason})")
    return response.parsed_output


async def read_attachments(
    attachments: list[Attachment],
    instruction: str,
    *,
    model: str,
    system: str,
    max_tokens: int = 4096,
) -> str:
    """Asks the model about PDFs / images and returns its text answer (no tools)."""
    blocks: list[Any] = [_attachment_block(a) for a in attachments]
    blocks.append({"type": "text", "text": instruction})
    try:
        response = await client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": blocks}],
        )
    except anthropic.APIError as exc:
        raise LLMError(f"Could not read the file: {exc.message}") from exc
    return "".join(b.text for b in response.content if b.type == "text")
