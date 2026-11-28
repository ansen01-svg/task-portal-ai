"""The only module that talks to the LLM provider.

Everything else uses the types defined here (ChatMessage, LLMResponse), so swapping
Anthropic for another provider (e.g. a local model behind an OpenAI-compatible API)
means rewriting this file only.
"""

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, TypedDict

import anthropic
from anthropic.types import MessageParam
from pydantic import BaseModel, ValidationError

from task_portal_ai.core.config import settings

logger = logging.getLogger(__name__)

client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key.get_secret_value())


class LLMError(Exception):
    pass


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None


def _to_provider(messages: list[ChatMessage]) -> list[MessageParam]:
    out: list[MessageParam] = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        else:
            out.append({"role": "assistant", "content": m["content"]})
    return out


async def stream_chat(
    messages: list[ChatMessage], *, model: str, system: str
) -> AsyncIterator[str | LLMResponse]:
    """Yields text chunks, then one final LLMResponse."""
    try:
        async with client.messages.stream(
            model=model,
            max_tokens=settings.max_output_tokens,
            system=system,
            messages=_to_provider(messages),
        ) as stream:
            async for text in stream.text_stream:
                yield text
            final = await stream.get_final_message()
    except anthropic.APIError as exc:
        raise LLMError(exc.message) from exc

    yield LLMResponse(
        text="".join(b.text for b in final.content if b.type == "text"),
        model=final.model,
        input_tokens=final.usage.input_tokens,
        output_tokens=final.usage.output_tokens,
        stop_reason=final.stop_reason,
    )


async def generate_structured[T: BaseModel](
    messages: list[ChatMessage],
    *,
    output_type: type[T],
    model: str,
    system: str,
    max_tokens: int = 1024,
) -> T:
    """Returns the model's reply parsed and validated as `output_type`."""
    try:
        response = await client.messages.parse(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=_to_provider(messages),
            output_format=output_type,
        )
    except anthropic.APIError as exc:
        raise LLMError(f"Structured output failed: {exc.message}") from exc
    except ValidationError as exc:
        raise LLMError(f"Invalid structured output: {exc}") from exc

    if response.parsed_output is None:
        raise LLMError(f"No structured output (stop_reason={response.stop_reason})")
    return response.parsed_output
