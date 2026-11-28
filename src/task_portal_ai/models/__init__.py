"""Import every model here so its table is registered on Base.metadata (Alembic + tests)."""

from .conversation import Conversation
from .message import Message

__all__ = ["Conversation", "Message"]
