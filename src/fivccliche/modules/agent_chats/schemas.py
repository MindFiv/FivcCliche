__all__ = [
    "AgentRunContent",
    "AgentRunMutter",
    "AgentRunStatus",
    "AgentRunToolCall",
    "ChatOrderBy",
    "ChatOrderDir",
    "ChatStats",
    "ChatStatsMessages",
    "ChatStatsSchema",
    "ChatStatsUnmemorizedMessageSchema",
    "UserChatCreateSchema",
    "UserChatMessageCreateSchema",
    "UserChatMessageSchema",
    "UserChatSchema",
    "UserChatUpdateSchema",
]

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from fivcplayground.agents.types import (
    AgentRunSession,
    AgentRun,
    AgentRunStatus,
    AgentRunToolCall,
    AgentRunMutter,
    AgentRunContent,
)


class ChatOrderBy(StrEnum):
    updated_at = "updated_at"
    created_at = "created_at"
    agent_id = "agent_id"


class ChatOrderDir(StrEnum):
    asc = "asc"
    desc = "desc"


class UserChatSchema(AgentRunSession):
    """Schema for reading user chat session data (response).

    Extends AgentRunSession from fivcplayground with additional fields for
    database persistence.
    """

    uuid: str | None = Field(default=None, description="Chat UUID (globally unique)")
    context: dict[str, Any] | None = Field(default=None, description="Chat context")
    updated_at: datetime | None = Field(default=None, description="Last update time")
    is_memorable: bool = Field(
        default=False, description="Whether this chat is eligible for memory retention"
    )

    model_config = ConfigDict(from_attributes=True)


class UserChatMessageSchema(AgentRun):
    """Schema for reading user chat message data (response).

    Extends AgentRun from fivcplayground with additional fields for
    message-specific data and database persistence.
    """

    uuid: str | None = Field(default=None, description="Chat message UUID (globally unique)")
    chat_uuid: str | None = Field(default=None, description="Chat UUID")
    is_memorized: bool = Field(
        default=False, description="Whether the message has been retained to memory"
    )

    model_config = ConfigDict(from_attributes=True)


class ChatStatsMessages(BaseModel):
    """Chat message aggregate statistics."""

    total: int = Field(..., ge=0, description="Total chat messages")
    completed: int = Field(..., ge=0, description="Completed chat messages")
    memorized: int = Field(..., ge=0, description="Memorized chat messages")
    unmemorized: int = Field(
        ...,
        ge=0,
        description="Unmemorized messages in memorable chats",
    )


class ChatStats(BaseModel):
    """Chat aggregate statistics."""

    total: int = Field(..., ge=0, description="Total chats")
    memorable: int = Field(..., ge=0, description="Memorable chats")
    messages: ChatStatsMessages


class ChatStatsSchema(BaseModel):
    """Response schema for administrator chat statistics."""

    generated_at: datetime = Field(..., description="Statistics generation time")
    chats: ChatStats


class ChatStatsUnmemorizedMessageSchema(BaseModel):
    """One aged, unmemorized chat message for administrators.

    ``status`` matches the ``status`` query filter. Omitting the filter includes
    every status.
    """

    model_config = ConfigDict(from_attributes=True)

    uuid: str = Field(..., description="Chat message UUID")
    chat_uuid: str = Field(..., description="Linked chat UUID")
    status: AgentRunStatus = Field(..., description="Message status")
    query: dict[str, Any] | None = Field(default=None, description="User message payload")
    reply: dict[str, Any] | None = Field(default=None, description="Agent reply payload")
    created_at: datetime = Field(..., description="Message creation time")


class UserChatCreateSchema(BaseModel):
    """Schema for creating a new chat session.

    Only requires agent_id; chat_uuid is generated server-side.
    """

    agent_id: str = Field(default="default", description="Agent ID for the chat")
    context: dict[str, Any] | None = Field(default=None, description="Initial chat context")
    is_memorable: bool = Field(
        default=True,
        description="Whether this chat is eligible for memory retention",
    )


class UserChatUpdateSchema(BaseModel):
    """Schema for updating a chat session description."""

    description: str = Field(..., min_length=1, max_length=1024, description="Chat description")

    @field_validator("description")
    @classmethod
    def description_not_blank(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("description must not be empty")
        return text


class UserChatMessageCreateSchema(BaseModel):
    """Schema for sending a message to an existing chat.

    Simplified schema for messaging; agent_id is determined from the chat.
    """

    query: str = Field(..., description="Message query/content")
