from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import Column, DateTime, ForeignKey, Index, String
from sqlmodel import SQLModel, Field, JSON

from . import schemas


class UserChat(SQLModel, table=True):
    """User chat model."""

    __tablename__ = "chat"

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Chat UUID (globally unique).",
    )
    id: str = Field(
        default_factory=lambda: str(uuid4()),
        max_length=36,
        description="Chat ID (for schema compatibility).",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    agent_id: str = Field(
        max_length=255,
        description="Agent config ID.",
    )
    context: dict[str, Any] | None = Field(
        sa_type=JSON,
        default=None,
        description="Chat context.",
    )
    description: str | None = Field(
        default=None,
        max_length=1024,
        description="Chat description.",
    )
    created_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Chat creation time.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Chat last update time.",
    )
    is_memorable: bool = Field(
        default=False,
        description="Whether this chat is eligible for memory retention.",
    )

    def to_schema(self) -> schemas.UserChatSchema:
        """Convert UserChat to ChatSessionRead schema (AgentRunSession-based)."""
        return schemas.UserChatSchema(
            uuid=self.uuid,
            id=self.uuid,
            agent_id=self.agent_id,
            description=self.description,
            context=self.context,
            started_at=self.created_at,
            updated_at=self.updated_at,
            is_memorable=self.is_memorable,
        )


class UserChatMessage(SQLModel, table=True):
    """User chat message model."""

    __tablename__ = "chat_message"
    __table_args__ = (Index("ix_chat_message_memorize", "is_memorized", "status", "created_at"),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Chat message UUID (globally unique).",
    )
    chat_uuid: str = Field(
        sa_column=Column(String(36), ForeignKey("chat.uuid", ondelete="CASCADE")),
        description="Chat UUID.",
    )
    status: schemas.AgentRunStatus = Field(
        default=schemas.AgentRunStatus.PENDING,
        description="Message status.",
    )
    query: dict | None = Field(
        sa_type=JSON,
        default=None,
        max_length=1024,
        description="Query text (user message).",
    )
    reply: dict | None = Field(
        sa_type=JSON,
        default=None,
        max_length=1024,
        description="Reply text (agent response).",
    )
    tool_calls: dict | None = Field(
        sa_type=JSON,
        default=None,
        max_length=1024,
        description="Tool calls (agent response).",
    )
    mutters: list | None = Field(
        sa_type=JSON,
        default=None,
        description="Intermediate assistant texts and tool call ids before the last-round reply.",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(
            DateTime(timezone=True),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Message creation time.",
    )
    completed_at: datetime | None = Field(
        sa_column=Column(DateTime(timezone=True), nullable=True),
        default=None,
        description="Message completion time.",
    )
    is_memorized: bool = Field(
        default=False,
        description="Whether the message is in memory or not.",
    )

    def to_schema(self) -> schemas.UserChatMessageSchema:
        """Convert UserChatMessage to ChatMessageRead schema (AgentRun-based)."""
        return schemas.UserChatMessageSchema(
            uuid=self.uuid,
            chat_uuid=self.chat_uuid,
            id=self.uuid,  # Use message uuid as the run id
            agent_id="",  # Agent ID is not available on ChatMessage, will be set by caller if needed
            status=self.status or schemas.AgentRunStatus.PENDING,
            started_at=self.created_at,
            completed_at=self.completed_at,
            query=self.query,
            reply=self.reply,
            tool_calls=self.tool_calls or {},  # Default to empty dict if None
            mutters=self.mutters,
            is_memorized=self.is_memorized,
        )
