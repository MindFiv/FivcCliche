from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import Column, DateTime, Index
from sqlalchemy.sql import func
from sqlmodel import SQLModel, Field, JSON

from . import schemas


class UserEmbedding(SQLModel, table=True):
    """Embedding configuration model."""

    __tablename__ = "user_embedding"
    __table_args__ = (Index("ix_user_embedding_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Embedding config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Embedding config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(
        default=None, max_length=1024, description="Embedding description."
    )
    provider: str = Field(
        default="openai",
        max_length=255,
        description="Embedding provider.",
    )
    model: str = Field(
        max_length=255,
        description="Embedding model name.",
    )
    api_key: str = Field(
        max_length=255,
        description="Embedding API key.",
    )
    base_url: str | None = Field(
        default=None,
        max_length=255,
        description="Embedding base URL.",
    )
    dimension: int = Field(
        default=1024,
        description="Embedding dimension.",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserEmbeddingSchema:
        return schemas.UserEmbeddingSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            provider=self.provider,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            dimension=self.dimension,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserLLM(SQLModel, table=True):
    """LLM configuration model."""

    __tablename__ = "user_llm"
    __table_args__ = (Index("ix_user_llm_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="LLM config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="LLM config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(default=None, max_length=1024, description="LLM description.")
    provider: str = Field(
        default="openai",
        max_length=255,
        description="LLM provider.",
    )
    model: str = Field(
        max_length=255,
        description="LLM model name.",
    )
    api_key: str = Field(
        max_length=255,
        description="LLM API key.",
    )
    base_url: str | None = Field(
        default=None,
        max_length=255,
        description="LLM base URL.",
    )
    temperature: float = Field(
        default=0.5,
        description="LLM temperature.",
    )
    max_tokens: int = Field(
        default=4096,
        description="LLM max tokens.",
    )
    enable_thinking: bool | None = Field(
        default=None,
        description="LLM enable thinking.",
    )
    extra: dict[str, Any] | None = Field(
        default=None,
        sa_type=JSON,
        description="Provider-specific extra options (e.g. supports_developer_role).",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserLLMSchema:
        return schemas.UserLLMSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            provider=self.provider,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            enable_thinking=self.enable_thinking,
            extra=self.extra,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserASR(SQLModel, table=True):
    """ASR model configuration."""

    __tablename__ = "user_asr"
    __table_args__ = (Index("ix_user_asr_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="ASR config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="ASR config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(default=None, max_length=1024, description="ASR description.")
    model: str = Field(
        max_length=255,
        description="ASR model name.",
    )
    api_key: str = Field(
        max_length=255,
        description="ASR API key.",
    )
    base_url: str | None = Field(
        default=None,
        max_length=255,
        description="ASR base URL.",
    )
    model_type: str = Field(
        default="dashscope",
        max_length=64,
        description="ISpeechProvider name (dashscope or dashscope_realtime).",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserASRSchema:
        return schemas.UserASRSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            model_type=self.model_type,  # type: ignore[arg-type]
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserTTS(SQLModel, table=True):
    """TTS model configuration."""

    __tablename__ = "user_tts"
    __table_args__ = (Index("ix_user_tts_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="TTS config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="TTS config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(default=None, max_length=1024, description="TTS description.")
    model: str = Field(
        max_length=255,
        description="TTS model name.",
    )
    api_key: str = Field(
        max_length=255,
        description="TTS API key.",
    )
    base_url: str | None = Field(
        default=None,
        max_length=255,
        description="TTS base URL.",
    )
    model_type: str = Field(
        default="dashscope",
        max_length=64,
        description="ISpeechProvider name (dashscope or dashscope_realtime).",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserTTSSchema:
        return schemas.UserTTSSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            model_type=self.model_type,  # type: ignore[arg-type]
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserTool(SQLModel, table=True):
    """Tool configuration model."""

    __tablename__ = "user_tool"
    __table_args__ = (Index("ix_user_tool_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Tool config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Tool config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(default=None, max_length=1024, description="Tool description.")
    transport: schemas.UserToolTransport = Field(
        default=schemas.UserToolTransport.STDIO,
        max_length=16,
        description="Transport protocol for the tool (function, stdio, sse, or streamable_http)",
    )
    command: str | None = Field(default=None, description="Command to run the tool")
    args: list | None = Field(
        sa_type=JSON,
        default=None,
        description="Arguments for the command",
    )
    env: dict | None = Field(
        sa_type=JSON,
        default=None,
        description="Environment variables",
    )
    url: str | None = Field(default=None, description="URL for the tool")
    functions: list | None = Field(
        sa_type=JSON,
        default=None,
        description="Tool functions for builtin tools, ignored following MCP settings if set",
    )
    is_active: bool = Field(default=True, description="Whether the tool is active")
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserToolSchema:
        # Resolve the original built-in identifiers in existing persisted configurations.
        renamed = {
            "fivccliche.modules.agent_chats.tools.ImageGenerate": "fivccliche.modules.agent_configs.tools.ImageGenerate",
            "fivccliche.modules.agent_chats.tools.SpeechTranscribe": "fivccliche.modules.agent_configs.tools.SpeechTranscribe",
        }
        return schemas.UserToolSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            transport=self.transport,
            command=self.command,
            args=self.args,
            env=self.env,
            url=self.url,
            functions=(
                [
                    renamed.get(path, path) if isinstance(path, str) else path
                    for path in self.functions
                ]
                if self.functions is not None
                else None
            ),
            is_active=self.is_active,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserSkill(SQLModel, table=True):
    """Skill configuration model."""

    __tablename__ = "user_skill"
    __table_args__ = (Index("ix_user_skill_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Skill config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Skill config ID (unique within user scope).",
        index=True,
    )
    description: str = Field(
        max_length=1024,
        description="Skill description.",
    )
    instructions: str | None = Field(
        default=None,
        description="Skill instructions/system context for agents.",
    )
    tool_ids: list[str] | None = Field(
        sa_type=JSON,
        default=None,
        description="List of tool config IDs to merge into agent.",
    )
    resources: dict | None = Field(
        sa_type=JSON,
        default=None,
        description="Reference materials (markdown) for the skill.",
    )
    is_active: bool = Field(default=True, description="Whether the skill is active")
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserSkillSchema:
        return schemas.UserSkillSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            instructions=self.instructions,
            tool_ids=self.tool_ids,
            resources=self.resources,
            is_active=self.is_active,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserAgent(SQLModel, table=True):
    """Agent configuration model."""

    __tablename__ = "user_agent"
    __table_args__ = (Index("ix_user_agent_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Agent config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Agent config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(default=None, max_length=1024, description="Agent description.")
    model_id: str = Field(
        # foreign_key="user_llm.id",  # no foreign key because of different user_uuid
        description="LLM config ID.",
    )
    tools_ids: list[str] | None = Field(
        sa_type=JSON,
        default=None,
        description="List of tool config IDs.",
    )
    skill_ids: list[str] | None = Field(
        sa_type=JSON,
        default=None,
        description="List of skill config IDs. Set to [] to enable all skills or None to disable.",
    )
    system_prompt: str | None = Field(
        default=None,
        # max_length=1024,  # no max length
        description="Agent system prompt.",
    )
    response_format: dict[str, Any] | None = Field(
        sa_type=JSON,
        default=None,
        description="Response format for the agent in JSON Schema format.",
    )
    extra: dict[str, Any] | None = Field(
        default=None,
        sa_type=JSON,
        description="Agent-specific extra options (e.g. pipeline_params).",
    )
    context_ids: list[str] | None = Field(
        sa_type=JSON,
        default=None,
        description="List of user context config IDs.",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    is_frozen: bool = Field(
        default=False,
        description="Whether the agent config is frozen (cannot be edited).",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserAgentSchema:
        return schemas.UserAgentSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            model_id=self.model_id,
            tool_ids=self.tools_ids,
            skill_ids=self.skill_ids,
            system_prompt=self.system_prompt,
            response_format=self.response_format,
            extra=self.extra,
            context_ids=self.context_ids,
            user_uuid=self.user_uuid,
            is_frozen=self.is_frozen,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserContext(SQLModel, table=True):
    """User context configuration model."""

    __tablename__ = "user_context"
    __table_args__ = (Index("ix_user_context_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Context config UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Context config ID (unique within user scope).",
        index=True,
    )
    description: str | None = Field(
        default=None, max_length=1024, description="Context description."
    )
    functions: list | None = Field(
        sa_type=JSON,
        default=None,
        description="Import paths for context callables.",
    )
    text: str | None = Field(default=None, description="Static context text.")
    is_active: bool = Field(default=True, description="Whether the context is active")
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserContextSchema:
        return schemas.UserContextSchema(
            uuid=self.uuid,
            id=self.id,
            description=self.description,
            functions=self.functions,
            text=self.text,
            is_active=self.is_active,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserQuestion(SQLModel, table=True):
    """User question model."""

    __tablename__ = "user_question"
    __table_args__ = (Index("ix_user_question_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(
        default_factory=lambda: str(uuid4()),
        primary_key=True,
        max_length=36,
        description="Question UUID.",
    )
    id: str = Field(
        max_length=36,
        description="Question ID (unique within user scope).",
        index=True,
    )
    question: str = Field(
        description="Question text.",
    )
    answer: str | None = Field(
        default=None,
        description="Reply from the other party.",
    )
    is_active: bool = Field(
        default=False,
        description="User question active or not.",
    )
    is_to_user: bool = Field(
        default=False,
        description="Whether the question is asked to the user.",
    )
    user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="User ID.",
    )
    updated_at: datetime = Field(
        sa_column=Column(
            DateTime(timezone=True),
            server_default=func.now(),
            default=lambda: datetime.now(timezone.utc),
            nullable=False,
        ),
        description="Last update time.",
    )
    updated_user_uuid: str | None = Field(
        default=None,
        foreign_key="user.uuid",
        description="UUID of user who last updated.",
    )

    def to_schema(self) -> schemas.UserQuestionSchema:
        return schemas.UserQuestionSchema(
            uuid=self.uuid,
            id=self.id,
            question=self.question,
            answer=self.answer,
            is_active=self.is_active,
            is_to_user=self.is_to_user,
            user_uuid=self.user_uuid,
            updated_at=self.updated_at,
            updated_user_uuid=self.updated_user_uuid,
        )


class UserIGM(SQLModel, table=True):
    """User or global image generation model (IGM) configuration."""

    __tablename__ = "user_igm"
    __table_args__ = (Index("ix_user_igm_id_user_uuid", "id", "user_uuid", unique=True),)

    uuid: str = Field(default_factory=lambda: str(uuid4()), primary_key=True, max_length=36)
    id: str = Field(max_length=36, index=True)
    description: str | None = Field(default=None, max_length=1024)
    model: str = Field(max_length=255)
    model_type: str = Field(default="openai", max_length=64)
    base_url: str | None = Field(default=None, max_length=255)
    api_key: str = Field(max_length=255, repr=False)
    key_prefix: str = Field(default="images", max_length=475)
    extra: dict[str, Any] = Field(default_factory=dict, sa_type=JSON)
    user_uuid: str | None = Field(default=None, foreign_key="user.uuid")
    updated_at: datetime = Field(
        sa_column=Column(DateTime(timezone=True), nullable=False),
        default_factory=lambda: datetime.now(timezone.utc),
    )
    updated_user_uuid: str | None = Field(default=None, foreign_key="user.uuid")

    def to_schema(self) -> schemas.UserIGMSchema:
        return schemas.UserIGMSchema.model_validate(self)
