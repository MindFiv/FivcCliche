__all__ = [
    "IGMGenerateReqSchema",
    "IGMGenerateRespSchema",
    "IGMGeneratedImage",
    "UserASRCreateSchema",
    "UserASRProbeRequest",
    "UserASRSchema",
    "UserAgentSchema",
    "UserContextSchema",
    "UserEmbeddingCreateSchema",
    "UserEmbeddingSchema",
    "UserIGMCreateSchema",
    "UserIGMSchema",
    "UserLLMCreateSchema",
    "UserLLMSchema",
    "UserQuestionSchema",
    "UserSkillSchema",
    "UserTTSCreateSchema",
    "UserTTSSchema",
    "UserToolSchema",
    "UserToolTransport",
]

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from fivcplayground.embeddings.types import EmbeddingConfig
from fivcplayground.models.types import ModelConfig
from fivcplayground.tools.types import (
    ToolConfig,
    ToolConfigTransport as UserToolTransport,
)
from fivcplayground.agents.types import AgentConfig
from fivcplayground.skills.types import SkillConfig

# Column limits of the agent_configs tables (models.py). Declaring them on the
# request schemas turns oversized values into 422 instead of a database error.
ID_MAX_LENGTH = 36
DESCRIPTION_MAX_LENGTH = 1024
STRING_MAX_LENGTH = 255

# ============================================================================
# Read/Response Schemas (with uuid field)
# ============================================================================


class UserEmbeddingSchema(EmbeddingConfig):
    """Schema for reading embedding config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="Embedding config ID")
    description: str | None = Field(default=None, max_length=DESCRIPTION_MAX_LENGTH)
    provider: str = Field(..., max_length=STRING_MAX_LENGTH, description="Embedding provider")
    model: str = Field(..., max_length=STRING_MAX_LENGTH, description="Embedding model name")
    api_key: str | None = Field(default=None, max_length=STRING_MAX_LENGTH, exclude=True)
    base_url: str | None = Field(default=None, max_length=STRING_MAX_LENGTH)
    uuid: str | None = Field(default=None, description="Embedding config UUID (globally unique)")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserLLMSchema(ModelConfig):
    """Schema for reading LLM config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="LLM config ID")
    description: str | None = Field(default=None, max_length=DESCRIPTION_MAX_LENGTH)
    provider: str = Field(..., max_length=STRING_MAX_LENGTH, description="LLM provider")
    model: str = Field(..., max_length=STRING_MAX_LENGTH, description="LLM model name")
    api_key: str | None = Field(default=None, max_length=STRING_MAX_LENGTH, exclude=True)
    base_url: str | None = Field(default=None, max_length=STRING_MAX_LENGTH)
    uuid: str | None = Field(default=None, description="LLM config UUID (globally unique)")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserASRSchema(BaseModel):
    """Schema for reading ASR config data (response)."""

    id: str = Field(
        ...,
        max_length=ID_MAX_LENGTH,
        description="ASR config ID (unique within user scope)",
    )
    description: str | None = Field(
        default=None, max_length=DESCRIPTION_MAX_LENGTH, description="ASR description"
    )
    model: str = Field(..., max_length=STRING_MAX_LENGTH, description="ASR model name")
    base_url: str | None = Field(
        default=None, max_length=STRING_MAX_LENGTH, description="ASR base URL"
    )
    api_key: str | None = Field(default=None, max_length=STRING_MAX_LENGTH, exclude=True)
    model_type: Literal["dashscope", "dashscope_realtime"] = Field(
        default="dashscope",
        description="ISpeechProvider name (dashscope or dashscope_realtime)",
    )
    uuid: str | None = Field(default=None, description="ASR config UUID (globally unique)")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserASRProbeRequest(BaseModel):
    """Request body for probing an ASR config with a clip."""

    data_b64: str = Field(..., description="Base64-encoded audio")
    format: str = Field(default="wav", description="Clip format, such as wav or mp3")
    language: str | None = Field(default=None, description="Optional language hint")
    hotwords: list[str] | None = Field(default=None, description="Optional hotwords")
    context: str | None = Field(default=None, description="Optional recognition context")


class UserTTSSchema(BaseModel):
    """Schema for reading TTS config data (response)."""

    id: str = Field(
        ...,
        max_length=ID_MAX_LENGTH,
        description="TTS config ID (unique within user scope)",
    )
    description: str | None = Field(
        default=None, max_length=DESCRIPTION_MAX_LENGTH, description="TTS description"
    )
    model: str = Field(..., max_length=STRING_MAX_LENGTH, description="TTS model name")
    base_url: str | None = Field(
        default=None, max_length=STRING_MAX_LENGTH, description="TTS base URL"
    )
    api_key: str | None = Field(default=None, max_length=STRING_MAX_LENGTH, exclude=True)
    model_type: Literal["dashscope", "dashscope_realtime"] = Field(
        default="dashscope",
        description="ISpeechProvider name (dashscope or dashscope_realtime)",
    )
    uuid: str | None = Field(default=None, description="TTS config UUID (globally unique)")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserTTSProbeRequest(BaseModel):
    """Request body for synthesizing a short probe with a TTS config."""

    text: str = Field(..., min_length=1, description="Text to synthesize")
    voice: str = Field(default="", description="Vendor voice name; empty selects a model default")
    format: str = Field(default="pcm", description="Audio encoding, such as pcm, wav, or mp3")
    sample_rate: int = Field(default=24000, ge=8000, le=48000, description="Audio sample rate")
    volume: int = Field(default=50, ge=0, le=100, description="Volume")
    speech_rate: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech rate")
    pitch_rate: float = Field(default=1.0, ge=0.5, le=2.0, description="Pitch rate")


class UserToolSchema(ToolConfig):
    """Schema for reading tool config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="Tool config ID")
    uuid: str | None = Field(default=None, description="Tool config UUID (globally unique)")
    description: str | None = Field(default=None, description="Tool description")
    is_active: bool = Field(default=True, description="Whether the tool is active")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserToolProbeSchema(BaseModel):
    """Schema for reading tool config data (response)."""

    tool_names: list[str] | None = Field(default=None, description="Tool names")


class UserSkillSchema(SkillConfig):
    """Schema for reading skill config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="Skill config ID")
    uuid: str | None = Field(default=None, description="Skill config UUID (globally unique)")
    is_active: bool = Field(default=True, description="Whether the skill is active")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserAgentSchema(AgentConfig):
    """Schema for reading agent config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="Agent config ID")
    uuid: str | None = Field(default=None, description="Agent config UUID (globally unique)")
    is_frozen: bool = Field(
        default=False, description="Whether the agent config is frozen (cannot be edited)"
    )
    context_ids: list[str] | None = Field(
        default=None, description="List of user context config IDs."
    )
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserContextSchema(BaseModel):
    """Schema for reading user context config data (response)."""

    id: str = Field(..., max_length=ID_MAX_LENGTH, description="Context config ID")
    uuid: str | None = Field(default=None, description="Context config UUID (globally unique)")
    description: str | None = Field(
        default=None, max_length=DESCRIPTION_MAX_LENGTH, description="Context description"
    )
    functions: list[str] | None = Field(
        default=None, description="Import paths for context callables (global configs only)"
    )
    text: str | None = Field(default=None, description="Static context text")
    is_active: bool = Field(default=True, description="Whether the context is active")
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


class UserQuestionSchema(BaseModel):
    """Schema for reading user question data (response)."""

    uuid: str | None = Field(default=None, description="Question UUID (globally unique)")
    id: str = Field(..., description="Question ID (unique within user scope)")
    question: str = Field(..., description="Question text")
    answer: str | None = Field(default=None, description="Reply from the other party")
    is_active: bool = Field(default=False, description="Whether the question is active")
    is_to_user: bool = Field(
        default=False,
        description="Whether the question is asked to the user. False means the user asks the agent.",
    )
    user_uuid: str | None = Field(default=None, description="User UUID (read-only)")
    updated_at: datetime | None = Field(default=None, description="Last update time (read-only)")
    updated_user_uuid: str | None = Field(
        default=None, description="UUID of user who last updated (read-only)"
    )

    model_config = ConfigDict(from_attributes=True)


# ============================================================================
# Create Schemas (POST bodies)
# ============================================================================
# user_*.api_key is NOT NULL, so creating a config without one must be a 422,
# not a database error. Updates keep api_key optional: omitted means "keep".
# An empty string stays allowed for providers that need no key.


class UserEmbeddingCreateSchema(UserEmbeddingSchema):
    """Request body for creating an embedding config."""

    api_key: str = Field(..., max_length=STRING_MAX_LENGTH, exclude=True)


class UserLLMCreateSchema(UserLLMSchema):
    """Request body for creating an LLM config."""

    api_key: str = Field(..., max_length=STRING_MAX_LENGTH, exclude=True)


class UserASRCreateSchema(UserASRSchema):
    """Request body for creating an ASR config."""

    api_key: str = Field(..., max_length=STRING_MAX_LENGTH, exclude=True)


class UserTTSCreateSchema(UserTTSSchema):
    """Request body for creating a TTS config."""

    api_key: str = Field(..., max_length=STRING_MAX_LENGTH, exclude=True)


# Reserve space for /{file_uuid} in StorageFile.object_key (512 characters).
ImagePrefix = Annotated[
    str,
    Field(
        max_length=475, pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*(/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)*$"
    ),
]


class UserIGMSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str = Field(min_length=1, max_length=ID_MAX_LENGTH)
    description: str | None = Field(default=None, max_length=DESCRIPTION_MAX_LENGTH)
    model: str = Field(min_length=1, max_length=STRING_MAX_LENGTH)
    model_type: str = Field(default="openai", min_length=1, max_length=64)
    base_url: str | None = Field(default=None, max_length=STRING_MAX_LENGTH)
    api_key: str | None = Field(
        default=None, max_length=STRING_MAX_LENGTH, exclude=True, repr=False
    )
    key_prefix: ImagePrefix = "images"
    extra: dict[str, object] = Field(default={})
    uuid: str | None = None
    user_uuid: str | None = None
    updated_at: datetime | None = None
    updated_user_uuid: str | None = None


class UserIGMCreateSchema(UserIGMSchema):
    api_key: str = Field(max_length=STRING_MAX_LENGTH, exclude=True, repr=False)


class URLReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["url"]
    url: str = Field(min_length=1, max_length=8192, repr=False)


class Base64Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["base64"]
    media_type: Literal["image/png", "image/jpeg", "image/webp"]
    data: str = Field(min_length=1, max_length=4 * ((4 * 1024**2 + 2) // 3), repr=False)


ImageReference = Annotated[URLReference | Base64Reference, Field(discriminator="type")]


class IGMGenerateReqSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4096)
    images: list[ImageReference] = Field(default_factory=list, max_length=3, repr=False)
    aspect_ratio: str = Field(default="1:1", pattern=r"^[1-9][0-9]?:[1-9][0-9]?$")
    count: int = Field(default=1, ge=1, le=4)
    key_prefix: ImagePrefix | None = None


class IGMGeneratedImage(BaseModel):
    file_uuid: str
    content_type: str
    width: int
    height: int


class IGMGenerateRespSchema(BaseModel):
    type: Literal["image"] = "image"
    images: list[IGMGeneratedImage]
