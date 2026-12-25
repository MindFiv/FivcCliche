"""Unit tests for config service layer."""

from datetime import datetime, timezone

import pytest
from pydantic_strict_partial import create_partial_model
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from fivcplayground.embeddings.types import EmbeddingConfig
from fivcplayground.models.types import ModelConfig
from fivcplayground.agents.types import AgentConfig
from fivcplayground.skills.types import SkillConfig
from fivcplayground.tools.types import ToolConfig

from fivccliche.modules.agent_configs import models, utils as methods
from fivccliche.modules.agent_configs.filters import QuestionFilterSet, UserScopedReadableFilterSet
from fivccliche.modules.agent_configs.services import (
    UserEmbeddingRepositoryImpl,
    UserLLMRepositoryImpl,
    UserAgentRepositoryImpl,
    UserSkillRepositoryImpl,
    UserToolRepositoryImpl,
)

# Import models to ensure they're registered with SQLModel
from fivccliche.modules.users.models import User
from fivccliche.modules.agent_configs.models import (
    UserASR,
    UserEmbedding,
    UserLLM,
    UserAgent,
    UserTool,
    UserQuestion,
)
from fivccliche.modules.agent_configs import schemas

PartialUserEmbeddingSchema = create_partial_model(schemas.UserEmbeddingSchema)
PartialUserAgentSchema = create_partial_model(schemas.UserAgentSchema)
PartialUserToolSchema = create_partial_model(schemas.UserToolSchema)
PartialUserSkillSchema = create_partial_model(schemas.UserSkillSchema)
PartialUserQuestionSchema = create_partial_model(schemas.UserQuestionSchema)

_UNIQUE_VIOLATION = r"(?i)unique|duplicate"


@pytest.fixture
async def ensure_users(session: AsyncSession):
    """Create common user rows referenced by config FK tests."""
    for uuid, username, email in (
        ("user123", "user123", "user123@example.com"),
        ("user456", "user456", "user456@example.com"),
        ("user1", "user1", "user1@example.com"),
        ("user2", "user2", "user2@example.com"),
    ):
        session.add(User(uuid=uuid, username=username, email=email, hashed_password="x"))
    await session.commit()


@pytest.fixture(autouse=True)
async def _seed_users(ensure_users):
    return


async def _create_question_async(
    session: AsyncSession,
    user_uuid: str | None,
    config_create: schemas.UserQuestionSchema,
    updated_user_uuid: str | None = None,
) -> UserQuestion:
    config = UserQuestion(
        id=config_create.id,
        user_uuid=user_uuid,
        question=config_create.question,
        answer=config_create.answer,
        is_active=config_create.is_active if hasattr(config_create, "is_active") else False,
        is_to_user=config_create.is_to_user,
        updated_at=datetime.now(timezone.utc),
        updated_user_uuid=updated_user_uuid,
    )
    session.add(config)
    await session.commit()
    await session.refresh(config)
    return config


async def _update_question_async(
    session: AsyncSession,
    config: UserQuestion,
    config_update: schemas.UserQuestionSchema,
    updated_user_uuid: str | None = None,
) -> UserQuestion:
    fields_set: set[str] = getattr(config_update, "model_fields_set", set())
    if "question" in fields_set and config_update.question is not None:
        config.question = config_update.question
    if "answer" in fields_set:
        config.answer = config_update.answer
    if "is_active" in fields_set and config_update.is_active is not None:
        config.is_active = config_update.is_active
    if "is_to_user" in fields_set and config_update.is_to_user is not None:
        config.is_to_user = config_update.is_to_user
    config.updated_at = datetime.now(timezone.utc)
    config.updated_user_uuid = updated_user_uuid
    session.add(config)
    await session.commit()
    await session.refresh(config)
    return config


@pytest.fixture(autouse=True)
async def patch_db_session_context(session: AsyncSession):
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    @asynccontextmanager
    async def override_ctx(*_args, **_kwargs):
        yield session

    with patch(
        "fivccliche.modules.agent_configs.services.get_db_session_context_async",
        override_ctx,
    ):
        yield


class TestEmbeddingConfigService:
    """Test cases for embedding config service functions."""

    async def test_create_embedding_config(self, session: AsyncSession):
        """Test creating a new embedding config."""
        config_create = EmbeddingConfig(
            id="embedding-1",
            description="Test embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url="https://api.openai.com",
            dimension=1536,
        )
        config = await methods.create_embedding_config_async(session, "user123", config_create)

        assert config.id is not None
        assert config.user_uuid == "user123"
        assert config.model == "text-embedding-3-small"
        assert config.dimension == 1536

    async def test_get_embedding_config(self, session: AsyncSession):
        """Test getting an embedding config by ID."""
        config_create = EmbeddingConfig(
            id="embedding-2",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        created = await methods.create_embedding_config_async(session, "user123", config_create)
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved is not None
        assert retrieved.id == created.id
        assert retrieved.user_uuid == "user123"

    async def test_get_embedding_config_wrong_user(self, session: AsyncSession):
        """Test getting embedding config with wrong user ID returns None for user-specific configs."""
        config_create = EmbeddingConfig(
            id="embedding-wrong-user",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        created = await methods.create_embedding_config_async(session, "user123", config_create)
        # User456 should not be able to access user123's config
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, created.uuid, is_superuser=False
            ),
            config_uuid="user456",
        )

        assert retrieved is None

    async def test_get_embedding_config_global_accessible(self, session: AsyncSession):
        """Test that global embedding configs (user_uuid=None) are accessible to all users."""
        # Create a global config by directly inserting into the database
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        global_config = UserEmbedding(
            uuid=config_uuid,
            id="global-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Any user should be able to access the global config
        retrieved_user1 = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=config_uuid,
        )
        retrieved_user2 = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user456", is_superuser=False
            ),
            config_uuid=config_uuid,
        )

        assert retrieved_user1 is not None, "User1 should be able to access global config"
        assert retrieved_user2 is not None, "User2 should be able to access global config"
        assert retrieved_user1.user_uuid is None
        assert retrieved_user2.user_uuid is None

    async def test_list_embedding_configs(self, session: AsyncSession):
        """Test listing embedding configs for a user."""
        for config_id in ["embedding-charlie", "embedding-alpha", "embedding-bravo"]:
            config_create = EmbeddingConfig(
                id=config_id,
                provider="openai",
                model=f"model-{config_id}",
                api_key=f"key-{config_id}",
            )
            await methods.create_embedding_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3
        assert [config.id for config in configs] == [
            "embedding-alpha",
            "embedding-bravo",
            "embedding-charlie",
        ]

    async def test_list_embedding_configs_paginates_after_ordering(self, session: AsyncSession):
        """Test embedding pagination applies after sorting by config ID."""
        for config_id in ["embedding-page-charlie", "embedding-page-alpha", "embedding-page-bravo"]:
            config_create = EmbeddingConfig(
                id=config_id,
                provider="openai",
                model=f"model-{config_id}",
                api_key=f"key-{config_id}",
            )
            await methods.create_embedding_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            skip=1,
            limit=1,
        )

        assert [config.id for config in configs] == ["embedding-page-bravo"]

    async def test_list_embedding_configs_pagination(self, session: AsyncSession):
        """Test listing embedding configs with pagination."""
        for i in range(5):
            config_create = EmbeddingConfig(
                id=f"embedding-page-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_embedding_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=2,
        )
        assert len(configs) == 2

    async def test_update_embedding_config(self, session: AsyncSession):
        """Test updating an embedding config."""
        config_create = EmbeddingConfig(
            id="embedding-3",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=1536,
        )
        config = await methods.create_embedding_config_async(session, "user123", config_create)

        config_update = EmbeddingConfig(
            id="embedding-3",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=3072,
        )
        updated = await methods.update_embedding_config_async(session, config, config_update)

        assert updated.dimension == 3072
        assert updated.model == "text-embedding-3-small"

    async def test_update_embedding_config_clears_nullable_fields(self, session: AsyncSession):
        """Test explicit None clears nullable embedding fields."""
        config_create = EmbeddingConfig(
            id="embedding-clear-nullable",
            description="Original description",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url="https://example.com",
        )
        config = await methods.create_embedding_config_async(session, "user123", config_create)

        config_update = PartialUserEmbeddingSchema(
            id="embedding-clear-nullable",
            description=None,
            base_url=None,
        )
        updated = await methods.update_embedding_config_async(session, config, config_update)

        assert updated.description is None
        assert updated.base_url is None

    async def test_delete_embedding_config(self, session: AsyncSession):
        """Test deleting an embedding config."""
        config_create = EmbeddingConfig(
            id="embedding-4",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        config = await methods.create_embedding_config_async(session, "user123", config_create)
        await session.commit()
        await session.delete(config)
        await session.commit()

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, config.uuid, is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None

    async def test_count_embedding_configs(self, session: AsyncSession):
        """Test counting embedding configs for a user."""
        for i in range(3):
            config_create = EmbeddingConfig(
                id=f"embedding-count-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_embedding_config_async(session, "user123", config_create)

        count = await methods.count_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
        )
        assert count == 3

    async def test_list_embedding_configs_includes_global(self, session: AsyncSession):
        """Test that listing embedding configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = EmbeddingConfig(
                id=f"embedding-list-global-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_embedding_config_async(session, "user123", config_create)

        # Create a global config
        global_config = UserEmbedding(
            uuid=str(uuid_lib.uuid4()),
            id="global-embedding-list",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # List should include both user-specific and global configs
        configs = await methods.list_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3  # 2 user-specific + 1 global

        # Verify we have both types
        user_specific = [c for c in configs if c.user_uuid == "user123"]
        global_configs = [c for c in configs if c.user_uuid is None]
        assert len(user_specific) == 2
        assert len(global_configs) == 1

    async def test_count_embedding_configs_includes_global(self, session: AsyncSession):
        """Test that counting embedding configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = EmbeddingConfig(
                id=f"embedding-count-global-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_embedding_config_async(session, "user456", config_create)

        # Create a global config
        global_config = UserEmbedding(
            uuid=str(uuid_lib.uuid4()),
            id="global-embedding-count",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Count should include both user-specific and global configs
        count = await methods.count_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user456", is_superuser=False
            ),
        )
        assert count == 3  # 2 user-specific + 1 global


class TestLLMConfigService:
    """Test cases for LLM config service functions."""

    async def test_create_llm_config(self, session: AsyncSession):
        """Test creating a new LLM config."""
        config_create = ModelConfig(
            id="llm-1",
            description="Test LLM",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=True,
        )
        config = await methods.create_llm_config_async(session, "user123", config_create)

        assert config.id is not None
        assert config.user_uuid == "user123"
        assert config.model == "gpt-4"
        assert config.temperature == 0.7
        assert config.enable_thinking is True

    async def test_get_llm_config(self, session: AsyncSession):
        """Test getting an LLM config by ID."""
        config_create = ModelConfig(
            id="llm-2",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
        )
        created = await methods.create_llm_config_async(session, "user123", config_create)
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved is not None
        assert retrieved.id == created.id

    async def test_list_llm_configs(self, session: AsyncSession):
        """Test listing LLM configs for a user."""
        for config_id in ["llm-charlie", "llm-alpha", "llm-bravo"]:
            config_create = ModelConfig(
                id=config_id,
                provider="openai",
                model=f"model-{config_id}",
                api_key=f"key-{config_id}",
            )
            await methods.create_llm_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3
        assert [config.id for config in configs] == [
            "llm-alpha",
            "llm-bravo",
            "llm-charlie",
        ]

    async def test_update_llm_config(self, session: AsyncSession):
        """Test updating an LLM config."""
        config_create = ModelConfig(
            id="llm-3",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.5,
            enable_thinking=True,
        )
        config = await methods.create_llm_config_async(session, "user123", config_create)

        config_update = ModelConfig(
            id="llm-3",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.9,
            enable_thinking=False,
        )
        updated = await methods.update_llm_config_async(session, config, config_update)

        assert updated.temperature == 0.9
        assert updated.model == "gpt-4"
        assert updated.enable_thinking is False

    async def test_update_llm_config_can_clear_enable_thinking(self, session: AsyncSession):
        """Test updating an LLM config can explicitly clear enable_thinking."""
        config_create = ModelConfig(
            id="llm-clear-thinking",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            enable_thinking=True,
        )
        config = await methods.create_llm_config_async(session, "user123", config_create)

        config_update = ModelConfig(
            id="llm-clear-thinking",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            enable_thinking=None,
        )
        updated = await methods.update_llm_config_async(session, config, config_update)

        assert updated.enable_thinking is None

    async def test_delete_llm_config(self, session: AsyncSession):
        """Test deleting an LLM config."""
        config_create = ModelConfig(
            id="llm-4",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
        )
        config = await methods.create_llm_config_async(session, "user123", config_create)
        await session.commit()
        await session.delete(config)
        await session.commit()

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, config.uuid, is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None

    async def test_count_llm_configs(self, session: AsyncSession):
        """Test counting LLM configs for a user."""
        for i in range(3):
            config_create = ModelConfig(
                id=f"llm-count-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_llm_config_async(session, "user123", config_create)

        count = await methods.count_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
        )
        assert count == 3

    async def test_get_llm_config_global_accessible(self, session: AsyncSession):
        """Test that global LLM configs are accessible to all users."""
        import uuid as uuid_lib

        # Create a global LLM config
        config_uuid = str(uuid_lib.uuid4())
        global_config = UserLLM(
            uuid=config_uuid,
            id="global-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Any user should be able to access the global config
        retrieved_user1 = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=config_uuid,
        )
        retrieved_user2 = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user456", is_superuser=False
            ),
            config_uuid=config_uuid,
        )

        assert retrieved_user1 is not None
        assert retrieved_user1.user_uuid is None
        assert retrieved_user1.id == "global-llm"

        assert retrieved_user2 is not None
        assert retrieved_user2.user_uuid is None
        assert retrieved_user2.id == "global-llm"

    async def test_list_llm_configs_includes_global(self, session: AsyncSession):
        """Test that listing LLM configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = ModelConfig(
                id=f"llm-list-global-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_llm_config_async(session, "user123", config_create)

        # Create a global config
        global_config = UserLLM(
            uuid=str(uuid_lib.uuid4()),
            id="global-llm-list",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # List should include both user-specific and global configs
        configs = await methods.list_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3  # 2 user-specific + 1 global

        # Verify we have both types
        user_specific = [c for c in configs if c.user_uuid == "user123"]
        global_configs = [c for c in configs if c.user_uuid is None]
        assert len(user_specific) == 2
        assert len(global_configs) == 1

    async def test_count_llm_configs_includes_global(self, session: AsyncSession):
        """Test that counting LLM configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = ModelConfig(
                id=f"llm-count-global-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_llm_config_async(session, "user456", config_create)

        # Create a global config
        global_config = UserLLM(
            uuid=str(uuid_lib.uuid4()),
            id="global-llm-count",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Count should include both user-specific and global configs
        count = await methods.count_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user456", is_superuser=False
            ),
        )
        assert count == 3  # 2 user-specific + 1 global


class TestAgentConfigService:
    """Test cases for agent config service functions."""

    async def test_create_agent_config(self, session: AsyncSession):
        """Test creating a new agent config."""
        config_create = AgentConfig(
            id="agent-1",
            description="Test agent",
            model_id="model123",
            system_prompt="You are a helpful assistant",
            response_format={"type": "object", "properties": {"answer": {"type": "string"}}},
        )
        config = await methods.create_agent_config_async(session, "user123", config_create)

        assert config.id is not None
        assert config.user_uuid == "user123"
        assert config.model_id == "model123"
        assert config.response_format == {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
        }

    async def test_get_agent_config(self, session: AsyncSession):
        """Test getting an agent config by ID."""
        config_create = AgentConfig(
            id="agent-2",
            model_id="model123",
        )
        created = await methods.create_agent_config_async(session, "user123", config_create)
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved is not None
        assert retrieved.id == created.id

    async def test_list_agent_configs(self, session: AsyncSession):
        """Test listing agent configs for a user."""
        for config_id in ["agent-charlie", "agent-alpha", "agent-bravo"]:
            config_create = AgentConfig(
                id=config_id,
                model_id=f"model-{config_id}",
            )
            await methods.create_agent_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3
        assert [config.id for config in configs] == [
            "agent-alpha",
            "agent-bravo",
            "agent-charlie",
        ]

    async def test_update_agent_config(self, session: AsyncSession):
        """Test updating an agent config."""
        config_create = AgentConfig(
            id="agent-3",
            model_id="model123",
            system_prompt="Old prompt",
        )
        config = await methods.create_agent_config_async(session, "user123", config_create)

        config_update = AgentConfig(
            id="agent-3",
            model_id="model123",
            system_prompt="New prompt",
            response_format={"type": "object", "properties": {"result": {"type": "integer"}}},
        )
        updated = await methods.update_agent_config_async(session, config, config_update)

        assert updated.system_prompt == "New prompt"
        assert updated.model_id == "model123"
        assert updated.response_format == {
            "type": "object",
            "properties": {"result": {"type": "integer"}},
        }

    async def test_update_agent_config_clears_nullable_fields(self, session: AsyncSession):
        """Test explicit None clears nullable agent fields."""
        config_create = AgentConfig(
            id="agent-clear-nullable",
            model_id="model123",
            tool_ids=["tool-a"],
            skill_ids=["skill-a"],
            system_prompt="Original prompt",
            response_format={"type": "object"},
        )
        config = await methods.create_agent_config_async(session, "user123", config_create)

        config_update = PartialUserAgentSchema(
            id="agent-clear-nullable",
            description=None,
            tool_ids=None,
            skill_ids=None,
            system_prompt=None,
            response_format=None,
        )
        updated = await methods.update_agent_config_async(session, config, config_update)

        assert updated.description is None
        assert updated.tools_ids is None
        assert updated.skill_ids is None
        assert updated.system_prompt is None
        assert updated.response_format is None

    async def test_delete_agent_config(self, session: AsyncSession):
        """Test deleting an agent config."""
        config_create = AgentConfig(
            id="agent-4",
            model_id="model123",
        )
        config = await methods.create_agent_config_async(session, "user123", config_create)
        await session.commit()
        await session.delete(config)
        await session.commit()

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, config.uuid, is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None

    async def test_count_agent_configs(self, session: AsyncSession):
        """Test counting agent configs for a user."""
        for i in range(3):
            config_create = AgentConfig(
                id=f"agent-count-{i}",
                model_id=f"model-{i}",
            )
            await methods.create_agent_config_async(session, "user123", config_create)

        count = await methods.count_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
        )
        assert count == 3

    async def test_get_agent_config_global_accessible(self, session: AsyncSession):
        """Test that global agent configs are accessible to all users."""
        import uuid as uuid_lib

        # Create a global agent config
        config_uuid = str(uuid_lib.uuid4())
        global_config = UserAgent(
            uuid=config_uuid,
            id="global-agent",
            model_id="model123",
            system_prompt="You are a helpful assistant",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Any user should be able to access the global config
        retrieved_user1 = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=config_uuid,
        )
        retrieved_user2 = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user456", is_superuser=False
            ),
            config_uuid=config_uuid,
        )

        assert retrieved_user1 is not None
        assert retrieved_user1.user_uuid is None
        assert retrieved_user1.id == "global-agent"

        assert retrieved_user2 is not None
        assert retrieved_user2.user_uuid is None
        assert retrieved_user2.id == "global-agent"

    async def test_list_agent_configs_includes_global(self, session: AsyncSession):
        """Test that listing agent configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = AgentConfig(
                id=f"agent-list-global-{i}",
                model_id=f"model-{i}",
            )
            await methods.create_agent_config_async(session, "user123", config_create)

        # Create a global config
        global_config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="global-agent-list",
            model_id="model123",
            system_prompt="You are a helpful assistant",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # List should include both user-specific and global configs
        configs = await methods.list_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        assert len(configs) == 3  # 2 user-specific + 1 global

        # Verify we have both types
        user_specific = [c for c in configs if c.user_uuid == "user123"]
        global_configs = [c for c in configs if c.user_uuid is None]
        assert len(user_specific) == 2
        assert len(global_configs) == 1

    async def test_count_agent_configs_includes_global(self, session: AsyncSession):
        """Test that counting agent configs includes both user-specific and global configs."""
        import uuid as uuid_lib

        # Create user-specific configs
        for i in range(2):
            config_create = AgentConfig(
                id=f"agent-count-global-{i}",
                model_id=f"model-{i}",
            )
            await methods.create_agent_config_async(session, "user456", config_create)

        # Create a global config
        global_config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="global-agent-count",
            model_id="model123",
            system_prompt="You are a helpful assistant",
            user_uuid=None,  # Global config
        )
        session.add(global_config)
        await session.commit()

        # Count should include both user-specific and global configs
        count = await methods.count_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user456", is_superuser=False
            ),
        )
        assert count == 3  # 2 user-specific + 1 global


class TestEmbeddingRepositoryImpl:
    """Test cases for UserEmbeddingRepositoryImpl abstract methods."""

    async def test_update_embedding_config_create_new(self, session: AsyncSession):
        """Test creating a new embedding config via update_embedding_config."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        config = EmbeddingConfig(
            id="repo-embedding-1",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=1536,
        )

        await repo.update_embedding_config_async(config)

        # Verify it was created
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-embedding-1",
        )
        assert retrieved is not None
        assert retrieved.dimension == 1536

    async def test_update_embedding_config_update_existing(self, session: AsyncSession):
        """Test updating an existing embedding config via update_embedding_config."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        # Create initial config
        config_create = EmbeddingConfig(
            id="repo-embedding-2",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=1536,
        )
        await methods.create_embedding_config_async(session, "user123", config_create)

        # Update via repository
        config_update = EmbeddingConfig(
            id="repo-embedding-2",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=3072,
        )
        await repo.update_embedding_config_async(config_update)

        # Verify it was updated
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-embedding-2",
        )
        assert retrieved.dimension == 3072

    async def test_get_embedding_config_returns_config_type(self, session: AsyncSession):
        """Test that get_embedding_config returns EmbeddingConfig type."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        config_create = EmbeddingConfig(
            id="repo-embedding-3",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        await methods.create_embedding_config_async(session, "user123", config_create)

        result = await repo.get_embedding_config_async("repo-embedding-3")

        assert result is not None
        assert isinstance(result, EmbeddingConfig)
        assert result.id == "repo-embedding-3"
        assert result.provider == "openai"

    async def test_get_embedding_config_returns_none_when_not_found(self, session: AsyncSession):
        """Test that get_embedding_config returns None when config not found."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        result = await repo.get_embedding_config_async("nonexistent")

        assert result is None

    async def test_list_embedding_configs_returns_config_types(self, session: AsyncSession):
        """Test that list_embedding_configs returns list of EmbeddingConfig types."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        for i in range(3):
            config = EmbeddingConfig(
                id=f"repo-embedding-list-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_embedding_config_async(session, "user123", config)

        results = await repo.list_embedding_configs_async()

        assert len(results) == 3
        assert all(isinstance(c, EmbeddingConfig) for c in results)

    async def test_delete_embedding_config(self, session: AsyncSession):
        """Test deleting an embedding config."""
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")

        config = EmbeddingConfig(
            id="repo-embedding-delete",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        await methods.create_embedding_config_async(session, "user123", config)

        await repo.delete_embedding_config_async("repo-embedding-delete")

        # Verify it was deleted
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserEmbedding,
            filters=UserScopedReadableFilterSet(
                models.UserEmbedding.user_uuid, "repo-embedding-delete", is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None


class TestLLMRepositoryImpl:
    """Test cases for UserLLMRepositoryImpl abstract methods."""

    async def test_update_model_config_create_new(self, session: AsyncSession):
        """Test creating a new model config via update_model_config."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        config = ModelConfig(
            id="repo-llm-1",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=True,
        )

        await repo.update_model_config_async(config)

        # Verify it was created
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-llm-1",
        )
        assert retrieved is not None
        assert retrieved.temperature == 0.7
        assert retrieved.enable_thinking is True

    async def test_update_model_config_update_existing(self, session: AsyncSession):
        """Test updating an existing model config via update_model_config."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        # Create initial config
        config_create = ModelConfig(
            id="repo-llm-2",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.5,
            enable_thinking=True,
        )
        await methods.create_llm_config_async(session, "user123", config_create)

        # Update via repository
        config_update = ModelConfig(
            id="repo-llm-2",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.9,
            enable_thinking=False,
        )
        await repo.update_model_config_async(config_update)

        # Verify it was updated
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-llm-2",
        )
        assert retrieved.temperature == 0.9
        assert retrieved.enable_thinking is False

    async def test_get_model_config_returns_config_type(self, session: AsyncSession):
        """Test that get_model_config returns ModelConfig type."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        config_create = ModelConfig(
            id="repo-llm-3",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            enable_thinking=True,
        )
        await methods.create_llm_config_async(session, "user123", config_create)

        result = await repo.get_model_config_async("repo-llm-3")

        assert result is not None
        assert isinstance(result, ModelConfig)
        assert result.id == "repo-llm-3"
        assert result.provider == "openai"
        assert result.enable_thinking is True

    async def test_get_model_config_returns_none_when_not_found(self, session: AsyncSession):
        """Test that get_model_config returns None when config not found."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        result = await repo.get_model_config_async("nonexistent")

        assert result is None

    async def test_list_model_configs_returns_config_types(self, session: AsyncSession):
        """Test that list_model_configs returns list of ModelConfig types."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        for i in range(3):
            config = ModelConfig(
                id=f"repo-llm-list-{i}",
                provider="openai",
                model=f"model-{i}",
                api_key=f"key-{i}",
            )
            await methods.create_llm_config_async(session, "user123", config)

        results = await repo.list_model_configs_async()

        assert len(results) == 3
        assert all(isinstance(c, ModelConfig) for c in results)

    async def test_delete_model_config(self, session: AsyncSession):
        """Test deleting a model config."""
        repo = UserLLMRepositoryImpl(user_uuid="user123")

        config = ModelConfig(
            id="repo-llm-delete",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
        )
        await methods.create_llm_config_async(session, "user123", config)

        await repo.delete_model_config_async("repo-llm-delete")

        # Verify it was deleted
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserLLM,
            filters=UserScopedReadableFilterSet(
                models.UserLLM.user_uuid, "repo-llm-delete", is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None


class TestAgentRepositoryImpl:
    """Test cases for UserAgentRepositoryImpl abstract methods."""

    async def test_update_agent_config_create_new(self, session: AsyncSession):
        """Test creating a new agent config via update_agent_config."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        config = AgentConfig(
            id="repo-agent-1",
            model_id="model123",
            description="Test agent",
            system_prompt="You are helpful",
            response_format={"type": "object", "properties": {"name": {"type": "string"}}},
        )

        await repo.update_agent_config_async(config)

        # Verify it was created
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-agent-1",
        )
        assert retrieved is not None
        assert retrieved.system_prompt == "You are helpful"
        assert retrieved.response_format == {
            "type": "object",
            "properties": {"name": {"type": "string"}},
        }

    async def test_update_agent_config_update_existing(self, session: AsyncSession):
        """Test updating an existing agent config via update_agent_config."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        # Create initial config
        config_create = AgentConfig(
            id="repo-agent-2",
            model_id="model123",
            system_prompt="Old prompt",
        )
        await methods.create_agent_config_async(session, "user123", config_create)

        # Update via repository
        config_update = AgentConfig(
            id="repo-agent-2",
            model_id="model123",
            system_prompt="New prompt",
        )
        await repo.update_agent_config_async(config_update)

        # Verify it was updated
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-agent-2",
        )
        assert retrieved.system_prompt == "New prompt"

    async def test_get_agent_config_returns_config_type(self, session: AsyncSession):
        """Test that get_agent_config returns AgentConfig type."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        config_create = AgentConfig(
            id="repo-agent-3",
            model_id="model123",
        )
        await methods.create_agent_config_async(session, "user123", config_create)

        result = await repo.get_agent_config_async("repo-agent-3")

        assert result is not None
        assert isinstance(result, AgentConfig)
        assert result.id == "repo-agent-3"
        assert result.model_id == "model123"

    async def test_get_agent_config_returns_none_when_not_found(self, session: AsyncSession):
        """Test that get_agent_config returns None when config not found."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        result = await repo.get_agent_config_async("nonexistent")

        assert result is None

    async def test_list_agent_configs_returns_config_types(self, session: AsyncSession):
        """Test that list_agent_configs returns list of AgentConfig types."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        for i in range(3):
            config = AgentConfig(
                id=f"repo-agent-list-{i}",
                model_id=f"model-{i}",
            )
            await methods.create_agent_config_async(session, "user123", config)

        results = await repo.list_agent_configs_async()

        assert len(results) == 3
        assert all(isinstance(c, AgentConfig) for c in results)

    async def test_delete_agent_config(self, session: AsyncSession):
        """Test deleting an agent config."""
        repo = UserAgentRepositoryImpl(user_uuid="user123")

        config = AgentConfig(
            id="repo-agent-delete",
            model_id="model123",
        )
        await methods.create_agent_config_async(session, "user123", config)

        await repo.delete_agent_config_async("repo-agent-delete")

        # Verify it was deleted
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserAgent,
            filters=UserScopedReadableFilterSet(
                models.UserAgent.user_uuid, "repo-agent-delete", is_superuser=False
            ),
            config_uuid="user123",
        )
        assert retrieved is None


class TestConfigRepositoryUnusedKwargs:
    """Playground 0.1.50+: unused implement-specific kwargs must be accepted."""

    async def test_embedding_repository_ignores_unused_kwargs(self, session: AsyncSession):
        repo = UserEmbeddingRepositoryImpl(user_uuid="user123")
        config = EmbeddingConfig(
            id="kwargs-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=1536,
        )
        await repo.update_embedding_config_async(config, unused_flag=True)
        loaded = await repo.get_embedding_config_async("kwargs-embedding", unused_flag=True)
        assert loaded is not None
        listed = await repo.list_embedding_configs_async(unused_flag=True)
        assert any(c.id == "kwargs-embedding" for c in listed)
        await repo.delete_embedding_config_async("kwargs-embedding", unused_flag=True)
        assert await repo.get_embedding_config_async("kwargs-embedding") is None

    async def test_model_repository_ignores_unused_kwargs(self, session: AsyncSession):
        repo = UserLLMRepositoryImpl(user_uuid="user123")
        config = ModelConfig(
            id="kwargs-llm",
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
        )
        await repo.update_model_config_async(config, unused_flag=True)
        loaded = await repo.get_model_config_async("kwargs-llm", unused_flag=True)
        assert loaded is not None
        listed = await repo.list_model_configs_async(unused_flag=True)
        assert any(c.id == "kwargs-llm" for c in listed)
        await repo.delete_model_config_async("kwargs-llm", unused_flag=True)
        assert await repo.get_model_config_async("kwargs-llm") is None

    async def test_agent_repository_ignores_unused_kwargs(self, session: AsyncSession):
        repo = UserAgentRepositoryImpl(user_uuid="user123")
        config = AgentConfig(id="kwargs-agent", model_id="model123")
        await repo.update_agent_config_async(config, unused_flag=True)
        loaded = await repo.get_agent_config_async("kwargs-agent", unused_flag=True)
        assert loaded is not None
        listed = await repo.list_agent_configs_async(unused_flag=True)
        assert any(c.id == "kwargs-agent" for c in listed)
        await repo.delete_agent_config_async("kwargs-agent", unused_flag=True)
        assert await repo.get_agent_config_async("kwargs-agent") is None

    async def test_tool_repository_ignores_unused_kwargs(self, session: AsyncSession):
        repo = UserToolRepositoryImpl(user_uuid="user123")
        config = ToolConfig(
            id="kwargs-tool",
            description="kwargs tool",
            transport="stdio",
        )
        await repo.update_tool_config_async(config, unused_flag=True)
        loaded = await repo.get_tool_config_async("kwargs-tool", unused_flag=True)
        assert loaded is not None
        listed = await repo.list_tool_configs_async(unused_flag=True)
        assert any(c.id == "kwargs-tool" for c in listed)
        await repo.delete_tool_config_async("kwargs-tool", unused_flag=True)
        assert await repo.get_tool_config_async("kwargs-tool") is None

    async def test_skill_repository_ignores_unused_kwargs(self, session: AsyncSession):
        repo = UserSkillRepositoryImpl(user_uuid="user123")
        config = SkillConfig(
            id="kwargs-skill",
            description="kwargs skill",
        )
        await repo.update_skill_config_async(config, unused_flag=True)
        loaded = await repo.get_skill_config_async("kwargs-skill", unused_flag=True)
        assert loaded is not None
        listed = await repo.list_skill_configs_async(unused_flag=True)
        assert any(c.id == "kwargs-skill" for c in listed)
        await repo.delete_skill_config_async("kwargs-skill", unused_flag=True)
        assert await repo.get_skill_config_async("kwargs-skill") is None


# ============================================================================
# Tool Config Tests
# ============================================================================


class TestToolConfigMethods:
    """Test cases for tool config methods."""

    async def test_create_tool_config(self, session: AsyncSession):
        """Test creating a tool config."""
        config_create = ToolConfig(
            id="test-tool",
            description="Test tool",
            transport="stdio",
            command="python",
            args=["script.py"],
        )

        config = await methods.create_tool_config_async(session, "user123", config_create)

        assert config.id == "test-tool"
        assert config.user_uuid == "user123"
        assert config.transport == "stdio"
        assert config.command == "python"
        assert config.args == ["script.py"]
        assert config.uuid is not None
        assert config.is_active is True  # Default value should be True

    async def test_get_tool_config_by_uuid(self, session: AsyncSession):
        """Test getting a tool config by UUID."""
        config_create = ToolConfig(
            id="test-tool-uuid",
            description="Test tool UUID",
            transport="sse",
        )
        created = await methods.create_tool_config_async(session, "user123", config_create)

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved is not None
        assert retrieved.id == "test-tool-uuid"
        assert retrieved.uuid == created.uuid

    async def test_get_tool_config_by_id(self, session: AsyncSession):
        """Test getting a tool config by ID."""
        config_create = ToolConfig(
            id="test-tool-id",
            description="Test tool ID",
            transport="streamable_http",
            url="http://localhost:8000",
        )
        await methods.create_tool_config_async(session, "user123", config_create)

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="test-tool-id",
        )

        assert retrieved is not None
        assert retrieved.id == "test-tool-id"
        assert retrieved.transport == "streamable_http"
        assert retrieved.url == "http://localhost:8000"

    async def test_get_tool_config_not_found(self, session: AsyncSession):
        """Test getting a non-existent tool config."""
        result = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="nonexistent",
        )

        assert result is None

    async def test_list_tool_configs(self, session: AsyncSession):
        """Test listing tool configs."""
        for config_id in ["tool-charlie", "tool-alpha", "tool-bravo"]:
            config = ToolConfig(
                id=config_id,
                description=f"Tool {config_id}",
                transport="stdio",
            )
            await methods.create_tool_config_async(session, "user123", config)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )

        assert len(configs) == 3
        assert all(c.user_uuid == "user123" for c in configs)
        assert [config.id for config in configs] == [
            "tool-alpha",
            "tool-bravo",
            "tool-charlie",
        ]

    async def test_list_tool_configs_with_pagination(self, session: AsyncSession):
        """Test listing tool configs with pagination."""
        for i in range(5):
            config = ToolConfig(
                id=f"tool-page-{i}",
                description=f"Tool page {i}",
                transport="stdio",
            )
            await methods.create_tool_config_async(session, "user123", config)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=2,
        )

        assert len(configs) == 2

        configs = await methods.list_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            skip=2,
            limit=2,
        )

        assert len(configs) == 2

    async def test_count_tool_configs(self, session: AsyncSession):
        """Test counting tool configs."""
        for i in range(3):
            config = ToolConfig(
                id=f"tool-count-{i}",
                description=f"Tool count {i}",
                transport="stdio",
            )
            await methods.create_tool_config_async(session, "user123", config)

        count = await methods.count_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
        )

        assert count == 3

    async def test_update_tool_config(self, session: AsyncSession):
        """Test updating a tool config."""
        config_create = ToolConfig(
            id="tool-update",
            description="Tool update",
            transport="stdio",
            command="python",
        )
        created = await methods.create_tool_config_async(session, "user123", config_create)

        config_update = ToolConfig(
            id="tool-update",
            description="Tool update",
            transport="sse",
            command="node",
            url="http://example.com",
        )
        updated = await methods.update_tool_config_async(session, created, config_update)

        assert updated.id == "tool-update"
        assert updated.transport == "sse"
        assert updated.command == "node"
        assert updated.url == "http://example.com"

    async def test_update_tool_config_is_active(self, session: AsyncSession):
        """Test updating the is_active field of a tool config."""
        config_create = ToolConfig(
            id="tool-is-active",
            description="Tool is active",
            transport="stdio",
        )
        created = await methods.create_tool_config_async(session, "user123", config_create)
        assert created.is_active is True

        # Update to deactivate
        from fivccliche.modules.agent_configs import schemas

        config_update = schemas.UserToolSchema(
            id="tool-is-active",
            description="Tool is active",
            transport="stdio",
            is_active=False,
        )
        updated = await methods.update_tool_config_async(session, created, config_update)

        assert updated.is_active is False

        # Update to reactivate
        config_update2 = schemas.UserToolSchema(
            id="tool-is-active",
            description="Tool is active",
            transport="stdio",
            is_active=True,
        )
        updated2 = await methods.update_tool_config_async(session, updated, config_update2)

        assert updated2.is_active is True

    async def test_update_tool_config_clears_nullable_fields(self, session: AsyncSession):
        """Test explicit None clears nullable tool fields."""
        config_create = ToolConfig(
            id="tool-clear-nullable",
            description="Original description",
            transport="stdio",
            command="python",
            args=["script.py"],
            env={"DEBUG": "1"},
            functions=["my_fn"],
        )
        created = await methods.create_tool_config_async(session, "user123", config_create)

        config_update = PartialUserToolSchema(
            id="tool-clear-nullable",
            description=None,
            command=None,
            args=None,
            env=None,
            url=None,
            functions=None,
        )
        updated = await methods.update_tool_config_async(session, created, config_update)

        assert updated.description is None
        assert updated.command is None
        assert updated.args is None
        assert updated.env is None
        assert updated.url is None
        assert updated.functions is None

    async def test_delete_tool_config(self, session: AsyncSession):
        """Test deleting a tool config."""
        config_create = ToolConfig(
            id="tool-delete",
            description="Tool delete",
            transport="stdio",
        )
        created = await methods.create_tool_config_async(session, "user123", config_create)

        await session.commit()
        await session.delete(created)
        await session.commit()

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="tool-delete",
        )
        assert retrieved is None

    async def test_tool_config_user_scoped_uniqueness(self, session: AsyncSession):
        """Test that tool config IDs are unique within user scope."""
        config1 = ToolConfig(
            id="shared-id",
            description="Shared ID 1",
            transport="stdio",
        )
        await methods.create_tool_config_async(session, "user1", config1)
        await session.commit()

        # Same ID for different user should work
        config2 = ToolConfig(
            id="shared-id",
            description="Shared ID 2",
            transport="sse",
        )
        created = await methods.create_tool_config_async(session, "user2", config2)
        await session.commit()
        assert created.user_uuid == "user2"

        # Same ID for same user should fail
        config3 = ToolConfig(
            id="shared-id",
            description="Shared ID 3",
            transport="streamable_http",
        )
        await methods.create_tool_config_async(session, "user1", config3)
        with pytest.raises(Exception):  # SQLAlchemy integrity error. # noqa
            await session.commit()


class TestToolConfigRepository:
    """Test cases for tool config repository."""

    async def test_create_tool_config_via_repo(self, session: AsyncSession):
        """Test creating a tool config via repository."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        config = ToolConfig(
            id="repo-tool",
            description="Repo tool",
            transport="stdio",
        )
        await repo.update_tool_config_async(config)

        # Verify it was created
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-tool",
        )
        assert retrieved is not None
        assert retrieved.id == "repo-tool"

    async def test_get_tool_config_via_repo(self, session: AsyncSession):
        """Test getting a tool config via repository."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        config = ToolConfig(
            id="repo-tool-get",
            description="Repo tool get",
            transport="sse",
        )
        await methods.create_tool_config_async(session, "user123", config)

        result = await repo.get_tool_config_async("repo-tool-get")

        assert result is not None
        assert isinstance(result, ToolConfig)
        assert result.id == "repo-tool-get"

    async def test_get_tool_config_via_repo_returns_none_when_not_found(
        self, session: AsyncSession
    ):
        """Test that get_tool_config returns None when config not found."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        result = await repo.get_tool_config_async("nonexistent")

        assert result is None

    async def test_list_tool_configs_via_repo(self, session: AsyncSession):
        """Test listing tool configs via repository."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        for i in range(3):
            config = ToolConfig(
                id=f"repo-tool-list-{i}",
                description=f"Repo tool list {i}",
                transport="stdio",
            )
            await methods.create_tool_config_async(session, "user123", config)

        results = await repo.list_tool_configs_async()

        assert len(results) == 3
        assert all(isinstance(c, ToolConfig) for c in results)

    async def test_delete_tool_config_via_repo(self, session: AsyncSession):
        """Test deleting a tool config via repository."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        config = ToolConfig(
            id="repo-tool-delete",
            description="Repo tool delete",
            transport="stdio",
        )
        await methods.create_tool_config_async(session, "user123", config)

        await repo.delete_tool_config_async("repo-tool-delete")

        # Verify it was deleted
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-tool-delete",
        )
        assert retrieved is None

    async def test_update_tool_config_create_new(self, session: AsyncSession):
        """Test creating a new tool config via update_tool_config_async."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        config = ToolConfig(
            id="repo-tool-update-1",
            description="Repo tool update",
            transport="stdio",
            command="python",
            args=["script.py"],
        )

        await repo.update_tool_config_async(config)

        # Verify it was created
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-tool-update-1",
        )
        assert retrieved is not None
        assert retrieved.id == "repo-tool-update-1"
        assert retrieved.transport == "stdio"
        assert retrieved.command == "python"
        assert retrieved.args == ["script.py"]

    async def test_update_tool_config_update_existing(self, session: AsyncSession):
        """Test updating an existing tool config via update_tool_config_async."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        # Create initial config
        config_create = ToolConfig(
            id="repo-tool-update-2",
            description="Initial description",
            transport="stdio",
            command="python",
        )
        await methods.create_tool_config_async(session, "user123", config_create)

        # Update via repository
        config_update = ToolConfig(
            id="repo-tool-update-2",
            description="Updated description",
            transport="sse",
            command="node",
            url="http://example.com",
        )
        await repo.update_tool_config_async(config_update)

        # Verify it was updated
        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserTool,
            filters=UserScopedReadableFilterSet(
                models.UserTool.user_uuid, "user123", is_superuser=False
            ),
            config_id="repo-tool-update-2",
        )
        assert retrieved.description == "Updated description"
        assert retrieved.transport == "sse"
        assert retrieved.command == "node"
        assert retrieved.url == "http://example.com"

    async def test_update_tool_config_returns_none(self, session: AsyncSession):
        """Test that update_tool_config_async returns None."""
        repo = UserToolRepositoryImpl(user_uuid="user123")

        config = ToolConfig(
            id="repo-tool-update-3",
            description="Test",
            transport="stdio",
        )

        result = await repo.update_tool_config_async(config)

        assert result is None


class TestSkillConfigMethods:
    """Test cases for skill config methods."""

    async def test_list_skill_configs_orders_by_id(self, session: AsyncSession):
        """Test listing skill configs sorted by config ID."""
        for config_id in ["skill-charlie", "skill-alpha", "skill-bravo"]:
            config_create = schemas.UserSkillSchema(
                id=config_id,
                description=f"Skill {config_id}",
            )
            await methods.create_skill_config_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserSkill,
            filters=UserScopedReadableFilterSet(
                models.UserSkill.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )

        assert [config.id for config in configs] == [
            "skill-alpha",
            "skill-bravo",
            "skill-charlie",
        ]

    async def test_update_skill_config_clears_resources(self, session: AsyncSession):
        """Test explicit None clears nullable skill resources."""
        config_create = schemas.UserSkillSchema(
            id="skill-clear-resources",
            description="Skill description",
            instructions="Original instructions",
            tool_ids=["tool-a"],
            resources={"notes": "original"},
        )
        created = await methods.create_skill_config_async(session, "user123", config_create)

        config_update = PartialUserSkillSchema(
            id="skill-clear-resources",
            resources=None,
        )
        updated = await methods.update_skill_config_async(session, created, config_update)

        assert updated.resources is None


# ============================================================================
# Question Config Tests
# ============================================================================


class TestQuestionConfigMethods:
    """Test cases for question config methods."""

    async def test_create_question(self, session: AsyncSession):
        """Test creating a question config."""
        config_create = schemas.UserQuestionSchema(
            id="question-create",
            question="What should the agent ask next?",
            is_active=True,
        )

        config = await _create_question_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert config.id == "question-create"
        assert config.question == "What should the agent ask next?"
        assert config.is_active is True
        assert config.user_uuid == "user123"
        assert config.updated_user_uuid == "user123"
        assert config.uuid is not None

    async def test_create_question_with_answer(self, session: AsyncSession):
        """Test creating a question config with an answer."""
        config_create = schemas.UserQuestionSchema(
            id="question-create-answer",
            question="What is the answer?",
            answer="The answer is available.",
        )

        config = await _create_question_async(session, "user123", config_create)

        assert config.answer == "The answer is available."

    async def test_create_question_default_is_inactive(self, session: AsyncSession):
        """Test that question configs default to inactive."""
        config_create = schemas.UserQuestionSchema(
            id="question-default",
            question="Should this start inactive?",
        )

        config = await _create_question_async(session, "user123", config_create)

        assert config.is_active is False

    async def test_create_question_default_is_to_user_false(self, session: AsyncSession):
        """Test that omitted is_to_user is stored as false."""
        config_create = schemas.UserQuestionSchema(
            id="question-default-direction",
            question="Does this default to the user asking?",
        )

        config = await _create_question_async(session, "user123", config_create)

        assert config.is_to_user is False

    async def test_create_question_is_to_user_true(self, session: AsyncSession):
        """Test creating a question asked to the user."""
        config_create = schemas.UserQuestionSchema(
            id="question-to-user",
            question="What should the user answer?",
            is_to_user=True,
        )

        config = await _create_question_async(session, "user123", config_create)

        assert config.is_to_user is True

    async def test_get_question_by_uuid(self, session: AsyncSession):
        """Test getting a question config by UUID."""
        config_create = schemas.UserQuestionSchema(
            id="question-uuid",
            question="Can this be fetched by UUID?",
        )
        created = await _create_question_async(session, "user123", config_create)

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved is not None
        assert retrieved.id == "question-uuid"
        assert retrieved.uuid == created.uuid

    async def test_get_question_by_id(self, session: AsyncSession):
        """Test getting a question config by user-scoped ID."""
        config_create = schemas.UserQuestionSchema(
            id="question-id",
            question="Can this be fetched by ID?",
        )
        await _create_question_async(session, "user123", config_create)

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            config_id="question-id",
        )

        assert retrieved is not None
        assert retrieved.id == "question-id"
        assert retrieved.question == "Can this be fetched by ID?"

    async def test_get_question_not_found(self, session: AsyncSession):
        """Test getting a non-existent question config."""
        result = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            config_id="missing",
        )

        assert result is None

    async def test_list_questions(self, session: AsyncSession):
        """Test listing question configs."""
        for config_id in ["question-charlie", "question-alpha", "question-bravo"]:
            config_create = schemas.UserQuestionSchema(
                id=config_id,
                question=f"Question {config_id}?",
            )
            await _create_question_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )

        assert len(configs) == 3
        assert all(config.user_uuid == "user123" for config in configs)
        assert [config.id for config in configs] == [
            "question-alpha",
            "question-bravo",
            "question-charlie",
        ]

    async def test_list_questions_with_pagination(self, session: AsyncSession):
        """Test listing question configs with pagination."""
        for i in range(5):
            config_create = schemas.UserQuestionSchema(
                id=f"question-page-{i}",
                question=f"Paged question {i}?",
            )
            await _create_question_async(session, "user123", config_create)

        configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=2,
        )

        assert len(configs) == 2

        configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            skip=2,
            limit=2,
        )

        assert len(configs) == 2

    async def test_list_questions_filters_by_is_active(self, session: AsyncSession):
        """Test listing question configs filtered by active state."""
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-active-1",
                question="Active question one?",
                is_active=True,
            ),
        )
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-active-2",
                question="Active question two?",
                is_active=True,
            ),
        )
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-inactive",
                question="Inactive question?",
                is_active=False,
            ),
        )

        active_filters = QuestionFilterSet("user123", is_superuser=False)
        active_filters.parse(is_active=True)
        active_configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            skip=0,
            limit=100,
            filters=active_filters,
        )
        inactive_filters = QuestionFilterSet("user123", is_superuser=False)
        inactive_filters.parse(is_active=False)
        inactive_configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            skip=0,
            limit=100,
            filters=inactive_filters,
        )

        assert {config.id for config in active_configs} == {
            "question-active-1",
            "question-active-2",
        }
        assert {config.id for config in inactive_configs} == {"question-inactive"}

    async def test_count_questions(self, session: AsyncSession):
        """Test counting question configs."""
        for i in range(3):
            config_create = schemas.UserQuestionSchema(
                id=f"question-count-{i}",
                question=f"Count question {i}?",
            )
            await _create_question_async(session, "user123", config_create)

        count = await methods.count_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
        )

        assert count == 3

    async def test_count_questions_filters_by_is_active(self, session: AsyncSession):
        """Test counting question configs filtered by active state."""
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-count-active",
                question="Active count question?",
                is_active=True,
            ),
        )
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-count-inactive",
                question="Inactive count question?",
                is_active=False,
            ),
        )

        active_filters = QuestionFilterSet("user123", is_superuser=False)
        active_filters.parse(is_active=True)
        active_count = await methods.count_user_scoped_async(
            session,
            models.UserQuestion,
            filters=active_filters,
        )
        inactive_filters = QuestionFilterSet("user123", is_superuser=False)
        inactive_filters.parse(is_active=False)
        inactive_count = await methods.count_user_scoped_async(
            session,
            models.UserQuestion,
            filters=inactive_filters,
        )

        assert active_count == 1
        assert inactive_count == 1

    async def test_update_question(self, session: AsyncSession):
        """Test updating a question config."""
        config_create = schemas.UserQuestionSchema(
            id="question-update",
            question="Original question?",
        )
        created = await _create_question_async(session, "user123", config_create)

        config_update = schemas.UserQuestionSchema(
            id="question-update",
            question="Updated question?",
            answer="Updated answer.",
            is_active=True,
        )
        updated = await _update_question_async(
            session, created, config_update, updated_user_uuid="user456"
        )

        assert updated.question == "Updated question?"
        assert updated.answer == "Updated answer."
        assert updated.is_active is True
        assert updated.updated_user_uuid == "user456"

    async def test_update_question_preserves_answer_when_omitted(self, session: AsyncSession):
        """Test partial question updates preserve answer when omitted."""
        config_create = schemas.UserQuestionSchema(
            id="question-preserve-answer",
            question="Original question?",
            answer="Original answer.",
            is_active=True,
        )
        created = await _create_question_async(session, "user123", config_create)

        config_update = schemas.UserQuestionSchema(
            id="question-preserve-answer",
            question="Updated question?",
        )
        updated = await _update_question_async(session, created, config_update)

        assert updated.question == "Updated question?"
        assert updated.answer == "Original answer."
        assert updated.is_active is True

    async def test_update_question_is_to_user(self, session: AsyncSession):
        """Test updating is_to_user to true and then false."""
        created = await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-update-direction",
                question="Who is this asked of?",
            ),
        )
        assert created.is_to_user is False

        asked_of_user = await _update_question_async(
            session,
            created,
            PartialUserQuestionSchema(is_to_user=True),
        )
        assert asked_of_user.is_to_user is True

        asked_of_agent = await _update_question_async(
            session,
            asked_of_user,
            PartialUserQuestionSchema(is_to_user=False),
        )
        assert asked_of_agent.is_to_user is False

    async def test_update_question_omits_is_to_user(self, session: AsyncSession):
        """Test a partial update leaves is_to_user unchanged."""
        created = await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(
                id="question-preserve-direction",
                question="Asked to the user?",
                is_to_user=True,
            ),
        )

        updated = await _update_question_async(
            session,
            created,
            PartialUserQuestionSchema(question="Still asked to the user?"),
        )

        assert updated.question == "Still asked to the user?"
        assert updated.is_to_user is True

    async def test_update_question_clears_answer(self, session: AsyncSession):
        """Test explicit None clears a question answer."""
        config_create = schemas.UserQuestionSchema(
            id="question-clear-answer",
            question="Original question?",
            answer="Original answer.",
            is_active=True,
        )
        created = await _create_question_async(session, "user123", config_create)

        config_update = PartialUserQuestionSchema(
            id="question-clear-answer",
            answer=None,
        )
        updated = await _update_question_async(session, created, config_update)

        assert updated.answer is None

    async def test_delete_question(self, session: AsyncSession):
        """Test deleting a question config."""
        config_create = schemas.UserQuestionSchema(
            id="question-delete",
            question="Delete this question?",
        )
        created = await _create_question_async(session, "user123", config_create)

        await session.delete(created)
        await session.commit()

        retrieved = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            config_id="question-delete",
        )
        assert retrieved is None

    async def test_question_global_accessible(self, session: AsyncSession):
        """Test that global question configs are accessible to all users."""
        config_create = schemas.UserQuestionSchema(
            id="global-question",
            question="Should every user see this?",
        )
        created = await _create_question_async(session, None, config_create)

        retrieved_user1 = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            config_uuid=created.uuid,
        )
        retrieved_user2 = await methods.get_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user456", is_superuser=False
            ),
            config_uuid=created.uuid,
        )

        assert retrieved_user1 is not None
        assert retrieved_user2 is not None
        assert retrieved_user1.user_uuid is None
        assert retrieved_user2.user_uuid is None

    async def test_list_questions_includes_global(self, session: AsyncSession):
        """Test listing question configs includes global records."""
        await _create_question_async(
            session,
            "user123",
            schemas.UserQuestionSchema(id="user-question", question="User question?"),
        )
        await _create_question_async(
            session,
            None,
            schemas.UserQuestionSchema(id="global-list-question", question="Global question?"),
        )

        configs = await methods.list_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user123", is_superuser=False
            ),
            skip=0,
            limit=100,
        )
        ids = {config.id for config in configs}

        assert ids == {"user-question", "global-list-question"}

    async def test_count_questions_includes_global(self, session: AsyncSession):
        """Test counting question configs includes global records."""
        await _create_question_async(
            session,
            "user456",
            schemas.UserQuestionSchema(id="user456-question", question="Other user's question?"),
        )
        await _create_question_async(
            session,
            None,
            schemas.UserQuestionSchema(id="global-count-question", question="Global question?"),
        )

        count = await methods.count_user_scoped_async(
            session,
            models.UserQuestion,
            filters=UserScopedReadableFilterSet(
                models.UserQuestion.user_uuid, "user456", is_superuser=False
            ),
        )

        assert count == 2

    async def test_question_user_scoped_uniqueness(self, session: AsyncSession):
        """Test that question IDs are unique within user scope."""
        config1 = schemas.UserQuestionSchema(id="shared-question", question="First question?")
        await _create_question_async(session, "user1", config1)

        config2 = schemas.UserQuestionSchema(id="shared-question", question="Second question?")
        created = await _create_question_async(session, "user2", config2)
        assert created.user_uuid == "user2"

        config3 = schemas.UserQuestionSchema(id="shared-question", question="Duplicate?")
        with pytest.raises(Exception):  # SQLAlchemy integrity error. # noqa
            await _create_question_async(session, "user1", config3)

    async def test_user_question_model_has_required_fields(self, session: AsyncSession):
        """Test that UserQuestion model has all required field definitions."""
        import uuid as uuid_lib

        config = UserQuestion(
            uuid=str(uuid_lib.uuid4()),
            id="model-question",
            question="Does the model hold required fields?",
            answer="Yes.",
            is_active=True,
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "model-question"
        assert config.question == "Does the model hold required fields?"
        assert config.answer == "Yes."
        assert config.is_active is True
        assert config.user_uuid == "user123"

    async def test_user_question_model_field_defaults(self, session: AsyncSession):
        """Test that UserQuestion model has correct field defaults."""
        import uuid as uuid_lib

        config = UserQuestion(
            uuid=str(uuid_lib.uuid4()),
            id="model-question-defaults",
            question="Do defaults work?",
        )

        assert config.is_active is False
        assert config.is_to_user is False
        assert config.answer is None
        assert config.user_uuid is None

    async def test_user_question_composite_unique_index_prevents_duplicate(
        self, session: AsyncSession
    ):
        """Test that composite unique index (id, user_uuid) prevents duplicates."""
        import uuid as uuid_lib

        config1 = UserQuestion(
            uuid=str(uuid_lib.uuid4()),
            id="duplicate-question",
            question="First?",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        config2 = UserQuestion(
            uuid=str(uuid_lib.uuid4()),
            id="duplicate-question",
            question="Second?",
            user_uuid="user123",
        )
        session.add(config2)

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_question_to_schema_conversion(self, session: AsyncSession):
        """Test that to_schema() method correctly converts model to schema."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserQuestion(
            uuid=config_uuid,
            id="schema-question",
            question="Does schema conversion work?",
            answer="Schema conversion works.",
            is_active=True,
            is_to_user=True,
            user_uuid="user123",
            updated_user_uuid="user456",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserQuestionSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "schema-question"
        assert schema.question == "Does schema conversion work?"
        assert schema.answer == "Schema conversion works."
        assert schema.is_active is True
        assert schema.is_to_user is True
        assert schema.user_uuid == "user123"
        assert schema.updated_user_uuid == "user456"

    async def test_question_audit_fields_on_create_and_update(self, session: AsyncSession):
        """Test that question audit fields are set on create and update."""
        config_create = schemas.UserQuestionSchema(
            id="audit-question",
            question="Who changed this?",
        )
        created = await _create_question_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert created.updated_at is not None
        assert created.updated_user_uuid == "user123"

        config_update = schemas.UserQuestionSchema(
            id="audit-question",
            question="Who changed this now?",
            is_active=True,
        )
        updated = await _update_question_async(
            session, created, config_update, updated_user_uuid="user456"
        )

        assert updated.updated_at is not None
        assert updated.updated_user_uuid == "user456"


# ============================================================================
# Regression Tests for Agent Configs Models
# ============================================================================


class TestModelsRegressionUserEmbedding:
    """Regression tests for UserEmbedding model structure and database constraints."""

    async def test_user_embedding_model_has_required_fields(self, session: AsyncSession):
        """Test that UserEmbedding model has all required field definitions."""
        import uuid as uuid_lib

        config = UserEmbedding(
            uuid=str(uuid_lib.uuid4()),
            id="test-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            dimension=1024,
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "test-embedding"
        assert config.provider == "openai"
        assert config.model == "text-embedding-3-small"
        assert config.api_key == "test-key"
        assert config.dimension == 1024
        assert config.user_uuid == "user123"

    async def test_user_embedding_model_field_defaults(self, session: AsyncSession):
        """Test that UserEmbedding model has correct field defaults."""
        import uuid as uuid_lib

        config = UserEmbedding(
            uuid=str(uuid_lib.uuid4()),
            id="test-embedding",
            model="text-embedding-3-small",
            api_key="test-key",
        )

        assert config.provider == "openai"  # Default
        assert config.dimension == 1024  # Default
        assert config.description is None  # Default
        assert config.base_url is None  # Default
        assert config.user_uuid is None  # Default

    async def test_user_embedding_composite_unique_index_prevents_duplicate(
        self, session: AsyncSession
    ):
        """Test that composite unique index (id, user_uuid) prevents duplicates."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserEmbedding(
            uuid=config1_uuid,
            id="test-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Try to create another with same id and user_uuid - should fail
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserEmbedding(
            uuid=config2_uuid,
            id="test-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config2)

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_embedding_same_id_different_users_succeeds(self, session: AsyncSession):
        """Test that same id with different user_uuid succeeds."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserEmbedding(
            uuid=config1_uuid,
            id="shared-id",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Same id for different user should succeed
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserEmbedding(
            uuid=config2_uuid,
            id="shared-id",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid="user456",
        )
        session.add(config2)
        await session.commit()

        assert config2.user_uuid == "user456"

    async def test_user_embedding_global_config_allowed(self, session: AsyncSession):
        """Test that global configs (user_uuid=None) are allowed."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserEmbedding(
            uuid=config_uuid,
            id="global-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(config)
        await session.commit()

        assert config.user_uuid is None

    async def test_user_embedding_different_ids_same_global_succeeds(self, session: AsyncSession):
        """Test that different ids for global configs succeed."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserEmbedding(
            uuid=config1_uuid,
            id="global-embedding-1",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,
        )
        session.add(config1)
        await session.commit()

        # Create another global with different id - should succeed
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserEmbedding(
            uuid=config2_uuid,
            id="global-embedding-2",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,
        )
        session.add(config2)
        await session.commit()

        assert config1.user_uuid is None
        assert config2.user_uuid is None

    async def test_user_embedding_to_schema_conversion(self, session: AsyncSession):
        """Test that to_schema() method correctly converts model to schema."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserEmbedding(
            uuid=config_uuid,
            id="test-embedding",
            description="Test description",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            base_url="https://api.openai.com",
            dimension=1536,
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserEmbeddingSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "test-embedding"
        assert schema.description == "Test description"
        assert schema.provider == "openai"
        assert schema.model == "text-embedding-3-small"
        assert schema.api_key == "test-key"
        assert schema.base_url == "https://api.openai.com"
        assert schema.dimension == 1536
        assert schema.user_uuid == "user123"

    async def test_user_embedding_to_schema_with_none_values(self, session: AsyncSession):
        """Test to_schema() preserves None values."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserEmbedding(
            uuid=config_uuid,
            id="test-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            description=None,
            base_url=None,
            user_uuid=None,
        )

        schema = config.to_schema()

        assert schema.description is None
        assert schema.base_url is None
        assert schema.user_uuid is None


class TestModelsRegressionUserASR:
    """Regression tests for UserASR model structure and database constraints."""

    async def test_user_asr_model_has_required_fields(self, session: AsyncSession):
        import uuid as uuid_lib

        config = UserASR(
            uuid=str(uuid_lib.uuid4()),
            id="asr",
            model="qwen3-asr-flash",
            api_key="test-key",
            model_type="dashscope",
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "asr"
        assert config.model == "qwen3-asr-flash"
        assert config.api_key == "test-key"
        assert config.model_type == "dashscope"
        assert config.user_uuid == "user123"

    async def test_user_asr_model_field_defaults(self, session: AsyncSession):
        import uuid as uuid_lib

        config = UserASR(
            uuid=str(uuid_lib.uuid4()),
            id="asr",
            model="qwen3-asr-flash",
            api_key="test-key",
        )

        assert config.model_type == "dashscope"
        assert config.description is None
        assert config.base_url is None
        assert config.user_uuid is None

    async def test_user_asr_composite_unique_index_prevents_duplicate(self, session: AsyncSession):
        import uuid as uuid_lib

        config1 = UserASR(
            uuid=str(uuid_lib.uuid4()),
            id="asr",
            model="qwen3-asr-flash",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        session.add(
            UserASR(
                uuid=str(uuid_lib.uuid4()),
                id="asr",
                model="qwen3-asr-flash",
                api_key="test-key",
                user_uuid="user123",
            )
        )

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_asr_same_id_different_users_succeeds(self, session: AsyncSession):
        import uuid as uuid_lib

        session.add(
            UserASR(
                uuid=str(uuid_lib.uuid4()),
                id="asr",
                model="qwen3-asr-flash",
                api_key="test-key",
                user_uuid="user123",
            )
        )
        await session.commit()

        config2 = UserASR(
            uuid=str(uuid_lib.uuid4()),
            id="asr",
            model="qwen3-asr-flash",
            api_key="test-key",
            user_uuid="user456",
        )
        session.add(config2)
        await session.commit()

        assert config2.user_uuid == "user456"

    async def test_user_asr_to_schema_conversion(self, session: AsyncSession):
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserASR(
            uuid=config_uuid,
            id="asr",
            description="Default ASR",
            model="qwen3-asr-flash",
            api_key="test-key",
            base_url="https://dashscope.aliyuncs.com",
            model_type="dashscope",
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserASRSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "asr"
        assert schema.description == "Default ASR"
        assert schema.model == "qwen3-asr-flash"
        assert schema.api_key == "test-key"
        assert schema.base_url == "https://dashscope.aliyuncs.com"
        assert schema.model_type == "dashscope"
        assert schema.user_uuid == "user123"


class TestModelsRegressionUserLLM:
    """Regression tests for UserLLM model structure and database constraints."""

    async def test_user_llm_model_has_required_fields(self, session: AsyncSession):
        """Test that UserLLM model has all required field definitions."""
        import uuid as uuid_lib

        config = UserLLM(
            uuid=str(uuid_lib.uuid4()),
            id="test-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            temperature=0.7,
            max_tokens=2048,
            enable_thinking=True,
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "test-llm"
        assert config.provider == "openai"
        assert config.model == "gpt-4"
        assert config.api_key == "test-key"
        assert config.temperature == 0.7
        assert config.max_tokens == 2048
        assert config.enable_thinking is True
        assert config.user_uuid == "user123"

    async def test_user_llm_model_field_defaults(self, session: AsyncSession):
        """Test that UserLLM model has correct field defaults."""
        import uuid as uuid_lib

        config = UserLLM(
            uuid=str(uuid_lib.uuid4()),
            id="test-llm",
            model="gpt-4",
            api_key="test-key",
        )

        assert config.provider == "openai"  # Default
        assert config.temperature == 0.5  # Default
        assert config.max_tokens == 4096  # Default
        assert config.enable_thinking is None  # Default
        assert config.description is None  # Default
        assert config.base_url is None  # Default
        assert config.user_uuid is None  # Default

    async def test_user_llm_composite_unique_index_prevents_duplicate(self, session: AsyncSession):
        """Test that composite unique index (id, user_uuid) prevents duplicates."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserLLM(
            uuid=config1_uuid,
            id="test-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Try to create another with same id and user_uuid - should fail
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserLLM(
            uuid=config2_uuid,
            id="test-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config2)

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_llm_same_id_different_users_succeeds(self, session: AsyncSession):
        """Test that same id with different user_uuid succeeds."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserLLM(
            uuid=config1_uuid,
            id="shared-id",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Same id for different user should succeed
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserLLM(
            uuid=config2_uuid,
            id="shared-id",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid="user456",
        )
        session.add(config2)
        await session.commit()

        assert config2.user_uuid == "user456"

    async def test_user_llm_global_config_allowed(self, session: AsyncSession):
        """Test that global configs (user_uuid=None) are allowed."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserLLM(
            uuid=config_uuid,
            id="global-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid=None,  # Global config
        )
        session.add(config)
        await session.commit()

        assert config.user_uuid is None

    async def test_user_llm_to_schema_conversion(self, session: AsyncSession):
        """Test that to_schema() method correctly converts model to schema."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserLLM(
            uuid=config_uuid,
            id="test-llm",
            description="Test LLM",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            base_url="https://api.openai.com",
            temperature=0.8,
            max_tokens=2048,
            enable_thinking=True,
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserLLMSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "test-llm"
        assert schema.description == "Test LLM"
        assert schema.provider == "openai"
        assert schema.model == "gpt-4"
        assert schema.api_key == "test-key"
        assert schema.base_url == "https://api.openai.com"
        assert schema.temperature == 0.8
        assert schema.max_tokens == 2048
        assert schema.enable_thinking is True
        assert schema.user_uuid == "user123"

    async def test_user_llm_to_schema_with_none_values(self, session: AsyncSession):
        """Test to_schema() preserves None values."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserLLM(
            uuid=config_uuid,
            id="test-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            description=None,
            base_url=None,
            user_uuid=None,
        )

        schema = config.to_schema()

        assert schema.description is None
        assert schema.base_url is None
        assert schema.user_uuid is None


class TestModelsRegressionUserTool:
    """Regression tests for UserTool model structure and database constraints."""

    async def test_user_tool_model_has_required_fields(self, session: AsyncSession):
        """Test that UserTool model has all required field definitions."""
        import uuid as uuid_lib

        config = UserTool(
            uuid=str(uuid_lib.uuid4()),
            id="test-tool",
            transport=schemas.UserToolTransport.STDIO,
            command="python",
            args=["script.py"],
            env={"VAR": "value"},
            is_active=True,
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "test-tool"
        assert config.transport == schemas.UserToolTransport.STDIO
        assert config.command == "python"
        assert config.args == ["script.py"]
        assert config.env == {"VAR": "value"}
        assert config.is_active is True
        assert config.user_uuid == "user123"

    async def test_user_tool_model_field_defaults(self, session: AsyncSession):
        """Test that UserTool model has correct field defaults."""
        import uuid as uuid_lib

        config = UserTool(
            uuid=str(uuid_lib.uuid4()),
            id="test-tool",
            transport=schemas.UserToolTransport.STDIO,
        )

        assert config.is_active is True  # Default
        assert config.description is None  # Default
        assert config.command is None  # Default
        assert config.args is None  # Default
        assert config.env is None  # Default
        assert config.url is None  # Default
        assert config.user_uuid is None  # Default

    async def test_user_tool_composite_unique_index_prevents_duplicate(self, session: AsyncSession):
        """Test that composite unique index (id, user_uuid) prevents duplicates."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserTool(
            uuid=config1_uuid,
            id="test-tool",
            transport=schemas.UserToolTransport.STDIO,
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Try to create another with same id and user_uuid - should fail
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserTool(
            uuid=config2_uuid,
            id="test-tool",
            transport=schemas.UserToolTransport.STDIO,
            user_uuid="user123",
        )
        session.add(config2)

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_tool_json_fields_serialization(self, session: AsyncSession):
        """Test that JSON fields (args, env) are properly serialized."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserTool(
            uuid=config_uuid,
            id="test-tool",
            transport=schemas.UserToolTransport.STDIO,
            args=["arg1", "arg2"],
            env={"VAR1": "value1", "VAR2": "value2"},
            user_uuid="user123",
        )
        session.add(config)
        await session.commit()

        # Retrieve and verify
        retrieved = await session.get(UserTool, config_uuid)
        assert retrieved.args == ["arg1", "arg2"]
        assert retrieved.env == {"VAR1": "value1", "VAR2": "value2"}

    async def test_user_tool_to_schema_conversion(self, session: AsyncSession):
        """Test that to_schema() method correctly converts model to schema."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserTool(
            uuid=config_uuid,
            id="test-tool",
            description="Test tool",
            transport=schemas.UserToolTransport.STDIO,
            command="python",
            args=["script.py"],
            env={"VAR": "value"},
            url="http://localhost:8000",
            is_active=True,
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserToolSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "test-tool"
        assert schema.description == "Test tool"
        assert schema.transport == schemas.UserToolTransport.STDIO
        assert schema.command == "python"
        assert schema.args == ["script.py"]
        assert schema.env == {"VAR": "value"}
        assert schema.url == "http://localhost:8000"
        assert schema.is_active is True
        assert schema.user_uuid == "user123"

    async def test_user_tool_json_serialization_round_trip(self, session: AsyncSession):
        """Test that JSON fields can be stored and retrieved correctly."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserTool(
            uuid=config_uuid,
            id="test-tool",
            description="Test tool",
            transport=schemas.UserToolTransport.STDIO,
            command="python",
            args=["arg1", "arg2"],
            env={"VAR1": "val1"},
            user_uuid="user123",
        )

        schema = config.to_schema()

        # Verify all JSON fields are preserved
        assert schema.args == ["arg1", "arg2"]
        assert schema.env == {"VAR1": "val1"}

    async def test_user_tool_model_has_functions_field(self, session: AsyncSession):
        """Test that UserTool model has a functions field with correct type and default."""
        import uuid as uuid_lib

        config = UserTool(
            uuid=str(uuid_lib.uuid4()),
            id="test-tool-fn",
            transport=schemas.UserToolTransport.STDIO,
        )

        assert hasattr(config, "functions")
        assert config.functions is None  # Default is None

    async def test_user_tool_functions_json_serialization(self, session: AsyncSession):
        """Test that functions field is properly stored and retrieved via DB."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserTool(
            uuid=config_uuid,
            id="test-tool-fn-db",
            transport=schemas.UserToolTransport.STDIO,
            functions=["read_file", "write_file"],
            user_uuid="user123",
        )
        session.add(config)
        await session.commit()

        retrieved = await session.get(UserTool, config_uuid)
        assert retrieved.functions == ["read_file", "write_file"]

    async def test_user_tool_transport_function_enum(self, session: AsyncSession):
        """Test that UserToolTransport.FUNCTION enum value equals 'function'."""
        assert schemas.UserToolTransport.FUNCTION == "function"

    async def test_user_tool_to_schema_includes_functions(self, session: AsyncSession):
        """Test that to_schema() passes functions field through."""
        import uuid as uuid_lib

        config = UserTool(
            uuid=str(uuid_lib.uuid4()),
            id="test-tool-schema-fn",
            description="Builtin function tool",
            transport=schemas.UserToolTransport.FUNCTION,
            functions=["my_fn", "other_fn"],
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserToolSchema)
        assert schema.functions == ["my_fn", "other_fn"]
        assert schema.transport == schemas.UserToolTransport.FUNCTION


class TestModelsRegressionUserAgent:
    """Regression tests for UserAgent model structure and database constraints."""

    async def test_user_agent_model_has_required_fields(self, session: AsyncSession):
        """Test that UserAgent model has all required field definitions."""
        import uuid as uuid_lib

        config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="test-agent",
            model_id="llm-1",
            tools_ids=["tool1", "tool2"],
            system_prompt="You are helpful",
            response_format={"type": "object"},
            user_uuid="user123",
        )

        assert config.uuid is not None
        assert config.id == "test-agent"
        assert config.model_id == "llm-1"
        assert config.tools_ids == ["tool1", "tool2"]
        assert config.system_prompt == "You are helpful"
        assert config.response_format == {"type": "object"}
        assert config.user_uuid == "user123"

    async def test_user_agent_model_field_defaults(self, session: AsyncSession):
        """Test that UserAgent model has correct field defaults."""
        import uuid as uuid_lib

        config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="test-agent",
            model_id="llm-1",
        )

        assert config.description is None  # Default
        assert config.tools_ids is None  # Default
        assert config.system_prompt is None  # Default
        assert config.response_format is None  # Default
        assert config.user_uuid is None  # Default

    async def test_user_agent_composite_unique_index_prevents_duplicate(
        self, session: AsyncSession
    ):
        """Test that composite unique index (id, user_uuid) prevents duplicates."""
        import uuid as uuid_lib

        config1_uuid = str(uuid_lib.uuid4())
        config1 = UserAgent(
            uuid=config1_uuid,
            id="test-agent",
            model_id="llm-1",
            user_uuid="user123",
        )
        session.add(config1)
        await session.commit()

        # Try to create another with same id and user_uuid - should fail
        config2_uuid = str(uuid_lib.uuid4())
        config2 = UserAgent(
            uuid=config2_uuid,
            id="test-agent",
            model_id="llm-1",
            user_uuid="user123",
        )
        session.add(config2)

        with pytest.raises(IntegrityError, match=_UNIQUE_VIOLATION):
            await session.commit()

    async def test_user_agent_json_fields_serialization(self, session: AsyncSession):
        """Test that JSON fields (tools_ids, response_format) are properly serialized."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        response_format = {"type": "object", "properties": {"answer": {"type": "string"}}}
        config = UserAgent(
            uuid=config_uuid,
            id="test-agent",
            model_id="llm-1",
            tools_ids=["tool1", "tool2"],
            response_format=response_format,
            user_uuid="user123",
        )
        session.add(config)
        await session.commit()

        # Retrieve and verify
        retrieved = await session.get(UserAgent, config_uuid)
        assert retrieved.tools_ids == ["tool1", "tool2"]
        assert retrieved.response_format == response_format

    async def test_user_agent_to_schema_conversion(self, session: AsyncSession):
        """Test that to_schema() method correctly converts model to schema."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        response_format = {"type": "object", "properties": {"answer": {"type": "string"}}}
        config = UserAgent(
            uuid=config_uuid,
            id="test-agent",
            description="Test agent",
            model_id="llm-1",
            tools_ids=["tool1", "tool2"],
            system_prompt="You are helpful",
            response_format=response_format,
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserAgentSchema)
        assert schema.uuid == config_uuid
        assert schema.id == "test-agent"
        assert schema.description == "Test agent"
        assert schema.model_id == "llm-1"
        assert schema.tool_ids == ["tool1", "tool2"]  # Note: schema uses tool_ids
        assert schema.system_prompt == "You are helpful"
        assert schema.response_format == response_format
        assert schema.user_uuid == "user123"

    async def test_user_agent_to_schema_with_none_json_values(self, session: AsyncSession):
        """Test to_schema() preserves None values in JSON fields."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        config = UserAgent(
            uuid=config_uuid,
            id="test-agent",
            model_id="llm-1",
            tools_ids=None,
            response_format=None,
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert schema.tool_ids is None
        assert schema.response_format is None

    async def test_user_agent_skill_ids_field_exists(self, session: AsyncSession):
        """Test that UserAgent model has skill_ids field."""
        import uuid as uuid_lib

        config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="test-agent",
            model_id="llm-1",
            skill_ids=["skill1", "skill2"],
            user_uuid="user123",
        )

        assert config.skill_ids == ["skill1", "skill2"]

    async def test_user_agent_skill_ids_default_is_none(self, session: AsyncSession):
        """Test that skill_ids defaults to None."""
        import uuid as uuid_lib

        config = UserAgent(
            uuid=str(uuid_lib.uuid4()),
            id="test-agent",
            model_id="llm-1",
        )

        assert config.skill_ids is None

    async def test_user_agent_skill_ids_json_serialization(self, session: AsyncSession):
        """Test that skill_ids JSON field is properly stored and retrieved."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        skill_ids = ["skill1", "skill2", "skill3"]
        config = UserAgent(
            uuid=config_uuid,
            id="test-agent",
            model_id="llm-1",
            skill_ids=skill_ids,
            user_uuid="user123",
        )
        session.add(config)
        await session.commit()

        # Retrieve and verify
        retrieved = await session.get(UserAgent, config_uuid)
        assert retrieved.skill_ids == skill_ids

    async def test_user_agent_to_schema_includes_skill_ids(self, session: AsyncSession):
        """Test that to_schema() method converts skill_ids correctly."""
        import uuid as uuid_lib

        config_uuid = str(uuid_lib.uuid4())
        skill_ids = ["skill1", "skill2"]
        config = UserAgent(
            uuid=config_uuid,
            id="test-agent",
            description="Test agent",
            model_id="llm-1",
            tools_ids=["tool1"],
            skill_ids=skill_ids,
            system_prompt="You are helpful",
            user_uuid="user123",
        )

        schema = config.to_schema()

        assert isinstance(schema, schemas.UserAgentSchema)
        assert schema.skill_ids == skill_ids
        assert schema.tool_ids == ["tool1"]


class TestModelsRegressionGlobalUserConfigs:
    """Regression tests for global vs user-specific config patterns."""

    async def test_global_and_user_specific_embeddings_coexist(self, session: AsyncSession):
        """Test that global and user-specific embedding configs coexist with same id."""
        import uuid as uuid_lib

        global_config_uuid = str(uuid_lib.uuid4())
        global_config = UserEmbedding(
            uuid=global_config_uuid,
            id="shared-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid=None,  # Global
        )
        session.add(global_config)

        user_config_uuid = str(uuid_lib.uuid4())
        user_config = UserEmbedding(
            uuid=user_config_uuid,
            id="shared-embedding",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
            user_uuid="user123",  # User-specific
        )
        session.add(user_config)
        await session.commit()

        # Verify both exist
        retrieved_global = await session.get(UserEmbedding, global_config_uuid)
        retrieved_user = await session.get(UserEmbedding, user_config_uuid)

        assert retrieved_global.user_uuid is None
        assert retrieved_user.user_uuid == "user123"

    async def test_global_and_user_specific_llms_coexist(self, session: AsyncSession):
        """Test that global and user-specific LLM configs coexist with same id."""
        import uuid as uuid_lib

        global_config_uuid = str(uuid_lib.uuid4())
        global_config = UserLLM(
            uuid=global_config_uuid,
            id="shared-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid=None,  # Global
        )
        session.add(global_config)

        user_config_uuid = str(uuid_lib.uuid4())
        user_config = UserLLM(
            uuid=user_config_uuid,
            id="shared-llm",
            provider="openai",
            model="gpt-4",
            api_key="test-key",
            user_uuid="user123",  # User-specific
        )
        session.add(user_config)
        await session.commit()

        # Verify both exist
        retrieved_global = await session.get(UserLLM, global_config_uuid)
        retrieved_user = await session.get(UserLLM, user_config_uuid)

        assert retrieved_global.user_uuid is None
        assert retrieved_user.user_uuid == "user123"

    async def test_global_and_user_specific_tools_coexist(self, session: AsyncSession):
        """Test that global and user-specific tool configs coexist with same id."""
        import uuid as uuid_lib

        global_config_uuid = str(uuid_lib.uuid4())
        global_config = UserTool(
            uuid=global_config_uuid,
            id="shared-tool",
            transport=schemas.UserToolTransport.STDIO,
            user_uuid=None,  # Global
        )
        session.add(global_config)

        user_config_uuid = str(uuid_lib.uuid4())
        user_config = UserTool(
            uuid=user_config_uuid,
            id="shared-tool",
            transport=schemas.UserToolTransport.STDIO,
            user_uuid="user123",  # User-specific
        )
        session.add(user_config)
        await session.commit()

        # Verify both exist
        retrieved_global = await session.get(UserTool, global_config_uuid)
        retrieved_user = await session.get(UserTool, user_config_uuid)

        assert retrieved_global.user_uuid is None
        assert retrieved_user.user_uuid == "user123"


class TestAuditFieldsRegression:
    """Regression tests for updated_at and updated_user_uuid fields on all config models."""

    async def test_embedding_updated_at_set_on_create(self, session: AsyncSession):
        """Test that updated_at is set when creating an embedding config."""
        from datetime import datetime, timezone

        config_create = EmbeddingConfig(
            id="audit-emb-1",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        before = datetime.now(timezone.utc)
        config = await methods.create_embedding_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )
        after = datetime.now(timezone.utc)

        assert config.updated_at is not None
        assert config.updated_user_uuid == "user123"
        assert before <= config.updated_at.replace(tzinfo=timezone.utc) <= after

    async def test_embedding_updated_at_changes_on_update(self, session: AsyncSession):
        """Test that updated_at changes after updating an embedding config."""
        import asyncio

        config_create = EmbeddingConfig(
            id="audit-emb-2",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        config = await methods.create_embedding_config_async(session, "user123", config_create)
        original_updated_at = config.updated_at

        await asyncio.sleep(0.01)  # ensure time advances

        config_update = EmbeddingConfig(
            id="audit-emb-2",
            provider="openai",
            model="text-embedding-3-large",
            api_key="test-key",
        )
        updated = await methods.update_embedding_config_async(
            session, config, config_update, updated_user_uuid="user456"
        )

        assert updated.updated_user_uuid == "user456"
        assert updated.updated_at >= original_updated_at

    async def test_llm_audit_fields_on_create(self, session: AsyncSession):
        """Test that updated_at and updated_user_uuid are set when creating an LLM config."""
        config_create = ModelConfig(
            id="audit-llm-1",
            provider="openai",
            model="gpt-4o",
            api_key="test-key",
        )
        config = await methods.create_llm_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert config.updated_at is not None
        assert config.updated_user_uuid == "user123"

    async def test_llm_updated_user_uuid_changes_on_update(self, session: AsyncSession):
        """Test that updated_user_uuid reflects the updating user for LLM config."""
        config_create = ModelConfig(
            id="audit-llm-2",
            provider="openai",
            model="gpt-4o",
            api_key="test-key",
        )
        config = await methods.create_llm_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        config_update = ModelConfig(
            id="audit-llm-2",
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
        )
        updated = await methods.update_llm_config_async(
            session, config, config_update, updated_user_uuid="admin"
        )

        assert updated.updated_user_uuid == "admin"

    async def test_agent_audit_fields_on_create(self, session: AsyncSession):
        """Test that updated_at and updated_user_uuid are set when creating an agent config."""
        config_create = AgentConfig(
            id="audit-agent-1",
            model_id="gpt-4o",
        )
        config = await methods.create_agent_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert config.updated_at is not None
        assert config.updated_user_uuid == "user123"

    async def test_agent_updated_user_uuid_changes_on_update(self, session: AsyncSession):
        """Test that updated_user_uuid reflects the updating user for agent config."""
        config_create = AgentConfig(
            id="audit-agent-2",
            model_id="gpt-4o",
        )
        config = await methods.create_agent_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )
        updated = await methods.update_agent_config_async(
            session,
            config,
            AgentConfig(id="audit-agent-2", model_id="gpt-4o-mini"),
            updated_user_uuid="superuser",
        )

        assert updated.updated_user_uuid == "superuser"

    async def test_audit_fields_schema_includes_updated_at(self, session: AsyncSession):
        """Test that to_schema() includes updated_at and updated_user_uuid."""
        config_create = EmbeddingConfig(
            id="audit-schema-1",
            provider="openai",
            model="text-embedding-3-small",
            api_key="test-key",
        )
        config = await methods.create_embedding_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )
        schema = config.to_schema()

        assert schema.updated_at is not None
        assert schema.updated_user_uuid == "user123"

    async def test_tool_audit_fields_on_create(self, session: AsyncSession):
        """Test that updated_at and updated_user_uuid are set when creating a tool config."""
        from fivccliche.modules.agent_configs import schemas as agent_schemas

        config_create = agent_schemas.UserToolSchema(
            id="audit-tool-1",
            description="Test tool",
            transport=agent_schemas.UserToolTransport.STDIO,
            command="echo",
        )
        config = await methods.create_tool_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert config.updated_at is not None
        assert config.updated_user_uuid == "user123"

    async def test_skill_audit_fields_on_create(self, session: AsyncSession):
        """Test that updated_at and updated_user_uuid are set when creating a skill config."""
        from fivccliche.modules.agent_configs import schemas as agent_schemas

        config_create = agent_schemas.UserSkillSchema(
            id="audit-skill-1",
            description="Test skill",
        )
        config = await methods.create_skill_config_async(
            session, "user123", config_create, updated_user_uuid="user123"
        )

        assert config.updated_at is not None
        assert config.updated_user_uuid == "user123"
        """Test that global and user-specific agent configs coexist with same id."""
        import uuid as uuid_lib

        global_config_uuid = str(uuid_lib.uuid4())
        global_config = UserAgent(
            uuid=global_config_uuid,
            id="shared-agent",
            model_id="llm-1",
            user_uuid=None,  # Global
        )
        session.add(global_config)

        user_config_uuid = str(uuid_lib.uuid4())
        user_config = UserAgent(
            uuid=user_config_uuid,
            id="shared-agent",
            model_id="llm-1",
            user_uuid="user123",  # User-specific
        )
        session.add(user_config)
        await session.commit()

        # Verify both exist
        retrieved_global = await session.get(UserAgent, global_config_uuid)
        retrieved_user = await session.get(UserAgent, user_config_uuid)

        assert retrieved_global.user_uuid is None
        assert retrieved_user.user_uuid == "user123"


@pytest.mark.asyncio
async def test_voice_provider_visibility_after_migration(session: AsyncSession):
    from fivccliche.modules.agent_configs.models import UserASR, UserTTS
    from fivccliche.utils import deps

    for model in (UserASR, UserTTS):
        for config_id, owner in (("own", "user1"), ("global", None), ("other", "user2")):
            session.add(
                model(
                    id=config_id,
                    user_uuid=owner,
                    model="voice-" + config_id,
                    api_key="fixture-only",
                    model_type="dashscope_realtime",
                )
            )
    await session.commit()
    provider = await deps.get_config_provider_async()
    for config_id, visible in (
        ("own", True),
        ("global", True),
        ("other", False),
        ("missing", False),
    ):
        result = await provider.get_voice_settings_async(
            session, "user1", is_superuser=False, asr_id=config_id, tts_id=config_id
        )
        if visible:
            assert all(
                config is not None
                and config.id == config_id
                and config.model == "voice-" + config_id
                for config in result
            )
        else:
            assert result == (None, None)
