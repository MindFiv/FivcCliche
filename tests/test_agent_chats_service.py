"""Unit tests for agent_chats service layer."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pytest
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from fivccliche.modules.agent_chats import utils as methods
from fivccliche.modules.agent_chats.models import UserChat, UserChatMessage
from fivccliche.modules.agent_chats.filters import ChatFilterSet

if TYPE_CHECKING:
    from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl


@pytest.fixture(autouse=True)
async def patch_db_session_context(database_url: str):
    """Open a loop-local session so sync wrappers (asyncio.run) work under asyncpg."""
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.pool import NullPool

    @asynccontextmanager
    async def override_ctx(*_args, **_kwargs):
        engine = create_async_engine(database_url, poolclass=NullPool)
        db_session = AsyncSession(engine, expire_on_commit=False)
        try:
            yield db_session
        finally:
            await db_session.close()
            await engine.dispose()

    with patch(
        "fivccliche.modules.agent_chats.services.get_db_session_context_async",
        override_ctx,
    ):
        yield


@pytest.fixture
async def test_user(session: AsyncSession):
    """Create a test user."""
    from fivccliche.modules.users import utils as user_methods

    user = await user_methods.create_user_async(
        session,
        username="testuser",
        email="test@example.com",
        password="password123",
    )
    await session.commit()
    await session.refresh(user)
    return user


@pytest.fixture
async def test_chat(session: AsyncSession, test_user):
    """Create a test chat."""
    chat = UserChat(
        user_uuid=test_user.uuid,
        agent_id="test_agent",
        description="Test chat",
    )
    session.add(chat)
    await session.commit()
    await session.refresh(chat)
    return chat


class TestChatMethods:
    """Test cases for chat service methods."""

    async def test_get_chat_async(self, session: AsyncSession, test_chat: UserChat):
        """Test getting a chat by UUID."""
        chat = await methods.get_chat_async(
            session, test_chat.uuid, filters=ChatFilterSet(test_chat.user_uuid, is_superuser=False)
        )
        assert chat is not None
        assert chat.uuid == test_chat.uuid
        assert chat.agent_id == "test_agent"

    async def test_get_chat_async_not_found(self, session: AsyncSession, test_user):
        """Test getting a non-existent chat."""
        chat = await methods.get_chat_async(
            session, "nonexistent", filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert chat is None

    async def test_get_chat_async_wrong_user(self, session: AsyncSession, test_chat: UserChat):
        """Test getting a chat with wrong user UUID."""
        chat = await methods.get_chat_async(
            session, test_chat.uuid, filters=ChatFilterSet("wrong_user_uuid", is_superuser=False)
        )
        assert chat is None

    async def test_list_chats_async(self, session: AsyncSession, test_user, test_chat: UserChat):
        """Test listing chats for a user."""
        chats = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert len(chats) == 1
        assert chats[0].uuid == test_chat.uuid

    async def test_list_chats_async_defaults_to_updated_at_desc(
        self, session: AsyncSession, test_user
    ):
        """Default list order is newest updated_at first, not created_at."""
        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        oldest_updated = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_oldest_updated",
            created_at=base_time + timedelta(minutes=10),
            updated_at=base_time,
        )
        newest_updated = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_newest_updated",
            created_at=base_time,
            updated_at=base_time + timedelta(minutes=10),
        )
        middle_updated = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_middle_updated",
            created_at=base_time + timedelta(minutes=5),
            updated_at=base_time + timedelta(minutes=5),
        )
        session.add_all([oldest_updated, newest_updated, middle_updated])
        await session.commit()

        chats = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )

        assert [chat.uuid for chat in chats] == [
            newest_updated.uuid,
            middle_updated.uuid,
            oldest_updated.uuid,
        ]

    async def test_list_chats_async_order_by_created_at_desc(
        self, session: AsyncSession, test_user
    ):
        from fivccliche.modules.agent_chats import schemas as chat_schemas

        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        oldest_created = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_oldest_created",
            created_at=base_time,
            updated_at=base_time + timedelta(minutes=10),
        )
        newest_created = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_newest_created",
            created_at=base_time + timedelta(minutes=10),
            updated_at=base_time,
        )
        session.add_all([oldest_created, newest_created])
        await session.commit()

        chats = await methods.list_chats_async(
            session,
            filters=ChatFilterSet(test_user.uuid, is_superuser=False),
            order_by=chat_schemas.ChatOrderBy.created_at,
            order_dir=chat_schemas.ChatOrderDir.desc,
        )

        assert [chat.uuid for chat in chats] == [newest_created.uuid, oldest_created.uuid]

    async def test_list_chats_async_order_by_updated_at_asc(self, session: AsyncSession, test_user):
        from fivccliche.modules.agent_chats import schemas as chat_schemas

        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        older = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_older",
            created_at=base_time,
            updated_at=base_time,
        )
        newer = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_newer",
            created_at=base_time,
            updated_at=base_time + timedelta(minutes=5),
        )
        session.add_all([older, newer])
        await session.commit()

        chats = await methods.list_chats_async(
            session,
            filters=ChatFilterSet(test_user.uuid, is_superuser=False),
            order_by=chat_schemas.ChatOrderBy.updated_at,
            order_dir=chat_schemas.ChatOrderDir.asc,
        )

        assert [chat.uuid for chat in chats] == [older.uuid, newer.uuid]

    async def test_list_chats_async_order_by_agent_id_asc(self, session: AsyncSession, test_user):
        from fivccliche.modules.agent_chats import schemas as chat_schemas

        base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        zeta = UserChat(
            user_uuid=test_user.uuid,
            agent_id="zeta",
            created_at=base_time,
            updated_at=base_time,
        )
        alpha = UserChat(
            user_uuid=test_user.uuid,
            agent_id="alpha",
            created_at=base_time,
            updated_at=base_time,
        )
        session.add_all([zeta, alpha])
        await session.commit()

        chats = await methods.list_chats_async(
            session,
            filters=ChatFilterSet(test_user.uuid, is_superuser=False),
            order_by=chat_schemas.ChatOrderBy.agent_id,
            order_dir=chat_schemas.ChatOrderDir.asc,
        )

        assert [chat.agent_id for chat in chats] == ["alpha", "zeta"]

    async def test_list_chats_async_empty(self, session: AsyncSession, test_user):
        """Test listing chats when none exist."""
        chats = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert len(chats) == 0

    async def test_list_chats_async_multiple_users(self, session: AsyncSession, test_user):
        """Test that chats are isolated per user."""
        from fivccliche.modules.users import utils as user_methods

        # Create another user
        user2 = await user_methods.create_user_async(
            session,
            username="testuser2",
            email="test2@example.com",
            password="password123",
        )
        await session.commit()

        # Create chats for both users
        chat1 = UserChat(user_uuid=test_user.uuid, agent_id="agent1")
        chat2 = UserChat(user_uuid=user2.uuid, agent_id="agent2")
        session.add(chat1)
        session.add(chat2)
        await session.commit()

        # List chats for user1
        chats1 = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert len(chats1) == 1
        assert chats1[0].user_uuid == test_user.uuid

        # List chats for user2
        chats2 = await methods.list_chats_async(
            session, filters=ChatFilterSet(user2.uuid, is_superuser=False)
        )
        assert len(chats2) == 1
        assert chats2[0].user_uuid == user2.uuid

    async def test_list_chats_async_pagination(self, session: AsyncSession, test_user):
        """Test listing chats with pagination."""
        # Create multiple chats
        for i in range(5):
            chat = UserChat(
                user_uuid=test_user.uuid,
                agent_id=f"agent_{i}",
                description=f"Chat {i}",
            )
            session.add(chat)
        await session.commit()

        # Test pagination
        chats = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False), skip=0, limit=2
        )
        assert len(chats) == 2

        chats = await methods.list_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False), skip=2, limit=2
        )
        assert len(chats) == 2

    async def test_count_chats_async(self, session: AsyncSession, test_user):
        """Test counting chats for a user."""
        # Create multiple chats
        for i in range(3):
            chat = UserChat(
                user_uuid=test_user.uuid,
                agent_id=f"agent_{i}",
            )
            session.add(chat)
        await session.commit()

        count = await methods.count_chats_async(
            session, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert count == 3

    async def test_list_chats_async_filters_by_context_profile_uuid(
        self, session: AsyncSession, test_user
    ):
        """Test listing chats by a top-level context value."""
        matching_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-1"},
        )
        other_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-2"},
        )
        no_context_chat = UserChat(user_uuid=test_user.uuid, agent_id="agent_1")
        session.add_all([matching_chat, other_chat, no_context_chat])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(context={"profile_uuid": "profile-1"})
        chats = await methods.list_chats_async(
            session,
            filters=filters,
        )

        assert [chat.uuid for chat in chats] == [matching_chat.uuid]

    async def test_count_chats_async_filters_by_context_profile_uuid(
        self, session: AsyncSession, test_user
    ):
        """Test counting chats with a top-level context value filter."""
        session.add_all(
            [
                UserChat(
                    user_uuid=test_user.uuid,
                    agent_id="agent_1",
                    context={"profile_uuid": "profile-1"},
                ),
                UserChat(
                    user_uuid=test_user.uuid,
                    agent_id="agent_1",
                    context={"profile_uuid": "profile-2"},
                ),
                UserChat(user_uuid=test_user.uuid, agent_id="agent_1"),
            ]
        )
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(context={"profile_uuid": "profile-1"})
        count = await methods.count_chats_async(
            session,
            filters=filters,
        )

        assert count == 1

    async def test_list_and_count_chats_async_filters_by_description_contains(
        self, session: AsyncSession, test_user
    ):
        """description_contains is a case-insensitive literal substring match."""
        matching = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            description="Meeting 100_percent, 50% discount",
        )
        wildcard_match = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            description="Meeting 100xpercent and 50 percent discount",
        )
        no_match = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            description="Other conversation",
        )
        no_description = UserChat(user_uuid=test_user.uuid, agent_id="agent")
        session.add_all([matching, wildcard_match, no_match, no_description])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(description_contains="meeting 100_p")
        chats = await methods.list_chats_async(session, filters=filters)
        assert [chat.uuid for chat in chats] == [matching.uuid]
        assert await methods.count_chats_async(session, filters=filters) == 1

        filters.parse(description_contains="")
        assert len(await methods.list_chats_async(session, filters=filters)) == 4
        assert await methods.count_chats_async(session, filters=filters) == 4

    async def test_list_chats_async_combines_agent_and_context_filters(
        self, session: AsyncSession, test_user
    ):
        """Test combining agent_id and context filters."""
        matching_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-1"},
        )
        wrong_agent_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_2",
            context={"profile_uuid": "profile-1"},
        )
        session.add_all([matching_chat, wrong_agent_chat])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(
            agent_id="agent_1",
            context={"profile_uuid": "profile-1"},
        )
        chats = await methods.list_chats_async(
            session,
            filters=filters,
        )

        assert [chat.uuid for chat in chats] == [matching_chat.uuid]

    async def test_list_chats_async_requires_all_context_filters(
        self, session: AsyncSession, test_user
    ):
        """Test multiple context filters are combined with AND."""
        matching_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-1", "project_uuid": "project-1"},
        )
        partial_match_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-1", "project_uuid": "project-2"},
        )
        missing_key_chat = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent_1",
            context={"profile_uuid": "profile-1"},
        )
        session.add_all([matching_chat, partial_match_chat, missing_key_chat])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(
            context={
                "profile_uuid": "profile-1",
                "project_uuid": "project-1",
            }
        )
        chats = await methods.list_chats_async(
            session,
            filters=filters,
        )

        assert [chat.uuid for chat in chats] == [matching_chat.uuid]

    async def test_delete_chat_async(self, session: AsyncSession, test_chat: UserChat):
        """Test deleting a chat."""
        await session.delete(test_chat)
        await session.commit()
        chat = await methods.get_chat_async(
            session, test_chat.uuid, filters=ChatFilterSet(test_chat.user_uuid, is_superuser=False)
        )
        assert chat is None

    async def test_create_chat_with_context_async(self, session: AsyncSession, test_user):
        """Test creating a chat with context data."""
        context = {"session_type": "debug", "environment": "test"}
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
            description="Test chat with context",
            context=context,
        )
        assert chat is not None
        assert chat.context == context
        assert chat.context["session_type"] == "debug"

    async def test_create_chat_without_context_async(self, session: AsyncSession, test_user):
        """Test creating a chat without context (defaults to None)."""
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
            description="Test chat without context",
        )
        assert chat is not None
        assert chat.context is None

    async def test_create_chat_async_sets_updated_at_equal_to_created_at(
        self, session: AsyncSession, test_user
    ):
        """Create sets updated_at to the same instant as created_at."""
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
        )
        await session.commit()
        await session.refresh(chat)

        assert chat.updated_at is not None
        assert chat.created_at is not None
        assert chat.updated_at == chat.created_at

    async def test_get_chat_returns_context(self, session: AsyncSession, test_user):
        """Test that get_chat returns the context field."""
        context = {"key": "value", "number": 123}
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
            context=context,
        )
        retrieved = await methods.get_chat_async(
            session, chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert retrieved is not None
        assert retrieved.context == context

    async def test_chat_to_schema_includes_context(self, session: AsyncSession, test_user):
        """Test that to_schema() includes context field."""
        context = {"test": "data"}
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
            context=context,
        )
        schema = chat.to_schema()
        assert schema.context == context

    async def test_chat_to_schema_with_none_context(self, session: AsyncSession, test_user):
        """Test that to_schema() handles None context correctly."""
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
        )
        schema = chat.to_schema()
        assert schema.context is None

    async def test_chat_to_schema_includes_updated_at(self, session: AsyncSession, test_user):
        """to_schema exposes updated_at."""
        chat = await methods.create_chat_async(
            session,
            user_uuid=test_user.uuid,
            agent_id="test_agent",
        )
        schema = chat.to_schema()
        assert schema.updated_at == chat.updated_at
        assert schema.started_at == chat.created_at

    async def test_list_chats_async_filters_by_created_at_range(
        self, session: AsyncSession, test_user
    ):
        """created_at_from/to are inclusive bounds on UserChat.created_at."""
        base = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
        early = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=base - timedelta(days=2),
            updated_at=base - timedelta(days=2),
        )
        boundary = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=base,
            updated_at=base,
        )
        late = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=base + timedelta(days=2),
            updated_at=base + timedelta(days=2),
        )
        session.add_all([early, boundary, late])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(created_at_from=base, created_at_to=base)
        chats = await methods.list_chats_async(session, filters=filters)
        assert [chat.uuid for chat in chats] == [boundary.uuid]

        count_filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        count_filters.parse(created_at_from=base, created_at_to=base)
        assert await methods.count_chats_async(session, filters=count_filters) == 1

    async def test_list_chats_async_filters_by_updated_at_range(
        self, session: AsyncSession, test_user
    ):
        """updated_at_from/to are inclusive bounds on UserChat.updated_at."""
        created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        base = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)
        early = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created,
            updated_at=base - timedelta(days=2),
        )
        boundary = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created,
            updated_at=base,
        )
        late = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created,
            updated_at=base + timedelta(days=2),
        )
        session.add_all([early, boundary, late])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(updated_at_from=base, updated_at_to=base)
        chats = await methods.list_chats_async(session, filters=filters)
        assert [chat.uuid for chat in chats] == [boundary.uuid]

    async def test_list_chats_async_combines_created_and_updated_at_filters(
        self, session: AsyncSession, test_user
    ):
        """created_at and updated_at range filters combine with AND."""
        created_base = datetime(2026, 1, 10, tzinfo=timezone.utc)
        updated_base = datetime(2026, 1, 20, tzinfo=timezone.utc)
        matching = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created_base,
            updated_at=updated_base,
        )
        wrong_created = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created_base - timedelta(days=5),
            updated_at=updated_base,
        )
        wrong_updated = UserChat(
            user_uuid=test_user.uuid,
            agent_id="agent",
            created_at=created_base,
            updated_at=updated_base + timedelta(days=5),
        )
        session.add_all([matching, wrong_created, wrong_updated])
        await session.commit()

        filters = ChatFilterSet(test_user.uuid, is_superuser=False)
        filters.parse(
            created_at_from=created_base,
            created_at_to=created_base,
            updated_at_from=updated_base,
            updated_at_to=updated_base,
        )
        chats = await methods.list_chats_async(session, filters=filters)
        assert [chat.uuid for chat in chats] == [matching.uuid]


class TestChatMessageMethods:
    """Test cases for chat message service methods."""

    async def test_list_chat_messages_async(self, session: AsyncSession, test_chat: UserChat):
        """Test listing messages for a chat."""
        # Create messages
        for i in range(3):
            message = UserChatMessage(
                chat_uuid=test_chat.uuid,
                status="completed",
                query={"text": f"Query {i}"},
            )
            session.add(message)
        await session.commit()

        messages = await methods.list_chat_messages_async(session, test_chat.uuid)
        assert len(messages) == 3

    async def test_list_chat_messages_async_pagination(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test listing messages with pagination."""
        # Create messages
        for _ in range(5):
            message = UserChatMessage(
                chat_uuid=test_chat.uuid,
                status="completed",
            )
            session.add(message)
        await session.commit()

        messages = await methods.list_chat_messages_async(session, test_chat.uuid, skip=0, limit=2)
        assert len(messages) == 2

    async def test_list_chat_messages_async_latest(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """latest=True pages from the newest end but returns oldest first."""
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for i in range(1, 6):
            session.add(
                UserChatMessage(
                    chat_uuid=test_chat.uuid,
                    query={"text": f"Query {i}"},
                    created_at=base + timedelta(seconds=i),
                )
            )
        await session.commit()

        messages = await methods.list_chat_messages_async(
            session, test_chat.uuid, limit=2, latest=True
        )
        assert [m.query["text"] for m in messages] == ["Query 4", "Query 5"]

        messages = await methods.list_chat_messages_async(
            session, test_chat.uuid, skip=2, limit=2, latest=True
        )
        assert [m.query["text"] for m in messages] == ["Query 2", "Query 3"]

    async def test_count_chat_messages_async(self, session: AsyncSession, test_chat: UserChat):
        """Test counting messages for a chat."""
        # Create messages
        for _ in range(4):
            message = UserChatMessage(chat_uuid=test_chat.uuid)
            session.add(message)
        await session.commit()

        result = await session.execute(
            select(func.count(col(UserChatMessage.uuid))).where(
                UserChatMessage.chat_uuid == test_chat.uuid
            )
        )
        count = result.scalar() or 0
        assert count == 4

    async def test_get_chat_message_async(self, session: AsyncSession, test_chat: UserChat):
        """Test getting a message by UUID."""
        message = UserChatMessage(chat_uuid=test_chat.uuid)
        session.add(message)
        await session.commit()
        await session.refresh(message)

        retrieved = await methods.get_chat_message_async(session, message.uuid, test_chat.uuid)
        assert retrieved is not None
        assert retrieved.uuid == message.uuid

    async def test_delete_chat_message_async(self, session: AsyncSession, test_chat: UserChat):
        """Test deleting a message."""
        message = UserChatMessage(chat_uuid=test_chat.uuid)
        session.add(message)
        await session.commit()

        await session.delete(message)
        await session.commit()
        retrieved = await methods.get_chat_message_async(session, message.uuid, test_chat.uuid)
        assert retrieved is None

    async def test_get_chat_message_async_not_found(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test getting a non-existent message."""
        retrieved = await methods.get_chat_message_async(session, "nonexistent", test_chat.uuid)
        assert retrieved is None

    async def test_create_chat_message_async_bumps_chat_updated_at(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Creating a message refreshes the parent chat updated_at."""
        past = datetime(2026, 1, 1, tzinfo=timezone.utc)
        test_chat.updated_at = past
        session.add(test_chat)
        await session.commit()

        await methods.create_chat_message_async(session, chat_uuid=test_chat.uuid)
        await session.commit()
        await session.refresh(test_chat)

        assert test_chat.updated_at.replace(tzinfo=timezone.utc) > past

    async def test_update_chat_message_async_does_not_bump_chat_updated_at(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Updating an existing message does not refresh chat updated_at."""
        past = datetime(2026, 1, 1, tzinfo=timezone.utc)
        test_chat.updated_at = past
        message = UserChatMessage(chat_uuid=test_chat.uuid, status="pending")
        session.add(test_chat)
        session.add(message)
        await session.commit()

        await methods.update_chat_message_async(session, message, status="completed")
        await session.commit()
        await session.refresh(test_chat)

        assert test_chat.updated_at.replace(tzinfo=timezone.utc) == past

    async def test_list_chat_messages_empty(self, session: AsyncSession, test_chat: UserChat):
        """Test listing messages when none exist."""
        messages = await methods.list_chat_messages_async(session, test_chat.uuid)
        assert len(messages) == 0

    async def test_list_chat_messages_ordered_by_created_at(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test that messages are ordered by created_at."""
        import asyncio

        # Create messages with slight delays to ensure different timestamps
        messages_data = []
        for _ in range(3):
            message = UserChatMessage(chat_uuid=test_chat.uuid)
            session.add(message)
            messages_data.append(message)
            await asyncio.sleep(0.01)  # Small delay to ensure different timestamps

        await session.commit()

        # Retrieve messages
        messages = await methods.list_chat_messages_async(session, test_chat.uuid)
        assert len(messages) == 3

        # Verify they're ordered by created_at
        for i in range(len(messages) - 1):
            assert messages[i].created_at <= messages[i + 1].created_at

    async def test_chat_message_with_data(self, session: AsyncSession, test_chat: UserChat):
        """Test creating and retrieving a message with data."""
        query_data = {"text": "What is the weather?"}
        reply_data = {"text": "It's sunny"}
        tool_calls_data = [{"name": "get_weather", "args": {}}]

        message = UserChatMessage(
            chat_uuid=test_chat.uuid,
            status="completed",
            query=query_data,
            reply=reply_data,
            tool_calls=tool_calls_data,
        )
        session.add(message)
        await session.commit()
        await session.refresh(message)

        retrieved = await methods.get_chat_message_async(session, message.uuid, test_chat.uuid)
        assert retrieved is not None
        assert retrieved.query == query_data
        assert retrieved.reply == reply_data
        assert retrieved.tool_calls == tool_calls_data
        assert retrieved.status == "completed"

    async def test_count_chat_messages_empty(self, session: AsyncSession, test_chat: UserChat):
        """Test counting messages when none exist."""
        result = await session.execute(
            select(func.count(col(UserChatMessage.uuid))).where(
                UserChatMessage.chat_uuid == test_chat.uuid
            )
        )
        count = result.scalar() or 0
        assert count == 0

    async def test_list_chat_messages_different_chats(self, session: AsyncSession, test_user):
        """Test that messages are isolated per chat."""
        # Create two chats
        chat1 = UserChat(user_uuid=test_user.uuid, agent_id="agent1")
        chat2 = UserChat(user_uuid=test_user.uuid, agent_id="agent2")
        session.add(chat1)
        session.add(chat2)
        await session.commit()

        # Create messages for both chats
        for _ in range(2):
            msg1 = UserChatMessage(chat_uuid=chat1.uuid)
            msg2 = UserChatMessage(chat_uuid=chat2.uuid)
            session.add(msg1)
            session.add(msg2)
        await session.commit()

        # List messages for chat1
        messages1 = await methods.list_chat_messages_async(session, chat1.uuid)
        assert len(messages1) == 2
        assert all(m.chat_uuid == chat1.uuid for m in messages1)

        # List messages for chat2
        messages2 = await methods.list_chat_messages_async(session, chat2.uuid)
        assert len(messages2) == 2
        assert all(m.chat_uuid == chat2.uuid for m in messages2)


# ============================================================================
# UserChatRepositoryImpl Tests
# ============================================================================


class TestUserChatRepositoryImpl:
    """Test cases for UserChatRepositoryImpl."""

    @pytest.fixture
    def repository(self, test_user):
        """Create a repository instance for testing."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        return UserChatRepositoryImpl(user_uuid=test_user.uuid)

    # ========================================================================
    # Agent Run Session (Chat) Tests
    # ========================================================================

    async def test_update_agent_run_session_create_new(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_user
    ):
        """Test creating a new agent run session."""
        from fivcplayground.agents.types import AgentRunSession

        session_data = AgentRunSession(
            id="chat-1",
            agent_id="agent1",
            description="Test chat session",
            context={"environment": "test"},
        )

        await repository.update_agent_run_session_async(session_data)

        # Verify it was created
        chat = await methods.get_chat_async(
            session, "chat-1", filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert chat is not None
        assert chat.uuid == "chat-1"
        assert chat.agent_id == "agent1"
        assert chat.description == "Test chat session"
        assert chat.context == {"environment": "test"}

    async def test_update_agent_run_session_create_default_context(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_user
    ):
        """Test that repository-created sessions use AgentRunSession's empty context."""
        from fivcplayground.agents.types import AgentRunSession

        session_data = AgentRunSession(id="chat-default-context", agent_id="agent1")
        assert session_data.context == {}

        await repository.update_agent_run_session_async(session_data)

        chat = await methods.get_chat_async(
            session,
            "chat-default-context",
            filters=ChatFilterSet(test_user.uuid, is_superuser=False),
        )
        assert chat is not None
        assert chat.context == {}

    async def test_update_agent_run_session_update_existing(
        self,
        repository: "UserChatRepositoryImpl",
        database_url: str,
        test_user,
        test_chat: UserChat,
    ):
        """Test updating an existing agent run session."""
        from fivcplayground.agents.types import AgentRunSession
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        session_data = AgentRunSession(
            id=test_chat.uuid,
            agent_id=test_chat.agent_id,
            description="Updated description",
            context={"environment": "updated"},
        )

        await repository.update_agent_run_session_async(session_data)

        # Verify it was updated (fresh session; repo writes on a different connection)
        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            chat = await methods.get_chat_async(
                db, test_chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
            )
        await engine.dispose()
        assert chat is not None
        assert chat.description == "Updated description"
        assert chat.context == {"environment": "updated"}

    async def test_update_agent_run_session_bumps_updated_at(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        database_url: str,
        test_user,
        test_chat: UserChat,
    ):
        """Updating a session description refreshes chat updated_at."""
        from fivcplayground.agents.types import AgentRunSession
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        past = datetime(2026, 1, 1, tzinfo=timezone.utc)
        test_chat.updated_at = past
        session.add(test_chat)
        await session.commit()

        await repository.update_agent_run_session_async(
            AgentRunSession(
                id=test_chat.uuid,
                agent_id=test_chat.agent_id,
                description="Updated description",
            )
        )

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            chat = await methods.get_chat_async(
                db, test_chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
            )
        await engine.dispose()
        assert chat is not None
        assert chat.updated_at.replace(tzinfo=timezone.utc) > past

    async def test_get_agent_run_session_found(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test retrieving an existing agent run session."""
        session_data = await repository.get_agent_run_session_async(test_chat.uuid)

        assert session_data is not None
        assert session_data.id == test_chat.uuid
        assert session_data.agent_id == test_chat.agent_id

    async def test_get_agent_run_session_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test retrieving a non-existent agent run session."""
        session_data = await repository.get_agent_run_session_async("nonexistent")
        assert session_data is None

    async def test_get_agent_run_session_wrong_user(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test that users cannot access other users' chats."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        repo = UserChatRepositoryImpl(user_uuid="different_user")
        session_data = await repo.get_agent_run_session_async(test_chat.uuid)
        assert session_data is None

    async def test_list_agent_run_sessions_empty(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test listing agent run sessions when none exist."""
        sessions = await repository.list_agent_run_sessions_async()
        assert len(sessions) == 0

    async def test_list_agent_run_sessions_multiple(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_user
    ):
        """Test listing multiple agent run sessions."""
        # Create multiple chats
        for i in range(3):
            chat = UserChat(
                user_uuid=test_user.uuid,
                agent_id=f"agent_{i}",
                description=f"Chat {i}",
            )
            session.add(chat)
        await session.commit()

        sessions = await repository.list_agent_run_sessions_async()
        assert len(sessions) == 3

    async def test_list_agent_run_sessions_pagination(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_user
    ):
        """Test listing agent run sessions with pagination."""
        # Create multiple chats
        for i in range(5):
            chat = UserChat(
                user_uuid=test_user.uuid,
                agent_id=f"agent_{i}",
            )
            session.add(chat)
        await session.commit()

        # Test pagination
        sessions = await repository.list_agent_run_sessions_async(skip=0, limit=2)
        assert len(sessions) == 2

        sessions = await repository.list_agent_run_sessions_async(skip=2, limit=2)
        assert len(sessions) == 2

    async def test_delete_agent_run_session(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test deleting an agent run session."""
        await repository.delete_agent_run_session_async(test_chat.uuid)

        # Verify it was deleted
        chat = await methods.get_chat_async(
            session, test_chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert chat is None

    async def test_delete_agent_run_session_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test deleting a non-existent agent run session (should not raise)."""
        # Should not raise an error
        await repository.delete_agent_run_session_async("nonexistent")

    # ========================================================================
    # Agent Run (Chat Message) Tests
    # ========================================================================

    async def test_update_agent_run_create_new(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test creating a new agent run (chat message)."""
        from fivcplayground.agents.types import AgentRun

        agent_run = AgentRun(
            id="run-1",
            agent_id="agent1",
            status="completed",
            query={"text": "Hello"},  # Use plain dict
            reply={"text": "Hi there"},  # Use plain dict
        )

        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        # Verify it was created
        message = await methods.get_chat_message_async(session, "run-1", test_chat.uuid)
        assert message is not None
        assert message.uuid == "run-1"
        assert message.chat_uuid == test_chat.uuid
        assert message.status == "completed"
        # Query and reply are stored as dicts
        assert message.query is not None
        assert message.reply is not None

    async def test_update_agent_run_update_existing(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        database_url: str,
        test_user,
        test_chat: UserChat,
    ):
        """Test updating an existing agent run (chat message)."""
        from fivcplayground.agents.types import AgentRun
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        # Create initial message
        message = UserChatMessage(
            uuid="run-1",
            chat_uuid=test_chat.uuid,
            status="pending",
            query={"text": "Hello"},
        )
        session.add(message)
        await session.commit()

        # Update it
        agent_run = AgentRun(
            id="run-1",
            agent_id="agent1",
            status="completed",
            reply={"text": "Hi there"},  # Use plain dict
        )

        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        # Verify it was updated
        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            updated = await methods.get_chat_message_async(db, "run-1", test_chat.uuid)
        await engine.dispose()
        assert updated is not None
        assert updated.status == "completed"
        assert updated.reply is not None

    async def test_update_chat_message_clears_nullable_fields(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test explicit None clears nullable chat message fields while omitted fields remain."""
        message = UserChatMessage(
            uuid="run-clear-nullable",
            chat_uuid=test_chat.uuid,
            status="completed",
            query={"text": "Hello"},
            reply={"text": "Hi"},
            tool_calls={"0": {"tool_id": "search"}},
        )
        session.add(message)
        await session.commit()

        updated = await methods.update_chat_message_async(
            session,
            message,
            reply=None,
            tool_calls=None,
        )

        assert updated.reply is None
        assert updated.tool_calls is None
        assert updated.query == {"text": "Hello"}

    async def test_update_chat_message_clears_mutters(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Explicit None clears mutters while omitted fields remain."""
        message = UserChatMessage(
            uuid="run-clear-mutters",
            chat_uuid=test_chat.uuid,
            status="completed",
            query={"text": "Hello"},
            reply={"text": "Hi"},
            mutters=[{"text": "Checking"}, {"tool_call": "call-1"}],
        )
        session.add(message)
        await session.commit()

        updated = await methods.update_chat_message_async(
            session,
            message,
            mutters=None,
        )

        assert updated.mutters is None
        assert updated.reply == {"text": "Hi"}
        assert updated.query == {"text": "Hello"}

    async def test_update_agent_run_chat_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test that updating a message for non-existent chat raises error."""
        from fivcplayground.agents.types import AgentRun

        agent_run = AgentRun(id="run-1", agent_id="agent1")

        with pytest.raises(ValueError, match=r"Chat session .* not found"):
            await repository.update_agent_run_async("nonexistent_chat", agent_run)

    async def test_update_agent_run_wrong_user_chat(
        self, session: AsyncSession, test_chat: UserChat
    ):
        """Test that users cannot update messages in other users' chats."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from fivcplayground.agents.types import AgentRun

        repo = UserChatRepositoryImpl(user_uuid="different_user")
        agent_run = AgentRun(id="run-1", agent_id="agent1")

        with pytest.raises(ValueError, match=r"Chat session .* not found"):
            await repo.update_agent_run_async(test_chat.uuid, agent_run)

    async def test_get_agent_run_found(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test retrieving an existing agent run (chat message)."""
        # Create a message
        message = UserChatMessage(
            uuid="run-1",
            chat_uuid=test_chat.uuid,
            status="completed",
            query={"text": "Hello"},
        )
        session.add(message)
        await session.commit()

        agent_run = await repository.get_agent_run_async(test_chat.uuid, "run-1")

        assert agent_run is not None
        assert agent_run.id == "run-1"

    async def test_get_agent_run_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Test retrieving a non-existent agent run."""
        agent_run = await repository.get_agent_run_async(test_chat.uuid, "nonexistent")
        assert agent_run is None

    async def test_get_agent_run_chat_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test retrieving a message from non-existent chat returns None."""
        agent_run = await repository.get_agent_run_async("nonexistent_chat", "run-1")
        assert agent_run is None

    async def test_list_agent_runs_empty(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Test listing agent runs when none exist."""
        runs = await repository.list_agent_runs_async(test_chat.uuid)
        assert len(runs) == 0

    async def test_list_agent_runs_multiple(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Test listing multiple agent runs."""
        # Create multiple messages
        for i in range(3):
            message = UserChatMessage(
                chat_uuid=test_chat.uuid,
                status="completed",
                query={"text": f"Query {i}"},
            )
            session.add(message)
        await session.commit()

        runs = await repository.list_agent_runs_async(test_chat.uuid)
        assert len(runs) == 3

    async def test_list_agent_runs_pagination(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Test listing agent runs with pagination."""
        # Create multiple messages
        for _i in range(5):
            message = UserChatMessage(
                chat_uuid=test_chat.uuid,
                status="completed",
            )
            session.add(message)
        await session.commit()

        # Test pagination
        runs = await repository.list_agent_runs_async(test_chat.uuid, skip=0, limit=2)
        assert len(runs) == 2

        runs = await repository.list_agent_runs_async(test_chat.uuid, skip=2, limit=2)
        assert len(runs) == 2

    async def test_list_agent_runs_latest_returns_last_30_in_order(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Default latest=True replays turns 6-35 of a 35-turn chat, oldest first."""
        base = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for i in range(1, 36):
            session.add(
                UserChatMessage(
                    chat_uuid=test_chat.uuid,
                    status="completed",
                    query={"text": f"Query {i}"},
                    created_at=base + timedelta(seconds=i),
                )
            )
        await session.commit()

        runs = await repository.list_agent_runs_async(test_chat.uuid, latest=True)
        assert [run.query.text for run in runs] == [f"Query {i}" for i in range(6, 36)]

        # Default matches latest=True (agent context wants the newest window).
        runs = await repository.list_agent_runs_async(test_chat.uuid)
        assert [run.query.text for run in runs] == [f"Query {i}" for i in range(6, 36)]

        # Explicit latest=False keeps oldest-first paging from the start.
        runs = await repository.list_agent_runs_async(test_chat.uuid, latest=False)
        assert [run.query.text for run in runs] == [f"Query {i}" for i in range(1, 31)]

    async def test_list_agent_runs_chat_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test listing runs for non-existent chat returns empty list."""
        runs = await repository.list_agent_runs_async("nonexistent_chat")
        assert len(runs) == 0

    async def test_repository_methods_ignore_unused_kwargs(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Unused implement-specific kwargs must not raise."""
        from fivcplayground.agents.types import AgentRun, AgentRunSession

        session_schema = AgentRunSession(
            id=test_chat.uuid,
            agent_id=test_chat.agent_id,
            description="kwargs-session",
            context={},
        )
        await repository.update_agent_run_session_async(session_schema, unused_flag=True)
        loaded = await repository.get_agent_run_session_async(test_chat.uuid, unused_flag=True)
        assert loaded is not None
        sessions = await repository.list_agent_run_sessions_async(unused_flag=True)
        assert any(s.id == test_chat.uuid for s in sessions)

        agent_run = AgentRun(
            id="kwargs-run",
            agent_id=test_chat.agent_id,
            status="completed",
            query={"text": "kwargs"},
            reply={"text": "ok"},
        )
        await repository.update_agent_run_async(test_chat.uuid, agent_run, unused_flag=True)
        run = await repository.get_agent_run_async(test_chat.uuid, "kwargs-run", unused_flag=True)
        assert run is not None
        runs = await repository.list_agent_runs_async(test_chat.uuid, unused_flag=True)
        assert any(r.id == "kwargs-run" for r in runs)
        await repository.delete_agent_run_async(test_chat.uuid, "kwargs-run", unused_flag=True)
        assert (
            await repository.get_agent_run_async(test_chat.uuid, "kwargs-run", unused_flag=True)
            is None
        )

    async def test_delete_agent_run(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test deleting an agent run (chat message)."""
        # Create a message
        message = UserChatMessage(
            uuid="run-1",
            chat_uuid=test_chat.uuid,
            status="completed",
        )
        session.add(message)
        await session.commit()

        await repository.delete_agent_run_async(test_chat.uuid, "run-1")

        # Verify it was deleted
        deleted = await methods.get_chat_message_async(session, "run-1", test_chat.uuid)
        assert deleted is None

    async def test_delete_agent_run_chat_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession
    ):
        """Test deleting a message from non-existent chat raises error."""
        with pytest.raises(ValueError, match=r"Chat session .* not found"):
            await repository.delete_agent_run_async("nonexistent_chat", "run-1")

    async def test_delete_agent_run_not_found(
        self, repository: "UserChatRepositoryImpl", session: AsyncSession, test_chat: UserChat
    ):
        """Test deleting a non-existent message (should not raise)."""
        # Should not raise an error
        await repository.delete_agent_run_async(test_chat.uuid, "nonexistent")

    # ========================================================================
    # User Isolation Tests
    # ========================================================================

    async def test_user_isolation_list_sessions(self, session: AsyncSession, test_user):
        """Test that users can only see their own chat sessions."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from fivccliche.modules.users import utils as user_methods

        # Create another user
        user2 = await user_methods.create_user_async(
            session,
            username="testuser2",
            email="test2@example.com",
            password="password123",
        )
        await session.commit()

        # Create chats for both users
        chat1 = UserChat(user_uuid=test_user.uuid, agent_id="agent1")
        chat2 = UserChat(user_uuid=user2.uuid, agent_id="agent2")
        session.add(chat1)
        session.add(chat2)
        await session.commit()

        # User 1 should only see their chat
        repo1 = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        sessions1 = await repo1.list_agent_run_sessions_async()
        assert len(sessions1) == 1
        assert sessions1[0].id == chat1.uuid

        # User 2 should only see their chat
        repo2 = UserChatRepositoryImpl(user_uuid=user2.uuid)
        sessions2 = await repo2.list_agent_run_sessions_async()
        assert len(sessions2) == 1
        assert sessions2[0].id == chat2.uuid

    async def test_user_isolation_get_session(self, session: AsyncSession, test_user):
        """Test that users cannot get other users' chat sessions."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from fivccliche.modules.users import utils as user_methods

        # Create another user
        user2 = await user_methods.create_user_async(
            session,
            username="testuser2",
            email="test2@example.com",
            password="password123",
        )
        await session.commit()

        # Create a chat for user2
        chat = UserChat(user_uuid=user2.uuid, agent_id="agent1")
        session.add(chat)
        await session.commit()

        # User 1 should not be able to get user2's chat
        repo1 = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        session_data = await repo1.get_agent_run_session_async(chat.uuid)
        assert session_data is None

    async def test_user_isolation_delete_session(self, session: AsyncSession, test_user):
        """Test that users cannot delete other users' chat sessions."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from fivccliche.modules.users import utils as user_methods

        # Create another user
        user2 = await user_methods.create_user_async(
            session,
            username="testuser2",
            email="test2@example.com",
            password="password123",
        )
        await session.commit()

        # Create a chat for user2
        chat = UserChat(user_uuid=user2.uuid, agent_id="agent1")
        session.add(chat)
        await session.commit()

        # User 1 tries to delete user2's chat (should not delete)
        repo1 = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        await repo1.delete_agent_run_session_async(chat.uuid)

        # Chat should still exist
        chat_check = await methods.get_chat_async(
            session, chat.uuid, filters=ChatFilterSet(user2.uuid, is_superuser=False)
        )
        assert chat_check is not None

    async def test_user_isolation_list_runs(self, session: AsyncSession, test_user):
        """Test that users can only see messages in their own chats."""
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from fivccliche.modules.users import utils as user_methods

        # Create another user
        user2 = await user_methods.create_user_async(
            session,
            username="testuser2",
            email="test2@example.com",
            password="password123",
        )
        await session.commit()

        # Create chats for both users
        chat1 = UserChat(user_uuid=test_user.uuid, agent_id="agent1")
        chat2 = UserChat(user_uuid=user2.uuid, agent_id="agent2")
        session.add(chat1)
        session.add(chat2)
        await session.commit()

        # Add messages to both chats
        msg1 = UserChatMessage(chat_uuid=chat1.uuid)
        msg2 = UserChatMessage(chat_uuid=chat2.uuid)
        session.add(msg1)
        session.add(msg2)
        await session.commit()

        # User 1 should not be able to list messages from user2's chat
        repo1 = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        runs = await repo1.list_agent_runs_async(chat2.uuid)
        assert len(runs) == 0

    # ========================================================================
    # Synchronous Wrapper Methods Tests
    # ========================================================================

    async def test_update_agent_run_session_sync(self, database_url: str, test_user):
        """Test synchronous wrapper for update_agent_run_session."""
        import asyncio

        from fivcplayground.agents.types import AgentRunSession
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        session_data = AgentRunSession(
            id="chat-sync-1",
            agent_id="agent1",
            description="Test sync chat",
        )
        await asyncio.to_thread(repository.update_agent_run_session, session_data)

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            chat = await methods.get_chat_async(
                db, "chat-sync-1", filters=ChatFilterSet(test_user.uuid, is_superuser=False)
            )
        await engine.dispose()
        assert chat is not None
        assert chat.uuid == "chat-sync-1"

    async def test_get_agent_run_session_sync(self, test_chat: UserChat, test_user):
        """Test synchronous wrapper for get_agent_run_session."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        session_data = await asyncio.to_thread(repository.get_agent_run_session, test_chat.uuid)
        assert session_data is not None
        assert session_data.id == test_chat.uuid

    async def test_list_agent_run_sessions_sync(self, test_user, test_chat: UserChat):
        """Test synchronous wrapper for list_agent_run_sessions."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        sessions = await asyncio.to_thread(repository.list_agent_run_sessions)
        assert len(sessions) == 1

    async def test_delete_agent_run_session_sync(
        self, database_url: str, test_chat: UserChat, test_user
    ):
        """Test synchronous wrapper for delete_agent_run_session."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        await asyncio.to_thread(repository.delete_agent_run_session, test_chat.uuid)

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            chat = await methods.get_chat_async(
                db, test_chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
            )
        await engine.dispose()
        assert chat is None

    async def test_update_agent_run_sync(self, database_url: str, test_chat: UserChat, test_user):
        """Test synchronous wrapper for update_agent_run."""
        import asyncio

        from fivcplayground.agents.types import AgentRun
        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        agent_run = AgentRun(
            id="run-sync-1",
            agent_id="agent1",
            status="completed",
        )
        await asyncio.to_thread(repository.update_agent_run, test_chat.uuid, agent_run)

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            message = await methods.get_chat_message_async(db, "run-sync-1", test_chat.uuid)
        await engine.dispose()
        assert message is not None
        assert message.uuid == "run-sync-1"

    async def test_get_agent_run_sync(self, session: AsyncSession, test_chat: UserChat, test_user):
        """Test synchronous wrapper for get_agent_run."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        message = UserChatMessage(uuid="run-sync-1", chat_uuid=test_chat.uuid)
        session.add(message)
        await session.commit()

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        agent_run = await asyncio.to_thread(repository.get_agent_run, test_chat.uuid, "run-sync-1")
        assert agent_run is not None
        assert agent_run.id == "run-sync-1"

    async def test_list_agent_runs_sync(
        self, session: AsyncSession, test_chat: UserChat, test_user
    ):
        """Test synchronous wrapper for list_agent_runs."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl

        for _i in range(2):
            session.add(UserChatMessage(chat_uuid=test_chat.uuid))
        await session.commit()

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        runs = await asyncio.to_thread(repository.list_agent_runs, test_chat.uuid)
        assert len(runs) == 2

    async def test_delete_agent_run_sync(
        self, database_url: str, session: AsyncSession, test_chat: UserChat, test_user
    ):
        """Test synchronous wrapper for delete_agent_run."""
        import asyncio

        from fivccliche.modules.agent_chats.services import UserChatRepositoryImpl
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        session.add(UserChatMessage(uuid="run-sync-1", chat_uuid=test_chat.uuid))
        await session.commit()

        repository = UserChatRepositoryImpl(user_uuid=test_user.uuid)
        await asyncio.to_thread(repository.delete_agent_run, test_chat.uuid, "run-sync-1")

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            message = await methods.get_chat_message_async(db, "run-sync-1", test_chat.uuid)
        await engine.dispose()
        assert message is None

    async def test_update_agent_run_with_tool_calls_objects(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Test creating an agent run with AgentRunToolCall objects (JSON serialization)."""
        from fivcplayground.agents.types import AgentRun, AgentRunToolCall

        # Create tool calls as AgentRunToolCall objects (not dicts)
        tool_calls = {
            "0": AgentRunToolCall(
                id="call-1",
                tool_id="get_weather",
                tool_input={"location": "San Francisco"},
            ),
            "1": AgentRunToolCall(
                id="call-2",
                tool_id="get_time",
                tool_input={},
            ),
        }

        agent_run = AgentRun(
            id="run-with-tools",
            agent_id="agent1",
            status="completed",
            query={"text": "What's the weather?"},
            reply={"text": "It's sunny"},
            tool_calls=tool_calls,
        )

        # This should not raise a JSON serialization error
        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        # Verify it was created and tool_calls were serialized
        message = await methods.get_chat_message_async(session, "run-with-tools", test_chat.uuid)
        assert message is not None
        assert message.uuid == "run-with-tools"
        assert message.tool_calls is not None
        # Tool calls should be serialized as dicts
        assert isinstance(message.tool_calls, dict)
        assert "0" in message.tool_calls
        assert "1" in message.tool_calls
        assert message.tool_calls["0"]["tool_id"] == "get_weather"
        assert message.tool_calls["1"]["tool_id"] == "get_time"

    async def test_update_agent_run_with_tool_calls_objects_update_existing(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        database_url: str,
        test_user,
        test_chat: UserChat,
    ):
        """Test updating an agent run with AgentRunToolCall objects (JSON serialization)."""
        from fivcplayground.agents.types import AgentRun, AgentRunToolCall
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        # Create initial message
        message = UserChatMessage(
            uuid="run-update-tools",
            chat_uuid=test_chat.uuid,
            status="pending",
            query={"text": "Initial query"},
        )
        session.add(message)
        await session.commit()

        # Update with tool calls as AgentRunToolCall objects
        tool_calls = {
            "0": AgentRunToolCall(
                id="call-1",
                tool_id="search",
                tool_input={"query": "test"},
            ),
        }

        agent_run = AgentRun(
            id="run-update-tools",
            agent_id="agent1",
            status="completed",
            query={"text": "Updated query"},
            reply={"text": "Updated reply"},
            tool_calls=tool_calls,
        )

        # This should not raise a JSON serialization error
        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        # Verify it was updated and tool_calls were serialized
        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            updated_message = await methods.get_chat_message_async(
                db, "run-update-tools", test_chat.uuid
            )
        await engine.dispose()
        assert updated_message is not None
        assert updated_message.tool_calls is not None
        assert isinstance(updated_message.tool_calls, dict)
        assert "0" in updated_message.tool_calls
        assert updated_message.tool_calls["0"]["tool_id"] == "search"

    async def test_update_agent_run_persists_mutters(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        test_user,
        test_chat: UserChat,
    ):
        """Creating an agent run stores AgentRun.mutters as JSON."""
        from fivcplayground.agents.types import AgentRun, AgentRunMutter, AgentRunToolCall

        agent_run = AgentRun(
            id="run-with-mutters",
            agent_id="agent1",
            status="completed",
            query={"text": "What's the weather?"},
            reply={"text": "It's sunny"},
            tool_calls={
                "call-1": AgentRunToolCall(
                    id="call-1",
                    tool_id="get_weather",
                    tool_input={"location": "San Francisco"},
                ),
            },
            mutters=[
                AgentRunMutter(text="Checking the forecast"),
                AgentRunMutter(tool_call="call-1"),
            ],
        )

        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        message = await methods.get_chat_message_async(session, "run-with-mutters", test_chat.uuid)
        assert message is not None
        assert message.mutters == [
            {"text": "Checking the forecast", "tool_call": None},
            {"text": None, "tool_call": "call-1"},
        ]

        loaded = await repository.get_agent_run_async(test_chat.uuid, "run-with-mutters")
        assert loaded is not None
        assert loaded.mutters is not None
        assert loaded.mutters[0].text == "Checking the forecast"
        assert loaded.mutters[1].tool_call == "call-1"

    async def test_update_agent_run_replaces_mutters(
        self,
        repository: "UserChatRepositoryImpl",
        session: AsyncSession,
        database_url: str,
        test_user,
        test_chat: UserChat,
    ):
        """Updating an agent run replaces stored mutters."""
        from fivcplayground.agents.types import AgentRun, AgentRunMutter
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.pool import NullPool

        message = UserChatMessage(
            uuid="run-update-mutters",
            chat_uuid=test_chat.uuid,
            status="pending",
            query={"text": "Initial query"},
            mutters=[{"text": "Old note", "tool_call": None}],
        )
        session.add(message)
        await session.commit()

        agent_run = AgentRun(
            id="run-update-mutters",
            agent_id="agent1",
            status="completed",
            query={"text": "Updated query"},
            reply={"text": "Updated reply"},
            mutters=[AgentRunMutter(text="New note")],
        )

        await repository.update_agent_run_async(test_chat.uuid, agent_run)

        engine = create_async_engine(database_url, poolclass=NullPool)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            updated_message = await methods.get_chat_message_async(
                db, "run-update-mutters", test_chat.uuid
            )
        await engine.dispose()
        assert updated_message is not None
        assert updated_message.mutters == [{"text": "New note", "tool_call": None}]


# ============================================================================
# Cascade Delete Regression Tests
# ============================================================================


class TestCascadeDelete:
    """Test cases for cascade delete behavior when UserChat is deleted."""

    async def test_delete_chat_cascades_to_messages(self, session: AsyncSession, test_user):
        """Verify cascade delete removes all UserChatMessages when UserChat is deleted."""
        # Create a chat
        chat = UserChat(user_uuid=test_user.uuid, agent_id="test_agent")
        session.add(chat)
        await session.commit()
        await session.refresh(chat)

        # Create multiple messages for that chat
        msg1 = UserChatMessage(chat_uuid=chat.uuid, query={"text": "Query 1"})
        msg2 = UserChatMessage(chat_uuid=chat.uuid, query={"text": "Query 2"})
        msg3 = UserChatMessage(chat_uuid=chat.uuid, query={"text": "Query 3"})
        session.add(msg1)
        session.add(msg2)
        session.add(msg3)
        await session.commit()

        # Verify messages exist
        messages_before = await methods.list_chat_messages_async(session, chat.uuid)
        assert len(messages_before) == 3

        # Delete the chat
        await session.delete(chat)
        await session.commit()

        # Verify all messages are automatically deleted via cascade
        messages_after = await methods.list_chat_messages_async(session, chat.uuid)
        assert len(messages_after) == 0

    async def test_delete_chat_cascades_preserves_other_chats_messages(
        self, session: AsyncSession, test_user
    ):
        """Verify cascade delete only affects messages from the deleted chat."""
        # Create two chats
        chat1 = UserChat(user_uuid=test_user.uuid, agent_id="agent1")
        chat2 = UserChat(user_uuid=test_user.uuid, agent_id="agent2")
        session.add(chat1)
        session.add(chat2)
        await session.commit()

        # Create messages for both chats
        msg1_chat1 = UserChatMessage(chat_uuid=chat1.uuid, query={"text": "Chat1 Query1"})
        msg2_chat1 = UserChatMessage(chat_uuid=chat1.uuid, query={"text": "Chat1 Query2"})
        msg1_chat2 = UserChatMessage(chat_uuid=chat2.uuid, query={"text": "Chat2 Query1"})
        session.add(msg1_chat1)
        session.add(msg2_chat1)
        session.add(msg1_chat2)
        await session.commit()

        # Verify messages exist in both chats
        messages_chat1_before = await methods.list_chat_messages_async(session, chat1.uuid)
        messages_chat2_before = await methods.list_chat_messages_async(session, chat2.uuid)
        assert len(messages_chat1_before) == 2
        assert len(messages_chat2_before) == 1

        # Delete chat1
        await session.delete(chat1)
        await session.commit()

        # Verify chat1 messages are deleted but chat2 messages remain
        messages_chat1_after = await methods.list_chat_messages_async(session, chat1.uuid)
        messages_chat2_after = await methods.list_chat_messages_async(session, chat2.uuid)
        assert len(messages_chat1_after) == 0
        assert len(messages_chat2_after) == 1
        assert messages_chat2_after[0].uuid == msg1_chat2.uuid

    async def test_delete_chat_with_no_messages(self, session: AsyncSession, test_user):
        """Verify deleting a chat with no messages works correctly."""
        # Create a chat with no messages
        chat = UserChat(user_uuid=test_user.uuid, agent_id="test_agent")
        session.add(chat)
        await session.commit()

        # Delete the chat (should not raise any errors)
        await session.delete(chat)
        await session.commit()

        # Verify chat is deleted
        deleted_chat = await methods.get_chat_async(
            session, chat.uuid, filters=ChatFilterSet(test_user.uuid, is_superuser=False)
        )
        assert deleted_chat is None


# ============================================================================
# get_chat_context Tests
# ============================================================================


class TestUserChatContextProvider:
    """get_chat_context returns a dict with user_uuid, timezone, and lazy time."""

    async def test_get_chat_context_returns_dict(self, test_user):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        provider = UserChatProviderImpl(Mock())
        context = provider.get_chat_context(
            user_uuid=test_user.uuid,
            context={"name": "alpha"},
        )
        assert isinstance(context, dict)
        assert context["name"] == "alpha"
        assert context["user_uuid"] == test_user.uuid
        assert "name" in context
        assert "user_uuid" in context
        assert context["timezone"] == "Asia/Shanghai"
        assert "time" in context
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.utcoffset() == timedelta(hours=8)

    async def test_get_chat_context_merges_kwargs(self, test_user):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        provider = UserChatProviderImpl(Mock())
        context = provider.get_chat_context(
            user_uuid=test_user.uuid,
            context={"name": "alpha"},
            chat_uuid="chat-1",
        )
        assert context["name"] == "alpha"
        assert context["user_uuid"] == test_user.uuid
        assert context["chat_uuid"] == "chat-1"

    def test_kwargs_timezone_is_kept(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            timezone="UTC",
        )
        assert context["timezone"] == "UTC"
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.utcoffset() == timedelta(0)

    def test_kwargs_time_is_overwritten(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            time="frozen",
        )
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.tzinfo is not None
        assert str(context["time"]) != "frozen"

    async def test_get_chat_context_overrides_caller_user_uuid(self, test_user):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        provider = UserChatProviderImpl(Mock())
        context = provider.get_chat_context(
            user_uuid=test_user.uuid,
            context={"user_uuid": "caller-supplied"},
        )
        assert context["user_uuid"] == test_user.uuid

    def test_getitem_returns_value(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"name": "alpha", "count": 3},
        )
        assert context["name"] == "alpha"
        assert context["count"] == 3

    def test_getitem_missing_key_raises_key_error(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"name": "alpha"},
        )
        with pytest.raises(KeyError):
            context["missing"]

    def test_contains_checks_key(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"name": "alpha"},
        )
        assert "name" in context
        assert "time" in context
        assert "missing" not in context

    def test_default_timezone_shanghai_time_has_plus_08_offset(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"name": "alpha"},
        )
        assert context["timezone"] == "Asia/Shanghai"
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(hours=8)

    def test_utc_timezone_time_has_plus_00_offset(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"timezone": "UTC"},
        )
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.utcoffset() == timedelta(0)

    def test_time_is_computed_on_each_str(self):
        from unittest.mock import Mock, patch
        from zoneinfo import ZoneInfo

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        tz = ZoneInfo("Asia/Shanghai")
        first = datetime(2026, 9, 2, 15, 30, 0, tzinfo=tz)
        second = datetime(2026, 9, 2, 15, 31, 0, tzinfo=tz)
        context = UserChatProviderImpl(Mock()).get_chat_context(user_uuid="user-1")
        with patch("fivccliche.modules.agent_chats.services.datetime") as mock_datetime:
            mock_datetime.now.side_effect = [first, second]
            assert str(context["time"]) == first.isoformat()
            assert str(context["time"]) == second.isoformat()

    def test_stored_time_key_is_ignored(self):
        from unittest.mock import Mock

        from fivccliche.modules.agent_chats.services import UserChatProviderImpl

        context = UserChatProviderImpl(Mock()).get_chat_context(
            user_uuid="user-1",
            context={"time": "frozen"},
        )
        parsed = datetime.fromisoformat(str(context["time"]))
        assert parsed.tzinfo is not None
        assert str(context["time"]) != "frozen"
