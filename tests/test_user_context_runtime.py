"""Runtime tests for user contexts."""

from contextlib import asynccontextmanager
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from fivcplayground.agents import AgentRunEvent, AgentRunSession

from fivccliche.modules.agent_chats.services import UserChatProviderImpl, UserChatRunProviderImpl
from fivccliche.modules.agent_configs.services.contexts import (
    UserContextImpl,
    UserContextProviderImpl,
)
from fivccliche.modules.agent_configs.models import UserAgent, UserContext
from fivccliche.modules.users.models import User
from fivccliche.services.interfaces.agent_chats import IUserChatProvider
from fivccliche.services.interfaces.agent_configs import IUserConfigProvider
from fivccliche.services.interfaces.agent_contexts import IUserContextProvider
from fivccliche.utils import deps

_CALLABLES = "tests.user_context_callables"
_CHATS = "fivccliche.modules.agent_chats.services"
_SPEECHES = "fivccliche.utils.chats.speeches"


def _text(context_id: str, text: str) -> UserContextImpl:
    return UserContextImpl(context_id, functions=None, text=text, is_global=True)


def _functions(*names: str) -> UserContextImpl:
    return UserContextImpl(
        "runtime", functions=[f"{_CALLABLES}.{n}" for n in names], text=None, is_global=True
    )


async def test_text_context_uses_id_as_key():
    assert await _text("mood", "calm")(user_uuid="user-1") == {"mood": "calm"}


async def test_class_callable_receives_context():
    result = await _functions("StampContext")(user_uuid="user-1", agent_id="greet")
    assert result == {"avatar_temperament": "从容", "seen_user": "user-1", "seen_agent": "greet"}


async def test_later_function_sees_earlier_output():
    result = await _functions("stamp_async", "echo_async")(chat_uuid="chat-1")
    assert result == {"from_fn": "chat-1", "echo": "chat-1"}


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("nodots", "invalid"),
        ("missing.module.Nope", r"missing\.module"),
        (f"{_CALLABLES}.sync_fn", "async"),
        (f"{_CALLABLES}.list_return_async", "dict"),
        (f"{_CALLABLES}.bad_return_async", "string"),
        (f"{_CALLABLES}.forge_user_async", "reserved"),
    ],
)
async def test_invalid_function_fails(path, message):
    with pytest.raises(ValueError, match=message):
        await UserContextImpl("runtime", functions=[path], text=None, is_global=True)()


@pytest.mark.parametrize("key", ["user_uuid", "chat_uuid"])
async def test_text_context_cannot_override_reserved_key(key):
    with pytest.raises(ValueError, match="reserved"):
        await _text(key, "forged")()


async def test_callable_exception_propagates():
    with pytest.raises(KeyError, match="boom"):
        await _functions("boom_async")()


@pytest.fixture
async def repository(session):
    session.add_all(
        User(
            uuid=u,
            username=u,
            email=f"{u}@example.com",
            hashed_password="x",
            is_superuser=u == "admin",
        )
        for u in ("user1", "user2", "admin")
    )
    await session.commit()

    @asynccontextmanager
    async def override_ctx(*_args, **_kwargs):
        yield session

    with patch(
        "fivccliche.modules.agent_configs.services.contexts.get_db_session_context_async",
        override_ctx,
    ):
        yield UserContextProviderImpl(Mock()).get_context_repository(user_uuid="user1")


async def _seed(session, context_ids=None):
    session.add_all(
        [
            UserContext(id="a_own", text="own", user_uuid="user1"),
            UserContext(id="b_off", text="off", user_uuid="user1", is_active=False),
            UserContext(id="c_global", text="global", user_uuid=None),
            UserContext(id="d_other", text="other", user_uuid="user2"),
            UserAgent(id="greet", model_id="llm", user_uuid="user1", context_ids=context_ids),
        ]
    )
    await session.commit()


async def test_registered_context_provider():
    assert isinstance(await deps.get_context_provider_async(), IUserContextProvider)


async def test_repository_get_filters_owner_and_inactive(session, repository):
    await _seed(session)
    assert await (await repository.get_context_async("a_own"))() == {"a_own": "own"}
    assert await (await repository.get_context_async("c_global"))() == {"c_global": "global"}
    for context_id in ("b_off", "d_other", "missing"):
        assert await repository.get_context_async(context_id) is None


async def test_repository_lists_available_contexts(session, repository):
    await _seed(session)
    assert [await c() for c in await repository.list_contexts_async()] == [
        {"a_own": "own"},
        {"c_global": "global"},
    ]
    page = await repository.list_contexts_async(skip=1, limit=1)
    assert [await c() for c in page] == [{"c_global": "global"}]


async def test_repository_keeps_agent_order_and_duplicates(session, repository):
    await _seed(session, ["c_global", "a_own", "c_global"])
    contexts = await repository.list_contexts_async(agent_id="greet", limit=1)
    assert [await c() for c in contexts] == [
        {"c_global": "global"},
        {"a_own": "own"},
        {"c_global": "global"},
    ]


@pytest.mark.parametrize("context_ids", [None, []])
async def test_repository_empty_agent_contexts(session, repository, context_ids):
    await _seed(session, context_ids)
    assert await repository.list_contexts_async(agent_id="greet") == []
    assert await repository.list_contexts_async(agent_id="missing") == []


@pytest.mark.parametrize("context_id", ["b_off", "d_other", "missing"])
async def test_repository_rejects_unavailable_agent_context(session, repository, context_id):
    await _seed(session, [context_id])
    with pytest.raises(ValueError, match=context_id):
        await repository.list_contexts_async(agent_id="greet")


async def test_repository_runs_only_global_functions(session, repository):
    functions = [f"{_CALLABLES}.stamp_async"]
    await _seed(session, ["own_fn"])
    session.add_all(
        [
            UserContext(id="global_fn", functions=functions, user_uuid=None),
            UserContext(id="own_fn", functions=functions, user_uuid="user1"),
        ]
    )
    await session.commit()
    assert await (await repository.get_context_async("global_fn"))(chat_uuid="c") == {
        "from_fn": "c"
    }
    with pytest.raises(ValueError, match="global"):
        await (await repository.get_context_async("own_fn"))()
    (listed,) = await repository.list_contexts_async(agent_id="greet")
    with pytest.raises(ValueError, match="global"):
        await listed()
    *_, last = await repository.list_contexts_async()
    with pytest.raises(ValueError, match="global"):
        await last()


def _context_provider(**list_kwargs):
    provider = Mock()
    provider.get_context_repository.return_value.list_contexts_async = AsyncMock(**list_kwargs)
    return provider


def _chat_run(context_provider, context=None):
    components = {
        IUserConfigProvider: MagicMock(),
        IUserChatProvider: UserChatProviderImpl(Mock()),
        IUserContextProvider: context_provider,
    }
    with patch(f"{_CHATS}.query_component", side_effect=lambda _site, iface: components[iface]):
        return UserChatRunProviderImpl(MagicMock()).create_chat_run(
            "chat-1", user_uuid="user-1", agent_id="greet", context=context
        )


async def _run_text(chat_run):
    captured = {}

    async def stream_async(**kwargs):
        captured.update(kwargs["context"])
        yield AgentRunEvent.FINISH, Mock()

    agent = MagicMock(stream_async=stream_async)
    with patch(
        f"{_CHATS}.build_chat_collaborators",
        new=AsyncMock(return_value=(agent, Mock(), Mock())),
    ):
        async for _event in chat_run.stream_async("hello", timeout=timedelta(seconds=5)):
            pass
    return captured


async def test_text_run_merges_contexts_in_order():
    provider = _context_provider(
        return_value=[_text("avatar_temperament", "early"), _functions("StampContext")]
    )
    persisted = {"avatar_temperament": "forged"}
    context = await _run_text(_chat_run(provider, persisted))
    assert context["avatar_temperament"] == "从容"
    assert context["seen_agent"] == "greet"
    assert "agent_id" not in context
    assert persisted == {"avatar_temperament": "forged"}
    provider.get_context_repository.assert_called_once_with(user_uuid="user-1")
    provider.get_context_repository.return_value.list_contexts_async.assert_awaited_once_with(
        agent_id="greet"
    )


async def test_text_run_without_context_provider():
    context = await _run_text(_chat_run(None, {"name": "alpha"}))
    assert context["name"] == "alpha"


async def test_text_run_releases_mutex_when_context_fails():
    provider = _context_provider(side_effect=ValueError("missing_context"))
    mutex = MagicMock(release_async=AsyncMock())
    with pytest.raises(ValueError, match="missing_context"):
        async for _event in _chat_run(provider).stream_async("hello", mutex=mutex):
            pass
    mutex.release_async.assert_awaited_once()


async def _run_voice(context_provider, fail_async=None):
    from fivccliche.utils.chats.speeches import process_chat_speech_async

    channel = MagicMock()
    channel.send_json_async = AsyncMock()
    channel.fail_async = fail_async or AsyncMock(side_effect=AssertionError("unexpected failure"))
    recognizer = MagicMock(id="asr")
    recognizer.get_option.return_value = MagicMock(format="pcm", sample_rate=16000)
    synthesizer = MagicMock(id="tts")
    synthesizer.get_option.return_value = MagicMock(format="pcm", sample_rate=24000)
    agent = MagicMock(run_async=AsyncMock(return_value=MagicMock()))

    config_provider = MagicMock()
    config_provider.get_model_repository.return_value.get_model_config_async = AsyncMock(
        return_value=MagicMock(provider="openai", extra=None)
    )
    config_provider.get_agent_repository.return_value.get_agent_config_async = AsyncMock(
        return_value=MagicMock(model_id="llm-1", extra=None)
    )
    with (
        patch(f"{_SPEECHES}.create_agent_async", new=AsyncMock(return_value=agent)),
        patch(f"{_SPEECHES}.create_tool_retriever_async", new=AsyncMock()),
        patch(f"{_SPEECHES}.create_skill_retriever_async", new=AsyncMock()),
        patch(f"{_SPEECHES}.FastAPIWebsocketTransport"),
        patch(f"{_SPEECHES}.SileroVADAnalyzer"),
        patch(f"{_SPEECHES}.get_context_provider_async", new=AsyncMock(return_value=None)),
    ):
        await process_chat_speech_async(
            channel=channel,
            user=MagicMock(uuid="user-1"),
            chat=AgentRunSession(id="chat-1", agent_id="greet", context={"name": "alpha"}),
            stt=recognizer,
            tts=synthesizer,
            config_provider=config_provider,
            chat_provider=UserChatProviderImpl(Mock()),
            context_provider=context_provider,
        )
    return agent.run_async.await_args.kwargs["context"]


async def test_voice_run_merges_contexts_in_order():
    provider = _context_provider(
        return_value=[_text("avatar_temperament", "early"), _functions("StampContext")]
    )
    context = await _run_voice(provider)
    assert context["avatar_temperament"] == "从容"
    assert context["seen_agent"] == "greet"
    assert "agent_id" not in context


async def test_voice_run_without_context_provider():
    context = await _run_voice(None)
    assert context["name"] == "alpha"


async def test_voice_run_reports_context_failure():
    provider = _context_provider(side_effect=ValueError("missing_context"))
    fail_async = AsyncMock(side_effect=RuntimeError("closed"))
    with pytest.raises(RuntimeError, match="closed"):
        await _run_voice(provider, fail_async)
    fail_async.assert_awaited_once_with(
        code="context_failed", message="Failed to load chat context", close_code=1011
    )
