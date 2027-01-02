"""Tests for the user speech repository."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from fivcplayground.speeches import SpeechError, SpeechRecognizeOption, SpeechSynthesisOption

from fivccliche.modules.agent_chats.routers import VoiceSetupError, _load_realtime_voice_setup
from fivccliche.modules.agent_configs.models import UserASR, UserTTS
from fivccliche.modules.agent_configs.services.speeches import UserSpeechProviderImpl
from fivccliche.modules.users.models import User
from fivccliche.services.interfaces.agent_speeches import IUserSpeechProvider
from fivccliche.utils import deps

_MODULE = "fivccliche.modules.agent_configs.services.speeches"


@pytest.fixture
async def provider(session):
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
    for model in (UserASR, UserTTS):
        for config_id, owner, model_type in (
            ("own", "user1", "dashscope_realtime"),
            ("global", None, "dashscope_realtime"),
            ("other", "user2", "dashscope_realtime"),
            ("batch", "user1", "dashscope"),
        ):
            session.add(
                model(
                    id=config_id,
                    user_uuid=owner,
                    model=f"voice-{config_id}",
                    api_key="fixture-only",
                    base_url="https://example.test",
                    model_type=model_type,
                )
            )
    await session.commit()

    @asynccontextmanager
    async def override_ctx(*_args, **_kwargs):
        yield session

    with patch(f"{_MODULE}.get_db_session_context_async", override_ctx):
        yield UserSpeechProviderImpl(Mock())


@pytest.fixture
def vendor():
    vendor = MagicMock(get_recognizer=AsyncMock(), get_synthesizer=AsyncMock())
    with patch(f"{_MODULE}.get_speech_provider_async", new=AsyncMock(return_value=vendor)) as get:
        vendor.lookup = get
        yield vendor


async def test_registered_user_speech_provider():
    assert isinstance(await deps.get_user_speech_provider_async(), IUserSpeechProvider)


async def test_repository_visibility(provider, vendor):
    asr = provider.get_asr_repository(user_uuid="user1")
    tts = provider.get_tts_repository(user_uuid="user1")
    for config_id in ("own", "global"):
        assert await asr.get_recognizer_async(config_id) is not None
        assert await tts.get_synthesizer_async(config_id) is not None
    for config_id in ("other", "missing"):
        assert await asr.get_recognizer_async(config_id) is None
        assert await tts.get_synthesizer_async(config_id) is None


async def test_get_forwards_stored_credentials(provider, vendor):
    asr = provider.get_asr_repository(user_uuid="user1")
    tts = provider.get_tts_repository(user_uuid="user1")
    asr_options = SpeechRecognizeOption(language="zh")
    tts_options = SpeechSynthesisOption(voice="v")

    assert await asr.get_recognizer_async("own", asr_options) is vendor.get_recognizer.return_value
    assert (
        await tts.get_synthesizer_async("own", tts_options) is vendor.get_synthesizer.return_value
    )
    credentials = {
        "api_key": "fixture-only",
        "model": "voice-own",
        "base_url": "https://example.test",
        "id": "own",
    }
    vendor.lookup.assert_awaited_with("dashscope_realtime")
    vendor.get_recognizer.assert_awaited_once_with(asr_options, **credentials)
    vendor.get_synthesizer.assert_awaited_once_with(tts_options, **credentials)


async def test_get_errors(provider, vendor):
    asr = provider.get_asr_repository(user_uuid="user1")
    tts = provider.get_tts_repository(user_uuid="user1")

    await asr.get_recognizer_async("batch")
    vendor.lookup.assert_awaited_with("dashscope")

    vendor.get_recognizer.side_effect = SpeechError("vendor")
    with pytest.raises(SpeechError):
        await asr.get_recognizer_async("batch")

    vendor.lookup.return_value = None
    with pytest.raises(RuntimeError, match="not mounted"):
        await asr.get_recognizer_async("batch")
    with pytest.raises(RuntimeError, match="not mounted"):
        await tts.get_synthesizer_async("batch")


@pytest.mark.parametrize(
    ("factory", "method", "create"),
    [
        ("get_asr_repository", "list_recognizers_async", "get_recognizer"),
        ("get_tts_repository", "list_synthesizers_async", "get_synthesizer"),
    ],
)
async def test_list_returns_usable_instances(provider, vendor, factory, method, create):
    async def build(options=None, **kwargs):
        return kwargs["id"]

    getattr(vendor, create).side_effect = build
    listing = getattr(getattr(provider, factory)(user_uuid="user1"), method)

    assert await listing() == ["batch", "global", "own"]
    assert await listing(skip=1, limit=1) == ["global"]

    vendor.lookup.side_effect = lambda name: None if name == "dashscope" else vendor
    assert await listing() == ["global", "own"]

    getattr(vendor, create).side_effect = SpeechError("empty key")
    assert await listing() == []


async def test_superuser_cannot_use_other_users_speech(provider, vendor):
    admin = MagicMock(uuid="admin", is_superuser=True)
    with patch(
        "fivccliche.utils.deps.get_user_speech_provider_async",
        new=AsyncMock(return_value=provider),
    ):
        with pytest.raises(VoiceSetupError) as exc_info:
            await _load_realtime_voice_setup(admin, {"stt_id": "other", "tts_id": "global"})
        assert exc_info.value.code == "asr_not_found"
        with pytest.raises(VoiceSetupError) as exc_info:
            await _load_realtime_voice_setup(admin, {"stt_id": "global", "tts_id": "other"})
        assert exc_info.value.code == "tts_not_found"


async def test_voice_setup_accepts_non_realtime_configs(provider, vendor):
    with patch(
        "fivccliche.utils.deps.get_user_speech_provider_async",
        new=AsyncMock(return_value=provider),
    ):
        opened = await _load_realtime_voice_setup(
            MagicMock(uuid="user1"), {"stt_id": "batch", "tts_id": "batch"}
        )
    assert opened == (vendor.get_recognizer.return_value, vendor.get_synthesizer.return_value)
    assert [call.args[0] for call in vendor.lookup.await_args_list] == ["dashscope", "dashscope"]
