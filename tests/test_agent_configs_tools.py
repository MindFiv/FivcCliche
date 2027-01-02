"""Unit tests for speech function tools."""

import base64
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fivcplayground.speeches import SpeechRecognizeEvent, SpeechRecognizeOption

from fivccliche.modules.agent_configs.tools import SpeechTranscribe

USER_UUID = "user-alice"
AUDIO_B64 = base64.b64encode(b"\x00\x01").decode("ascii")


def _mock_asr(
    *,
    model_type: str = "dashscope",
    model: str = "qwen3-asr-flash",
    api_key: str = "sk-x",
    base_url: str | None = None,
):
    asr = MagicMock(id="voice")
    asr.model_type = model_type
    asr.model = model
    asr.api_key = api_key
    asr.base_url = base_url
    return asr


@asynccontextmanager
async def _fake_session():
    yield MagicMock()


class TestSpeechTranscribe:
    @pytest.mark.asyncio
    async def test_raises_without_user_uuid(self):
        tool = SpeechTranscribe()
        with pytest.raises(ValueError, match="No user_uuid specified"):
            await tool(data_b64=AUDIO_B64)

    @pytest.mark.asyncio
    async def test_raises_when_asr_config_missing(self):
        tool = SpeechTranscribe(user_uuid=USER_UUID)
        with (
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_db_session_context_async",
                _fake_session,
            ),
            patch(
                "fivccliche.modules.agent_configs.services.speeches.utils.get_user_scoped_async",
                new=AsyncMock(return_value=None),
            ) as get_asr,
        ):
            with pytest.raises(ValueError, match="No speech provider specified"):
                await tool(data_b64=AUDIO_B64)
        assert get_asr.await_args.kwargs["config_id"] == "default"

    @pytest.mark.asyncio
    async def test_ignores_is_superuser_from_context(self):
        tool = SpeechTranscribe(user_uuid=USER_UUID, is_superuser=True)
        with (
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_db_session_context_async",
                _fake_session,
            ),
            patch(
                "fivccliche.modules.agent_configs.services.speeches.utils.get_user_scoped_async",
                new=AsyncMock(return_value=None),
            ) as get_asr,
        ):
            with pytest.raises(ValueError, match="No speech provider specified"):
                await tool(data_b64=AUDIO_B64)
        assert get_asr.await_args.kwargs["filters"].fields[0].is_superuser is False

    @pytest.mark.asyncio
    async def test_raises_when_user_speech_provider_missing(self):
        tool = SpeechTranscribe(user_uuid=USER_UUID)
        with patch(
            "fivccliche.modules.agent_configs.tools.get_user_speech_provider_async",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(ValueError, match="No speech provider specified"):
                await tool(data_b64=AUDIO_B64)

    @pytest.mark.asyncio
    async def test_raises_when_provider_missing(self):
        tool = SpeechTranscribe(user_uuid=USER_UUID)
        with (
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_db_session_context_async",
                _fake_session,
            ),
            patch(
                "fivccliche.modules.agent_configs.services.speeches.utils.get_user_scoped_async",
                new=AsyncMock(return_value=_mock_asr()),
            ),
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_speech_provider_async",
                new=AsyncMock(return_value=None),
            ),
        ):
            with pytest.raises(ValueError, match="No speech provider specified"):
                await tool(data_b64=AUDIO_B64)

    @pytest.mark.asyncio
    async def test_transcribes_last_final_event(self):
        captured: dict = {}

        async def stream_async(audio):
            captured["audio"] = audio
            yield SpeechRecognizeEvent(type="final", text="hello", language="zh")

        recognizer = MagicMock()
        recognizer.stream_async = stream_async
        recognizer.__aenter__ = AsyncMock(return_value=recognizer)
        recognizer.__aexit__ = AsyncMock(return_value=None)

        async def get_recognizer(options=None, **kwargs):
            captured["options"] = options
            captured["recognizer_kwargs"] = kwargs
            return recognizer

        provider = MagicMock()
        provider.get_recognizer = get_recognizer
        get_provider = AsyncMock(return_value=provider)
        asr = _mock_asr(model_type="dashscope_realtime", model="rt-model", api_key="sk-rt")
        tool = SpeechTranscribe(user_uuid=USER_UUID, asr_id="voice")
        with (
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_db_session_context_async",
                _fake_session,
            ),
            patch(
                "fivccliche.modules.agent_configs.services.speeches.utils.get_user_scoped_async",
                new=AsyncMock(return_value=asr),
            ) as get_asr,
            patch(
                "fivccliche.modules.agent_configs.services.speeches.get_speech_provider_async",
                new=get_provider,
            ),
        ):
            result = await tool(data_b64=AUDIO_B64, language="zh")

        payload = json.loads(result)
        assert payload == {"text": "hello", "language": "zh"}
        assert captured["audio"] == b"\x00\x01"
        options = captured["options"]
        assert isinstance(options, SpeechRecognizeOption)
        assert options.language == "zh"
        assert captured["recognizer_kwargs"]["api_key"] == "sk-rt"
        assert captured["recognizer_kwargs"]["model"] == "rt-model"
        get_provider.assert_awaited_once_with("dashscope_realtime")
        assert get_asr.await_args.kwargs["config_id"] == "voice"
        recognizer.__aexit__.assert_awaited()


def test_persisted_builtin_paths_resolve_after_move():
    from fivcplayground.utils.types.callables import DynamicCallable
    from importlib import import_module

    from fivccliche.modules.agent_configs.models import UserTool
    from fivccliche.modules.agent_configs.tools import ImageGenerate

    row = UserTool(
        id="builtins",
        transport="function",
        functions=[
            "fivccliche.modules.agent_chats.tools.SpeechTranscribe",
            "third_party.tools.Custom",
            "fivccliche.modules.agent_chats.tools.ImageGenerate",
        ],
    )
    paths = row.to_schema().functions
    assert paths[1] == "third_party.tools.Custom"
    for path, expected in ((paths[0], SpeechTranscribe), (paths[2], ImageGenerate)):
        module, name = path.rsplit(".", 1)
        assert getattr(import_module(module), name) is expected
        assert callable(DynamicCallable(path))
