"""Runtime speech objects backed by ``UserASR`` and ``UserTTS`` rows.

Every user, including superusers, sees only their own and global rows.
"""

from typing import Any, Generic, TypeVar

from fivcglue import IComponentSite
from fivcplayground.speeches import (
    SpeechError,
    SpeechRecognizeOption,
    SpeechRecognizer,
    SpeechSynthesisOption,
    SpeechSynthesizer,
)

from fivccliche.services.interfaces.agent_speeches import (
    ISpeechProvider,
    IUserASRRepository,
    IUserSpeechProvider,
    IUserTTSRepository,
)
from fivccliche.utils.deps import get_db_session_context_async, get_speech_provider_async

from .. import models, utils
from ..filters import UserScopedReadableFilterSet

_TSpeech = TypeVar("_TSpeech", SpeechRecognizer, SpeechSynthesizer)


class _UserSpeechRepository(Generic[_TSpeech]):
    """Shared lookup and construction for ASR and TTS repositories."""

    _model: Any

    def __init__(self, user_uuid: str):
        self.user_uuid = user_uuid

    async def _create_async(self, provider: ISpeechProvider, row: Any, options: Any) -> _TSpeech:
        raise NotImplementedError

    async def _get_async(self, config_id: str, options: Any) -> _TSpeech | None:
        async with get_db_session_context_async() as db_session:
            row = await utils.get_user_scoped_async(
                db_session,
                self._model,
                filters=UserScopedReadableFilterSet(
                    self._model.user_uuid, self.user_uuid, is_superuser=False
                ),
                config_id=config_id,
            )
        if row is None:
            return None
        provider = await get_speech_provider_async(row.model_type)
        if provider is None:
            raise RuntimeError(f"speech provider {row.model_type} is not mounted")
        return await self._create_async(provider, row, options)

    async def _list_async(self, options: Any, skip: int, limit: int) -> list[_TSpeech]:
        async with get_db_session_context_async() as db_session:
            rows = await utils.list_user_scoped_async(
                db_session,
                self._model,
                filters=UserScopedReadableFilterSet(
                    self._model.user_uuid, self.user_uuid, is_superuser=False
                ),
                skip=skip,
                limit=limit,
            )
        instances: list[_TSpeech] = []
        for row in rows:
            provider = await get_speech_provider_async(row.model_type)
            if provider is None:
                continue
            try:
                instances.append(await self._create_async(provider, row, options))
            except SpeechError:
                continue
        return instances


class UserASRRepositoryImpl(_UserSpeechRepository[SpeechRecognizer], IUserASRRepository):
    _model = models.UserASR

    async def _create_async(
        self, provider: ISpeechProvider, row: Any, options: Any
    ) -> SpeechRecognizer:
        return await provider.get_recognizer(
            options, api_key=row.api_key, model=row.model, base_url=row.base_url, id=row.id
        )

    async def get_recognizer_async(
        self,
        asr_id: str,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> SpeechRecognizer | None:
        return await self._get_async(asr_id, options)

    async def list_recognizers_async(
        self,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> list[SpeechRecognizer]:
        return await self._list_async(options, kwargs.get("skip", 0), kwargs.get("limit", 100))


class UserTTSRepositoryImpl(_UserSpeechRepository[SpeechSynthesizer], IUserTTSRepository):
    _model = models.UserTTS

    async def _create_async(
        self, provider: ISpeechProvider, row: Any, options: Any
    ) -> SpeechSynthesizer:
        return await provider.get_synthesizer(
            options, api_key=row.api_key, model=row.model, base_url=row.base_url, id=row.id
        )

    async def get_synthesizer_async(
        self,
        tts_id: str,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> SpeechSynthesizer | None:
        return await self._get_async(tts_id, options)

    async def list_synthesizers_async(
        self,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> list[SpeechSynthesizer]:
        return await self._list_async(options, kwargs.get("skip", 0), kwargs.get("limit", 100))


class UserSpeechProviderImpl(IUserSpeechProvider):
    """User speech provider implementation."""

    def __init__(self, component_site: IComponentSite, **kwargs):
        self.component_site = component_site

    def get_asr_repository(self, user_uuid: str | None = None, **kwargs) -> IUserASRRepository:
        assert user_uuid is not None, "user_uuid is required"
        return UserASRRepositoryImpl(user_uuid=user_uuid)

    def get_tts_repository(self, user_uuid: str | None = None, **kwargs) -> IUserTTSRepository:
        assert user_uuid is not None, "user_uuid is required"
        return UserTTSRepositoryImpl(user_uuid=user_uuid)
