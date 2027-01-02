"""Speech provider factories.

Recognition and synthesis types live in ``fivcplayground.speeches``.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import Any

from fivcglue import IComponent
from fivcplayground.speeches import (
    SpeechRecognizeOption,
    SpeechRecognizer,
    SpeechSynthesisOption,
    SpeechSynthesizer,
)


class ISpeechProvider(IComponent):
    """Factory for speech recognizers and synthesizers."""

    @abstractmethod
    async def get_recognizer(
        self,
        options: SpeechRecognizeOption | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> SpeechRecognizer:
        """Create a recognizer.

        ``api_key``, ``model``, and ``base_url`` are caller-supplied values,
        typically loaded from a database config row. Realtime implementations
        open the vendor session in ``__aenter__``.
        """

    @abstractmethod
    async def get_synthesizer(
        self,
        options: SpeechSynthesisOption | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> SpeechSynthesizer:
        """Create a synthesizer when the provider supports TTS."""


class IUserASRRepository(IComponent):
    """Read-only access to a user's speech recognizers."""

    @abstractmethod
    async def get_recognizer_async(
        self,
        asr_id: str,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> SpeechRecognizer | None:
        """Return a recognizer by id, or None when unavailable.

        Raises ``RuntimeError`` when the backing ``ISpeechProvider`` is missing,
        and ``SpeechError`` when the instance cannot be built.
        """

    @abstractmethod
    async def list_recognizers_async(
        self,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> list[SpeechRecognizer]:
        """List usable recognizers built with ``options``.

        Entries that cannot be built are skipped. ``skip`` and ``limit`` page
        through stored entries.
        """


class IUserTTSRepository(IComponent):
    """Read-only access to a user's speech synthesizers."""

    @abstractmethod
    async def get_synthesizer_async(
        self,
        tts_id: str,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> SpeechSynthesizer | None:
        """Return a synthesizer by id, or None when unavailable.

        Raises ``RuntimeError`` when the backing ``ISpeechProvider`` is missing,
        and ``SpeechError`` when the instance cannot be built.
        """

    @abstractmethod
    async def list_synthesizers_async(
        self,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> list[SpeechSynthesizer]:
        """List usable synthesizers built with ``options``.

        Entries that cannot be built are skipped. ``skip`` and ``limit`` page
        through stored entries.
        """


class IUserSpeechProvider(IComponent):
    """Factory for user-scoped speech repositories."""

    @abstractmethod
    def get_asr_repository(self, user_uuid: str | None = None, **kwargs) -> IUserASRRepository:
        """Get the user ASR repository."""

    @abstractmethod
    def get_tts_repository(self, user_uuid: str | None = None, **kwargs) -> IUserTTSRepository:
        """Get the user TTS repository."""
