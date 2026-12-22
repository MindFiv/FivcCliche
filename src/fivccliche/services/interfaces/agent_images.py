"""Streaming image-generation contracts, independent of HTTP and storage."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from fivcglue import IComponent


@dataclass(frozen=True)
class ImageOptions:
    """Generation options held by one configured image generator."""

    aspect_ratio: str = "1:1"
    count: int = 1
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageGenerationEvent:
    """Provider progress or one completed encoded image."""

    type: Literal["progress", "image"]
    image: bytes | None = field(default=None, repr=False)
    progress: int | None = None
    message: str | None = None


class ImageProviderError(RuntimeError):
    """A vendor failed to produce valid images. Never include vendor payloads."""


class IImageGenerator(ABC):
    """One configured generation session; it does not know about file storage."""

    @abstractmethod
    def get_option(self) -> ImageOptions:
        """Return the options bound to this generator."""

    @abstractmethod
    def stream_async(self, prompt: str) -> AsyncIterator[ImageGenerationEvent]:
        """Yield provider progress when available and one image event per result."""


class IImageProvider(IComponent):
    """Factory for platform-specific image generators."""

    @abstractmethod
    async def get_generator(
        self,
        options: ImageOptions | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: object,
    ) -> IImageGenerator:
        """Create a generator with platform credentials, model, and options."""
