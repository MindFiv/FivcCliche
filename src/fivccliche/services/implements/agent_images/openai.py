"""OpenAI GPT Image generator and provider factory."""

import base64
import binascii
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import ClassVar

import httpx
from fivcglue import IComponentSite

from fivccliche.services.interfaces.agent_images import (
    IImageGenerator,
    IImageProvider,
    ImageGenerationEvent,
    ImageInput,
    ImageOptions,
    ImageProviderError,
)

from .utils import read_response


@dataclass
class _OpenAIImageGenerator(IImageGenerator):
    options: ImageOptions
    api_key: str = field(repr=False)
    model: str
    base_url: str
    sizes: ClassVar[dict[str, str]] = {
        "1:1": "1024x1024",
        "3:2": "1536x1024",
        "2:3": "1024x1536",
    }

    def get_option(self) -> ImageOptions:
        return self.options

    async def stream_async(
        self, prompt: str, *, images: tuple[ImageInput, ...] = ()
    ) -> AsyncIterator[ImageGenerationEvent]:
        if images:
            raise ValueError("OpenAI image references are not supported by this adapter")
        if self.options.aspect_ratio not in self.sizes:
            raise ValueError("Unsupported OpenAI aspect ratio")
        if self.options.extra.keys() - {"quality"} or self.options.extra.get(
            "quality", "auto"
        ) not in ("auto", "low", "medium", "high"):
            raise ValueError("Unsupported OpenAI image options")
        body = {
            "model": self.model,
            "prompt": prompt,
            "n": self.options.count,
            "size": self.sizes[self.options.aspect_ratio],
            **self.options.extra,
        }
        async with httpx.AsyncClient(timeout=180) as client:
            raw = await read_response(
                client,
                "POST",
                f"{self.base_url}/images/generations",
                self.options.count * 28 * 1024 * 1024,
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=body,
            )
        try:
            items = json.loads(raw)["data"]
            if not isinstance(items, list) or len(items) != self.options.count:
                raise ImageProviderError("Unexpected image count")
            outputs = [base64.b64decode(item["b64_json"], validate=True) for item in items]
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise ImageProviderError("Invalid OpenAI image response") from exc
        for output in outputs:
            yield ImageGenerationEvent(type="image", image=output)


class OpenAIImageProvider(IImageProvider):
    """Factory for OpenAI GPT Image generators."""

    def __init__(
        self, component_site: IComponentSite | None = None, *, base_urls: list[str] | None = None
    ):
        self.base_urls = base_urls or ["https://api.openai.com/v1"]

    async def get_generator(
        self,
        options: ImageOptions | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: object,
    ) -> IImageGenerator:
        base = (base_url or self.base_urls[0]).rstrip("/")
        if base not in self.base_urls:
            raise ValueError("Unsupported OpenAI base URL")
        return _OpenAIImageGenerator(
            options or ImageOptions(), api_key or "", model or "gpt-image-1", base
        )
