"""Bound HTTP response sizes before decoding vendor payloads."""

from typing import Any

import httpx

from fivccliche.services.interfaces.agent_images import ImageProviderError


async def read_response(
    client: httpx.AsyncClient, method: str, url: str | httpx.URL, limit: int, **kwargs: Any
) -> bytes:
    async with client.stream(method, url, **kwargs) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > limit:
                raise ImageProviderError("Image response too large")
            data.extend(chunk)
        return bytes(data)
