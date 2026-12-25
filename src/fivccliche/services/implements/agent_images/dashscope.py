"""Qwen text-to-image via the native DashScope HTTP API."""

import asyncio
import base64
import ipaddress
import json
import re
import socket
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx
from fivcglue import IComponentSite

from fivccliche.services.interfaces.agent_images import (
    IImageGenerator,
    IImageProvider,
    ImageGenerationEvent,
    ImageInput,
    ImageOptions,
    ImageProviderError,
    ImageURL,
)
from fivccliche.services.interfaces.storages import STORAGE_MAX_BYTES

from .utils import read_response

_SIZES = {
    "1:1": "2048*2048",
    "16:9": "2688*1536",
    "9:16": "1536*2688",
    "4:3": "2368*1728",
    "3:4": "1728*2368",
    "3:2": "1536*1024",
    "2:3": "1024*1536",
}
_WORKSPACE = re.compile(
    r"https://[a-zA-Z0-9-]+\.(?:cn-beijing|ap-southeast-1|us-east-1|eu-central-1|"
    r"ap-northeast-1|cn-hongkong)\.maas\.aliyuncs\.com"
)


def _parse_output(raw: bytes) -> dict[str, Any]:
    try:
        response = json.loads(raw)
        if isinstance(response, dict) and not response.get("code"):
            output = response.get("output")
            if isinstance(output, dict) and not output.get("code"):
                return output
    except ValueError as exc:
        raise ImageProviderError("Invalid DashScope image response") from exc
    raise ImageProviderError("DashScope image request failed")


def _image_urls(output: dict[str, Any], count: int) -> list[httpx.URL]:
    try:
        urls = [
            item["image"] for choice in output["choices"] for item in choice["message"]["content"]
        ]
        if len(urls) != count:
            raise ImageProviderError("Unexpected image count")
        parsed_urls = []
        for url in urls:
            if not isinstance(url, str):
                raise ImageProviderError("Invalid DashScope image URL")
            parsed = httpx.URL(url)
            if (
                parsed.scheme != "https"
                or parsed.port is not None
                or parsed.userinfo
                or not parsed.host
                or "%" in parsed.host
            ):
                raise ImageProviderError("Invalid DashScope image URL")
            parsed_urls.append(parsed)
    except (KeyError, TypeError, httpx.InvalidURL) as exc:
        raise ImageProviderError("Invalid DashScope image response") from exc
    return parsed_urls


async def _download_image(url: httpx.URL) -> bytes:
    # Resolve once and dial a numeric address. Never let the HTTP transport or
    # an environment proxy independently resolve the vendor-supplied hostname.
    hostname = url.raw_host.decode("ascii")
    try:
        records = await asyncio.get_running_loop().getaddrinfo(
            hostname, 443, type=socket.SOCK_STREAM
        )
    except (OSError, UnicodeError) as exc:
        raise ImageProviderError("Cannot resolve DashScope image host") from exc
    addresses = []
    for family, _, _, _, sockaddr in records:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            continue
        if isinstance(ip, ipaddress.IPv6Address) and (
            ip not in ipaddress.IPv6Network("2000::/3")
            or ip.sixtofour is not None
            or ip in ipaddress.IPv6Network("2001::/23")
            or ip in ipaddress.IPv6Network("3fff::/20")
        ):
            continue
        if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.IPv4Network("192.0.0.0/24"):
            continue
        addresses.append(str(ip))
    if not addresses:
        raise ImageProviderError("DashScope image host has no public address")
    # Isolate cookies and connection pooling from the API and other result hosts.
    async with httpx.AsyncClient(timeout=180, trust_env=False, follow_redirects=False) as client:
        for address in dict.fromkeys(addresses):
            try:
                return await read_response(
                    client,
                    "GET",
                    url.copy_with(host=address),
                    STORAGE_MAX_BYTES,
                    headers={"Host": url.netloc},
                    extensions={"sni_hostname": hostname},
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
    raise ImageProviderError("Cannot connect to DashScope image host")


@dataclass
class _DashScopeImageGenerator(IImageGenerator):
    options: ImageOptions
    api_key: str = field(repr=False)
    model: str
    base_url: str

    def get_option(self) -> ImageOptions:
        return self.options

    def _parameters(self) -> dict[str, object]:
        if self.options.aspect_ratio not in _SIZES:
            raise ValueError("Unsupported DashScope aspect ratio")
        if not 1 <= self.options.count <= 6:
            raise ValueError("Unsupported DashScope image count")
        extra = self.options.extra
        seed = extra.get("seed", 0)
        negative = extra.get("negative_prompt", "")
        if (
            extra.keys() - {"watermark", "prompt_extend", "seed", "negative_prompt"}
            or not isinstance(extra.get("watermark", False), bool)
            or not isinstance(extra.get("prompt_extend", True), bool)
            or type(seed) is not int
            or not 0 <= seed <= 2147483647
            or not isinstance(negative, str)
            or ("negative_prompt" in extra and self.model.startswith("qwen-image-2.1"))
        ):
            raise ValueError("Unsupported DashScope image options")
        return {"size": _SIZES[self.options.aspect_ratio], "n": self.options.count, **extra}

    async def stream_async(
        self, prompt: str, *, images: tuple[ImageInput, ...] = ()
    ) -> AsyncIterator[ImageGenerationEvent]:
        if images and not self.model.startswith("qwen-image-3.0"):
            raise ValueError("Image references require a Qwen Image 3.0 model")
        if len(images) > 3:
            raise ValueError("Qwen Image supports at most three reference images")
        content = []
        for image in images:
            if isinstance(image, ImageURL):
                value = image.url
            else:
                encoded = base64.b64encode(image.data).decode("ascii")
                value = f"data:{image.media_type};base64,{encoded}"
            content.append({"image": value})
        content.append({"text": prompt})
        body = {
            "model": self.model,
            "input": {"messages": [{"role": "user", "content": content}]},
            "parameters": self._parameters(),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        # Qwen Image 2.0 only exposes the synchronous multimodal endpoint.
        use_task = not self.model.startswith("qwen-image-2.0")
        service = "image-generation" if use_task else "multimodal-generation"
        url = f"{self.base_url}/api/v1/services/aigc/{service}/generation"
        async with httpx.AsyncClient(timeout=180, follow_redirects=False) as client:
            raw = await read_response(
                client,
                "POST",
                url,
                1024 * 1024,
                headers={**headers, "X-DashScope-Async": "enable"} if use_task else headers,
                json=body,
            )
            output = _parse_output(raw)
            if use_task:
                task_id = output.get("task_id")
                previous = None
                async with asyncio.timeout(180):
                    while output.get("task_status") != "SUCCEEDED":
                        status = output.get("task_status")
                        if status not in ("PENDING", "RUNNING"):
                            raise ImageProviderError("DashScope image task failed")
                        if not isinstance(task_id, str) or not re.fullmatch(
                            r"[A-Za-z0-9_-]+", task_id
                        ):
                            raise ImageProviderError("Invalid DashScope task ID")
                        if status != previous:
                            yield ImageGenerationEvent(type="progress", message=status)
                            previous = status
                        await asyncio.sleep(2)
                        raw = await read_response(
                            client,
                            "GET",
                            f"{self.base_url}/api/v1/tasks/{task_id}",
                            1024 * 1024,
                            headers=headers,
                        )
                        output = _parse_output(raw)
            for image_url in _image_urls(output, self.options.count):
                # Signed OSS links need no DashScope authorization header.
                data = await _download_image(image_url)
                if not data:
                    raise ImageProviderError("Empty DashScope image")
                yield ImageGenerationEvent(type="image", image=data)


class DashScopeImageProvider(IImageProvider):
    """Factory for Qwen Image generators."""

    def __init__(self, component_site: IComponentSite | None = None):
        pass

    async def get_generator(
        self,
        options: ImageOptions | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        **kwargs: object,
    ) -> IImageGenerator:
        raw = (base_url or "").strip()
        if not raw:
            base = "https://dashscope.aliyuncs.com"
        else:
            parsed = urlparse(raw)
            if parsed.scheme and parsed.netloc:
                base = f"{parsed.scheme}://{parsed.netloc}"
            else:
                base = raw.rstrip("/").removesuffix("/api/v1")
        if base not in (
            "https://dashscope.aliyuncs.com",
            "https://dashscope-intl.aliyuncs.com",
        ) and not _WORKSPACE.fullmatch(base):
            raise ValueError("Unsupported DashScope base URL")
        if not api_key:
            raise ValueError("DashScope API key is required")
        model = model or "qwen-image-3.0"
        if not re.fullmatch(
            r"qwen-image-(?:3\.0(?:-pro)?|2\.1-(?:pro|turbo)|2\.0(?:-pro)?)(?:-\d{4}-\d{2}-\d{2})?",
            model,
        ):
            raise ValueError("Unsupported DashScope image model")
        return _DashScopeImageGenerator(options or ImageOptions(), api_key, model, base)
