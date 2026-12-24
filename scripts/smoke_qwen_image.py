"""Run once with `.venv/bin/python scripts/smoke_qwen_image.py` (billable)."""

import asyncio
import logging
import os
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import dotenv_values
from PIL import Image

from fivccliche.services.implements.agent_images.dashscope import DashScopeImageProvider
from fivccliche.services.interfaces.agent_images import ImageOptions, ImageProviderError

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://llm-pbm19qg9671grxpg.cn-beijing.maas.aliyuncs.com"
PROMPT = "一只白兔坐在月牙上。深蓝夜空中有三颗金色的星星。水彩插画。方形构图。无文字。"


async def main() -> None:
    key = os.getenv("DASHSCOPE_API_KEY") or dotenv_values(ROOT / ".env", interpolate=False).get(
        "DASHSCOPE_API_KEY"
    )
    if not key or not key.strip():
        raise SystemExit("Set DASHSCOPE_API_KEY in the environment or project .env first.")
    generator = await DashScopeImageProvider().get_generator(
        ImageOptions(count=1, aspect_ratio="1:1"),
        api_key=key.strip(),
        model="qwen-image-3.0",
        base_url=ORIGIN,
    )
    try:
        async for event in generator.stream_async(PROMPT):
            if event.type == "progress":
                if event.message in ("PENDING", "RUNNING"):
                    print(event.message, flush=True)
                continue
            if not event.image:
                break
            with Image.open(BytesIO(event.image), formats=("PNG", "JPEG", "WEBP")) as image:
                image.load()
                extension = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[image.format]
                size = image.size
            path = ROOT / ".tmp" / f"qwen-image-smoke-{uuid4().hex}.{extension}"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(event.image)
            print(f"{size[0]} x {size[1]}: {path}")
            return
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"DashScope/OSS returned HTTP {exc.response.status_code}.") from None
    except ImageProviderError as exc:
        # Provider contract: messages are sanitized and never include vendor payloads.
        raise SystemExit(f"Qwen image smoke test failed: {exc}.") from None
    except (httpx.RequestError, TimeoutError, OSError, ValueError) as exc:
        raise SystemExit(f"Qwen image smoke test failed: {type(exc).__name__}.") from None
    raise SystemExit("No image returned.")


if __name__ == "__main__":
    # HTTP access/debug logs can include signed download URLs.
    logging.disable(logging.CRITICAL)
    asyncio.run(main())
