"""Generate private image outputs and store them outside the provider domain."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from datetime import datetime, timezone
from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image

from fivccliche.modules.storages.models import StorageFile
from fivccliche.modules.storages.schemas import MAX_FILE_BYTES, StorageStatus
from fivccliche.modules.storages.utils import transition_storage_file_status_async
from fivccliche.services.interfaces.agent_images import (
    ImageOptions,
    ImageProviderError,
)
from fivccliche.services.interfaces.storages import IStorageProvider, StorageError
from fivccliche.utils import deps

from fivccliche.modules.agent_configs import schemas, utils as config_utils

IMAGE_SSE_HEARTBEAT_SECONDS = 15.0


def _inspect_image(data: bytes) -> schemas.GeneratedImage:
    if not data or len(data) > MAX_FILE_BYTES:
        raise ImageProviderError("Invalid image size")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > 16_777_216 or bool(
                getattr(image, "is_animated", False)
            ):
                raise ImageProviderError("Unsupported image dimensions or animation")
            image.load()
            return schemas.GeneratedImage(
                file_uuid=str(uuid4()),
                content_type={"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(
                    image.format or "", "application/octet-stream"
                ),
                width=image.width,
                height=image.height,
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageProviderError("Invalid image data") from exc


async def stream_images_async(
    user_uuid: str,
    request: schemas.ImageRequest,
    storage_provider: IStorageProvider | None,
    *,
    image_id: str = "default",
    config_uuid: str | None = None,
) -> AsyncIterator[dict[str, object]]:
    """Relay generator events, store final bytes, then emit authorized file references."""
    try:
        async with deps.get_db_session_context_async() as session:
            config = await config_utils.resolve_image_config_async(
                session, user_uuid, image_id=image_id, config_uuid=config_uuid
            )
            if config is None:
                raise ValueError("Image config not found")
            prefix = request.key_prefix or config.key_prefix
            model_type = config.model_type
            model = config.model
            api_key = config.api_key
            base_url = config.base_url
            extra = config.extra

        provider = await deps.get_image_provider_async(model_type)
        if provider is None:
            raise RuntimeError("Image provider not configured")
        if storage_provider is None:
            raise RuntimeError("Image storage not configured")
        storage = storage_provider.get_storage(key_prefix=f"users/{user_uuid}")
        if storage is None:
            raise RuntimeError("Image storage not configured")
        options = ImageOptions(
            aspect_ratio=request.aspect_ratio,
            count=request.count,
            extra=extra,
        )

        yield {"event": "progress", "info": {"phase": "starting"}}
        async with asyncio.timeout(240):
            generator = await provider.get_generator(
                options,
                api_key=api_key,
                model=model,
                base_url=base_url,
            )
            outputs: list[bytes] = []
            async for event in generator.stream_async(request.prompt):
                if event.type == "progress":
                    yield {
                        "event": "progress",
                        "info": {
                            "phase": "generating",
                            "progress": event.progress,
                            "message": event.message,
                        },
                    }
                elif event.type == "image" and event.image is not None:
                    outputs.append(event.image)
            if len(outputs) != request.count:
                raise ImageProviderError("Unexpected image count")
            metadata = [await asyncio.to_thread(_inspect_image, data) for data in outputs]
            rows = [
                StorageFile(
                    uuid=image.file_uuid,
                    user_uuid=user_uuid,
                    object_key=f"{prefix}/{image.file_uuid}",
                    name=f"{image.file_uuid}.{image.content_type.split('/')[-1]}",
                    content_type=image.content_type,
                    byte_size=len(data),
                    status=StorageStatus.PENDING,
                )
                for image, data in zip(metadata, outputs, strict=True)
            ]

            yield {"event": "progress", "info": {"phase": "storing"}}
            async with deps.get_db_session_context_async() as session:
                session.add_all(rows)
                await session.commit()

            etags = {}
            async with httpx.AsyncClient(timeout=45) as client:
                for row, data in zip(rows, outputs, strict=True):
                    link = await storage.upload_async(row.object_key, row.content_type)
                    response = await client.request(
                        link.method, link.url, headers=link.headers, content=data
                    )
                    response.raise_for_status()
                    head = await storage.peek_async(row.object_key)
                    if (
                        not head
                        or head.byte_size != row.byte_size
                        or head.content_type != row.content_type
                    ):
                        raise StorageError("Image verification failed")
                    etags[row.uuid] = head.etag

            async with deps.get_db_session_context_async() as session:
                for uid, etag in etags.items():
                    if not await transition_storage_file_status_async(
                        session,
                        file_uuid=uid,
                        user_uuid=user_uuid,
                        target=StorageStatus.READY,
                        current_statuses=(StorageStatus.PENDING,),
                        values={"etag": etag, "completed_at": datetime.now(timezone.utc)},
                    ):
                        raise StorageError("Image no longer pending")
                await session.commit()
            yield {
                "event": "complete",
                "info": schemas.ImageResult(images=metadata).model_dump(mode="json"),
            }
    except TimeoutError:
        yield {"event": "error", "info": {"message": "Image generation timed out"}}
    except ValueError as exc:
        yield {"event": "error", "info": {"message": str(exc)}}
    except (RuntimeError, ImageProviderError, httpx.HTTPError, StorageError):
        yield {"event": "error", "info": {"message": "Image generation or storage failed"}}


async def stream_image_sse_async(
    events: AsyncIterator[dict[str, object]],
    *,
    heartbeat_seconds: float | None = None,
) -> AsyncIterator[str]:
    """Yield SSE data frames and emit comment keepalives while the source is idle."""
    interval = IMAGE_SSE_HEARTBEAT_SECONDS if heartbeat_seconds is None else heartbeat_seconds
    iterator = events.__aiter__()

    async def next_event() -> dict[str, object]:
        return await anext(iterator)

    pending: asyncio.Task[dict[str, object]] = asyncio.create_task(next_event())
    try:
        while True:
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if pending not in done:
                yield ": keepalive\n\n"
                continue
            try:
                event = pending.result()
            except StopAsyncIteration:
                return
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            pending = asyncio.create_task(next_event())
    finally:
        if not pending.done():
            pending.cancel()
            with suppress(asyncio.CancelledError):
                await pending
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            await aclose()


async def generate_images_async(
    user_uuid: str,
    request: schemas.ImageRequest,
    storage_provider: IStorageProvider | None,
    *,
    image_id: str = "default",
    config_uuid: str | None = None,
) -> schemas.ImageResult:
    """Consume the shared event stream for a non-HTTP caller such as an Agent tool."""
    async for event in stream_images_async(
        user_uuid,
        request,
        storage_provider,
        image_id=image_id,
        config_uuid=config_uuid,
    ):
        if event["event"] == "error":
            info = event["info"]
            raise RuntimeError(
                info["message"] if isinstance(info, dict) else "Image generation failed"
            )
        if event["event"] == "complete":
            info = event["info"]
            return schemas.ImageResult.model_validate(info)
    raise RuntimeError("Image generation ended without a result")
