"""Generate private image outputs and store them outside the provider domain."""

import asyncio
import base64
from collections.abc import AsyncIterator
from io import BytesIO
from uuid import uuid4

import httpx
from PIL import Image

from fivccliche.modules.agent_configs import schemas
from fivccliche.modules.agent_configs import utils as config_utils
from fivccliche.services.interfaces.agent_images import (
    ImageBytes,
    ImageInput,
    ImageOptions,
    ImageProviderError,
    ImageURL,
)
from fivccliche.services.interfaces.storages import STORAGE_MAX_BYTES, StorageDownLink, StorageError
from fivccliche.utils import deps


def _inspect_image(data: bytes) -> tuple[str, int, int]:
    """Validate the actual encoded image and return its MIME type, width and height."""
    if not data or len(data) > STORAGE_MAX_BYTES:
        raise ImageProviderError("Invalid image size")
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > 16_777_216 or bool(
                getattr(image, "is_animated", False)
            ):
                raise ImageProviderError("Unsupported image dimensions or animation")
            image.load()
            return Image.MIME[image.format or ""], image.width, image.height
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageProviderError("Invalid image data") from exc


def _decode_references(refs: list[schemas.ImageReference]) -> tuple[ImageInput, ...]:
    inputs: list[ImageInput] = []
    total = 0
    for ref in refs:
        if isinstance(ref, schemas.URLReference):
            inputs.append(ImageURL(ref.url))
            continue
        try:
            data = base64.b64decode(ref.data, validate=True)
        except ValueError:
            raise ValueError("Invalid Base64 image reference") from None
        total += len(data)
        if len(data) > 4 * 1024**2 or total > 10 * 1024**2:
            raise ValueError("Image reference byte limit exceeded")
        try:
            media_type, _, _ = _inspect_image(data)
        except ImageProviderError:
            raise ValueError("Invalid reference image data") from None
        if ref.media_type != media_type:
            raise ValueError("Reference image media type mismatch")
        inputs.append(ImageBytes(data, media_type))
    return tuple(inputs)


async def stream_images_async(
    user_uuid: str,
    request: schemas.IGMGenerateReqSchema,
    *,
    model_id: str = "default",
    config_uuid: str | None = None,
) -> AsyncIterator[dict[str, object]]:
    """Relay generator events, store final bytes, then emit authorized file references."""
    try:
        inputs = (
            await asyncio.to_thread(_decode_references, request.images) if request.images else ()
        )
        async with deps.get_db_session_context_async() as session:
            config = await config_utils.resolve_igm_config_async(
                session, user_uuid, model_id=model_id, config_uuid=config_uuid
            )
            if config is None:
                raise ValueError("IGM config not found")
            prefix = request.key_prefix or config.key_prefix
            model_type = config.model_type
            model = config.model
            api_key = config.api_key
            base_url = config.base_url
            extra = config.extra

        provider = await deps.get_image_provider_async(model_type)
        if provider is None:
            raise RuntimeError("Image provider not configured")
        storage_provider = await deps.get_storage_provider_async("file")
        storage = (
            storage_provider.get_storage(user_uuid=user_uuid, key_prefix=prefix)
            if storage_provider
            else None
        )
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
            stream = (
                generator.stream_async(request.prompt, images=inputs)
                if inputs
                else generator.stream_async(request.prompt)
            )
            async for event in stream:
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
            details = [await asyncio.to_thread(_inspect_image, data) for data in outputs]
            metadata = []
            yield {"event": "progress", "info": {"phase": "storing"}}
            for data, (media_type, width, height) in zip(outputs, details, strict=True):
                key = str(uuid4())
                link = await storage.upload_async(
                    key, media_type, content=data, filename=f"{key}.{media_type.split('/')[-1]}"
                )
                if not isinstance(link, StorageDownLink) or not link.file_uuid:
                    raise StorageError("Generated file was not registered")
                metadata.append(
                    schemas.IGMGeneratedImage(
                        file_uuid=link.file_uuid,
                        content_type=media_type,
                        width=width,
                        height=height,
                    )
                )
            yield {
                "event": "complete",
                "info": schemas.IGMGenerateRespSchema(images=metadata).model_dump(mode="json"),
            }
    except TimeoutError:
        yield {"event": "error", "info": {"message": "Image generation timed out"}}
    except ValueError as exc:
        yield {"event": "error", "info": {"message": str(exc)}}
    except (RuntimeError, ImageProviderError, httpx.HTTPError, StorageError):
        yield {"event": "error", "info": {"message": "Image generation or storage failed"}}
