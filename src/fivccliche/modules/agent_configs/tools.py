import base64
import json

from fivcplayground.speeches import SpeechRecognizeOption

from fivccliche.modules.agent_configs.filters import UserScopedReadableFilterSet
from fivccliche.modules.agent_configs.images import stream_images_async
from fivccliche.modules.agent_configs.models import UserASR
from fivccliche.modules.agent_configs.schemas import (
    IGMGenerateReqSchema,
    IGMGenerateRespSchema,
    ImageReference,
)
from fivccliche.modules.agent_configs.utils import get_user_scoped_async
from fivccliche.utils.deps import get_db_session_context_async, get_speech_provider_async


class SpeechTranscribe:
    """Transcribe a complete audio clip for the current user.

    Args:
        data_b64: Base64-encoded audio.
        audio_format: Clip format, such as wav or mp3.
        language: Optional language hint.
        hotwords: Optional list of terms to bias recognition.
        context: Optional recognition context prompt.
    """

    def __init__(self, **context):
        self.user_uuid = context.get("user_uuid")
        self.asr_id = str(context.get("asr_id") or "default")
        self._is_superuser = bool(context.get("is_superuser"))

    async def __call__(
        self,
        data_b64: str,
        audio_format: str = "wav",
        language: str | None = None,
        hotwords: list[str] | None = None,
        context: str | None = None,
    ) -> str:
        if not self.user_uuid:
            raise ValueError("No user_uuid specified")

        payload = data_b64
        if payload.startswith("data:"):
            _, _, payload = payload.partition(",")
        try:
            audio = base64.b64decode(payload, validate=True)
        except Exception as exc:
            raise ValueError("Invalid Base64 audio") from exc

        async with get_db_session_context_async() as session:
            asr = await get_user_scoped_async(
                session,
                UserASR,
                filters=UserScopedReadableFilterSet(
                    UserASR.user_uuid, self.user_uuid, is_superuser=self._is_superuser
                ),
                config_id=self.asr_id,
            )
        if asr is None:
            raise ValueError("No speech provider specified")

        speech_provider = await get_speech_provider_async(asr.model_type)
        if speech_provider is None:
            raise ValueError("No speech provider specified")

        options = SpeechRecognizeOption(
            language=language,
            hot_words=hotwords,
            context=context,
            format=audio_format,
        )
        text = ""
        detected_language = language
        async with await speech_provider.get_recognizer(
            options,
            api_key=asr.api_key,
            model=asr.model,
            base_url=asr.base_url,
        ) as recognizer:
            async for event in recognizer.stream_async(audio):
                if event.type == "final":
                    text = event.text
                    detected_language = event.language
                elif event.type == "error":
                    raise ValueError(event.message or "Speech recognition failed")
        return json.dumps({"text": text, "language": detected_language})


class ImageGenerate:
    """Generate private images from a text prompt and return stored file references.

    Args:
        prompt: Description of the desired image.
        aspect_ratio: Requested ratio, e.g. 1:1, 3:2 or 2:3.
        count: Number of images (1 to 4).
        images: Ordered HTTPS URL or Base64 image references.
        key_prefix: Optional relative subdirectory under the caller's storage root.
    """

    def __init__(self, **context):
        self.user_uuid = context.get("user_uuid")
        self.model_id = context.get("model_id") or "default"

    async def __call__(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        count: int = 1,
        key_prefix: str | None = None,
        images: list[ImageReference] | None = None,
    ) -> str:
        if not self.user_uuid:
            raise ValueError("No user_uuid specified")
        request = IGMGenerateReqSchema(
            images=images or [],
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            count=count,
            key_prefix=key_prefix,
        )
        async for event in stream_images_async(
            self.user_uuid,
            request,
            model_id=self.model_id,
        ):
            if event["event"] == "error":
                info = event["info"]
                raise RuntimeError(
                    info["message"] if isinstance(info, dict) else "Image generation failed"
                )
            if event["event"] == "complete":
                return IGMGenerateRespSchema.model_validate(event["info"]).model_dump_json()
        raise RuntimeError("Image generation ended without a result")
