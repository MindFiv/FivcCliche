import base64
import io
import json
from unittest.mock import patch

import httpx
import pytest
from PIL import Image

from fivccliche.modules.agent_configs import schemas
from fivccliche.modules.agent_configs.images import stream_images_async
from fivccliche.services.implements.agent_images import DashScopeImageProvider, OpenAIImageProvider
from fivccliche.services.interfaces.agent_images import ImageBytes, ImageURL


@pytest.fixture
def png():
    buf = io.BytesIO()
    Image.new("RGB", (12, 12), "red").save(buf, "PNG")
    return buf.getvalue()


async def test_providers_order_and_capability(png):
    images = (ImageURL("https://cdn.example/test.png"), ImageBytes(png, "image/png"))
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(400)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    with patch.object(httpx, "AsyncClient", return_value=client):
        for provider, model in [
            (OpenAIImageProvider(), "gpt-image-1"),
            (DashScopeImageProvider(), "qwen-image-2.0"),
        ]:
            gen = await provider.get_generator(api_key="offline", model=model)
            with pytest.raises(ValueError, match=r"[Ii]mage references"):
                await anext(gen.stream_async("combine", images=images))
        assert not calls
        gen = await DashScopeImageProvider().get_generator(
            api_key="offline", model="qwen-image-3.0"
        )
        with pytest.raises(httpx.HTTPStatusError):
            await anext(gen.stream_async("combine", images=images))
    assert len(calls) == 1
    assert calls[0].headers["X-DashScope-Async"] == "enable"
    assert json.loads(calls[0].content)["input"]["messages"][0]["content"] == [
        {"image": images[0].url},
        {"image": "data:image/png;base64," + base64.b64encode(png).decode()},
        {"text": "combine"},
    ]


@pytest.mark.parametrize(
    "reference",
    [
        {"type": "base64", "media_type": "image/png", "data": "invalid!"},
        {"type": "url", "url": "http://localhost/private"},
    ],
)
async def test_invalid_reference_is_rejected(reference):
    body = schemas.IGMGenerateReqSchema.model_validate({"prompt": "combine", "images": [reference]})
    events = [event async for event in stream_images_async("user", body)]
    assert [event["event"] for event in events] == ["error"]
    assert events[0]["info"]["message"] in {
        "Invalid Base64 image reference",
        "Expected an external HTTPS image URL",
    }


def test_file_reference_is_not_a_json_input():
    with pytest.raises(ValueError, match="union_tag_invalid"):
        schemas.IGMGenerateReqSchema.model_validate(
            {"prompt": "combine", "images": [{"type": "file", "part": "scene"}]}
        )
