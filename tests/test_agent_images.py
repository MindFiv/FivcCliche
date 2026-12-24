import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from fivccliche.modules.agent_chats.tools import ImageGenerate
from fivccliche.services.interfaces.storages import StorageInfo
from fivccliche.utils import deps
from tests.conftest import make_api_client
from tests.test_storages_api import FakeStorageProvider, auth_headers

CONFIG = {"id": "default", "model": "gpt-image-1", "api_key": "secret"}
GENERATE = "/images/generations/"
CONFIGS = "/configs/images/"


@pytest.fixture
def client():
    yield from make_api_client(
        ["users", "agent_configs", "storages"],
        extra_users=[
            {"username": "alice", "email": "alice@example.com", "password": "alice123"},
            {"username": "bob", "email": "bob@example.com", "password": "bob12345"},
        ],
    )


@pytest.fixture
def users(client):
    return {
        name: auth_headers(
            client.post("/users/login", json={"username": name, "password": password}).json()[
                "access_token"
            ]
        )
        for name, password in [("admin", "admin123"), ("alice", "alice123"), ("bob", "bob12345")]
    }


@pytest.fixture
def backend(client, monkeypatch):
    storage = FakeStorageProvider()
    client.app.dependency_overrides[deps.get_storage_provider_async] = lambda: storage
    monkeypatch.setattr(deps, "get_storage_provider_async", AsyncMock(return_value=storage))
    buf = io.BytesIO()
    Image.new("RGB", (8, 5)).save(buf, "PNG")
    png = buf.getvalue()
    calls = []

    def respond(req):
        calls.append(req)
        if req.method == "PUT":
            assert req.content == png
            assert req.headers["x-oss-object-acl"] == "private"
            storage.storage.objects[req.url.path.lstrip("/")] = StorageInfo(
                len(png), req.headers["content-type"], "etag"
            )
            return httpx.Response(200)
        if req.url.host == "dashscope.aliyuncs.com":
            url = "https://dashscope-result-sh.oss-cn-shanghai.aliyuncs.com/cat.png"
            message = {"content": [{"image": url}]}
            return httpx.Response(200, json={"output": {"choices": [{"message": message}]}})
        if req.method == "GET":
            assert "Authorization" not in req.headers
            return httpx.Response(200, content=png)
        body = json.loads(req.content)
        assert req.url.host == "api.openai.com"
        assert req.url.path == "/v1/images/generations"
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(png).decode()}] * body["n"]}
        )

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw)
    )
    return storage, calls


def _sse_events(response):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def test_config_and_generation(client, users, backend):
    storage, calls = backend
    admin, alice, bob = users["admin"], users["alice"], users["bob"]
    global_config = client.post(CONFIGS, headers=admin, json=CONFIG).json()
    assert global_config["user_uuid"] is None
    assert global_config["model_type"] == "openai"
    assert "api_key" not in global_config
    assert client.post(CONFIGS, headers=admin, json=CONFIG).status_code == 409
    personal = client.post(CONFIGS, headers=alice, json={**CONFIG, "api_key": "personal"}).json()
    path = CONFIGS + personal["uuid"] + "/"
    assert client.get(path, headers=bob).status_code == 404
    assert client.get(CONFIGS + "?is_global=false", headers=alice).json()["total"] == 1
    assert (
        client.patch(path, headers=alice, json={"key_prefix": "art/cards"}).json()["key_prefix"]
        == "art/cards"
    )
    denied_probe = client.post(path + "probe/", headers=bob, json={"prompt": "cat"})
    assert denied_probe.status_code == 200
    assert _sse_events(denied_probe)[-1]["event"] == "error"
    assert client.delete(CONFIGS + global_config["uuid"] + "/", headers=alice).status_code == 404
    for prefix in ("../bob", "/root", "a//b", "x/./y", "x\\y", "%2e%2e", "x/..", "a" * 476):
        assert (
            client.post(
                GENERATE, headers=alice, json={"prompt": "cat", "key_prefix": prefix}
            ).status_code
            == 422
        )
    assert not calls
    result = client.post(
        GENERATE,
        headers=alice,
        json={"prompt": "cat", "aspect_ratio": "3:2", "count": 2, "key_prefix": "avatars/2026"},
    )
    assert result.status_code == 200, result.text
    assert result.headers["content-type"].startswith("text/event-stream")
    events = _sse_events(result)
    assert events[0]["event"] == "progress"
    assert events[-1]["event"] == "complete"
    assert calls[0].headers["Authorization"] == "Bearer personal"
    assert json.loads(calls[0].content) == {
        "model": "gpt-image-1",
        "prompt": "cat",
        "n": 2,
        "size": "1536x1024",
    }
    images = events[-1]["info"]["images"]
    assert len(images) == 2
    for image in images:
        uid = image["file_uuid"]
        assert image == {"file_uuid": uid, "content_type": "image/png", "width": 8, "height": 5}
        file_path = f"/files/{uid}/"
        row = client.get(file_path, headers=alice).json()
        assert row["object_key"] == f"avatars/2026/{uid}"
        assert row["status"].upper() == "READY"
        assert f"users/{personal['user_uuid']}/avatars/2026/{uid}" in storage.storage.objects
        assert client.get(file_path, headers=bob).status_code == 404
        assert client.delete(file_path, headers=alice).status_code == 202
        assert storage.storage.deleted[-1].endswith(row["object_key"])
    tool = ImageGenerate(user_uuid=personal["user_uuid"])
    reply = json.loads(client.loop.run_until_complete(tool("rabbit")))
    assert reply["type"] == "image"
    assert calls[-1].url.path.endswith("/art/cards/" + reply["images"][0]["file_uuid"])
    assert client.delete(path, headers=alice).status_code == 204
    assert client.post(GENERATE, headers=alice, json={"prompt": "cat"}).status_code == 200
    assert calls[-2].headers["Authorization"] == "Bearer secret"
    assert calls[-1].url.path.startswith(f"/users/{personal['user_uuid']}/images/")


def test_provider_is_factory_for_streaming_generator():
    from fivccliche.services.implements.agent_images.openai import OpenAIImageProvider
    from fivccliche.services.interfaces.agent_images import ImageOptions

    options = ImageOptions(aspect_ratio="3:2", count=2, extra={"quality": "high"})
    generator = asyncio.run(
        OpenAIImageProvider().get_generator(
            options, api_key="secret", model="gpt-image-1", base_url=None
        )
    )
    assert generator.get_option() == options
    assert callable(getattr(generator, "stream_async", None))


def test_http_stream_relays_provider_progress_and_stores_image(client, users, backend, monkeypatch):
    from fivccliche.services.interfaces.agent_images import ImageGenerationEvent

    storage, calls = backend
    alice = users["alice"]
    client.post(CONFIGS, headers=alice, json=CONFIG)
    image_stream = io.BytesIO()
    Image.new("RGB", (8, 5)).save(image_stream, "PNG")
    png = image_stream.getvalue()

    class Generator:
        async def stream_async(self, prompt):
            assert prompt == "progress test"
            yield ImageGenerationEvent(type="progress", progress=37, message="rendering")
            yield ImageGenerationEvent(type="image", image=png)

        def get_option(self):
            raise AssertionError("service does not need to inspect generator options")

    class Provider:
        async def get_generator(self, options, **kwargs):
            return Generator()

    monkeypatch.setattr(deps, "get_image_provider_async", AsyncMock(return_value=Provider()))
    response = client.post(GENERATE, headers=alice, json={"prompt": "progress test"})
    events = _sse_events(response)
    assert events[0]["info"] == {"phase": "starting"}
    assert events[1]["info"] == {"phase": "generating", "progress": 37, "message": "rendering"}
    assert events[2]["info"] == {"phase": "storing"}
    assert events[3]["event"] == "complete"
    assert any(request.method == "PUT" for request in calls)
    assert storage.storage.objects


def test_dashscope_generation(client, users, backend):
    storage, calls = backend
    config = client.post(
        CONFIGS,
        headers=users["alice"],
        json={**CONFIG, "id": "qwen", "model_type": "dashscope", "model": "qwen-image-2.0-pro"},
    ).json()
    response = client.post(
        GENERATE,
        headers=users["alice"],
        json={"image_id": "qwen", "prompt": "小猫", "key_prefix": "cards/qwen"},
    )
    events = _sse_events(response)
    assert events[-1]["event"] == "complete"
    uid = events[-1]["info"]["images"][0]["file_uuid"]
    assert f"users/{config['user_uuid']}/cards/qwen/{uid}" in storage.storage.objects
    assert [r.method for r in calls] == ["POST", "GET", "PUT"]
    assert calls[0].url.path == "/api/v1/services/aigc/multimodal-generation/generation"
    assert "X-DashScope-Async" not in calls[0].headers
    assert "dashscope-result" not in response.text


_SSE_HEADERS = {
    "cache-control": "no-cache",
    "connection": "keep-alive",
    "x-accel-buffering": "no",
}


def _assert_sse_headers(response):
    for name, value in _SSE_HEADERS.items():
        assert response.headers[name] == value


async def _idle_image_stream(*_args, **_kwargs):
    yield {"event": "progress", "info": {"phase": "starting"}}
    await asyncio.sleep(0.12)
    yield {"event": "complete", "info": {"images": []}}


def test_image_generation_sse_keepalive_and_headers(client, users, monkeypatch):
    from fivccliche.utils import images

    alice = users["alice"]
    client.post(CONFIGS, headers=alice, json=CONFIG)
    monkeypatch.setattr(images, "stream_images_async", _idle_image_stream)
    monkeypatch.setattr(images, "IMAGE_SSE_HEARTBEAT_SECONDS", 0.04)

    response = client.post(GENERATE, headers=alice, json={"prompt": "cat"})
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    _assert_sse_headers(response)
    assert ": keepalive" in response.text
    events = _sse_events(response)
    assert events[0] == {"event": "progress", "info": {"phase": "starting"}}
    assert events[-1] == {"event": "complete", "info": {"images": []}}


def test_image_probe_sse_keepalive_and_headers(client, users, monkeypatch):
    from fivccliche.utils import images

    alice = users["alice"]
    config = client.post(CONFIGS, headers=alice, json=CONFIG).json()
    monkeypatch.setattr(images, "stream_images_async", _idle_image_stream)
    monkeypatch.setattr(images, "IMAGE_SSE_HEARTBEAT_SECONDS", 0.04)

    response = client.post(
        CONFIGS + config["uuid"] + "/probe/",
        headers=alice,
        json={"prompt": "cat"},
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    _assert_sse_headers(response)
    assert ": keepalive" in response.text
    events = _sse_events(response)
    assert events[0] == {"event": "progress", "info": {"phase": "starting"}}
    assert events[-1] == {"event": "complete", "info": {"images": []}}
