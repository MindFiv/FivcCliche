import asyncio
import base64
import io
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from fivccliche.modules.agent_configs.tools import ImageGenerate
from fivccliche.modules.storages import services as storage_services
from fivccliche.modules.storages.routers import _require_provider
from fivccliche.utils import deps
from tests.conftest import make_api_client
from tests.test_storages_api import FakeStorageProvider, auth_headers

CONFIG = {"id": "default", "model": "gpt-image-1", "api_key": "secret"}
CONFIGS = "/configs/igms/"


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
    client.app.dependency_overrides[_require_provider] = lambda: storage
    monkeypatch.setattr(storage_services, "query_component", lambda site, interface: storage)
    buf = io.BytesIO()
    Image.new("RGB", (8, 5)).save(buf, "PNG")
    png = buf.getvalue()
    calls = []

    def respond(req):
        calls.append(req)
        if req.url.host == "dashscope.aliyuncs.com":
            url = "https://8.8.8.8/cat.png"
            message = {"content": [{"image": url}]}
            return httpx.Response(
                200,
                json={"output": {"task_status": "SUCCEEDED", "choices": [{"message": message}]}},
            )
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
    assert (
        client.post("/images/generations/", headers=alice, json={"prompt": "cat"}).status_code
        == 404
    )
    assert (
        client.post(
            path + "probe/", headers=alice, json={"prompt": "cat", "model_id": "ignored"}
        ).status_code
        == 422
    )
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
                path + "probe/", headers=alice, json={"prompt": "cat", "key_prefix": prefix}
            ).status_code
            == 422
        )
    assert not calls
    result = client.post(
        path + "probe/",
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
        assert row["object_key"].startswith("avatars/2026/")
        assert row["status"].upper() == "READY"
        assert f"users/{personal['user_uuid']}/{row['object_key']}" in storage.storage.objects
        assert client.get(file_path, headers=bob).status_code == 404
        assert client.delete(file_path, headers=alice).status_code == 202
        assert storage.storage.deleted[-1].endswith(row["object_key"])
    tool_config = client.post(
        CONFIGS, headers=alice, json={**CONFIG, "id": "tool-only", "key_prefix": "art/tool"}
    )
    assert tool_config.status_code == 201
    tool = ImageGenerate(user_uuid=personal["user_uuid"], model_id="tool-only")
    reply = json.loads(client.loop.run_until_complete(tool("rabbit")))
    assert reply["type"] == "image"
    assert (
        client.get(f"/files/{reply['images'][0]['file_uuid']}/", headers=alice)
        .json()["object_key"]
        .startswith("art/tool/")
    )
    assert client.delete(path, headers=alice).status_code == 204
    default_tool = ImageGenerate(user_uuid=personal["user_uuid"])
    assert json.loads(client.loop.run_until_complete(default_tool("cat")))["type"] == "image"
    assert calls[-1].headers["Authorization"] == "Bearer secret"
    assert any(
        key.startswith(f"users/{personal['user_uuid']}/images/") for key in storage.storage.objects
    )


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
    config = client.post(CONFIGS, headers=alice, json=CONFIG).json()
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
    response = client.post(
        CONFIGS + config["uuid"] + "/probe/", headers=alice, json={"prompt": "progress test"}
    )
    events = _sse_events(response)
    assert events[0]["info"] == {"phase": "starting"}
    assert events[1]["info"] == {"phase": "generating", "progress": 37, "message": "rendering"}
    assert events[2]["info"] == {"phase": "storing"}
    assert events[3]["event"] == "complete"
    assert not calls
    assert storage.storage.objects


def test_dashscope_generation(client, users, backend):
    storage, calls = backend
    config = client.post(
        CONFIGS,
        headers=users["alice"],
        json={**CONFIG, "id": "qwen", "model_type": "dashscope", "model": "qwen-image-2.0-pro"},
    ).json()
    response = client.post(
        CONFIGS + config["uuid"] + "/probe/",
        headers=users["alice"],
        json={"prompt": "小猫", "key_prefix": "cards/qwen"},
    )
    events = _sse_events(response)
    assert events[-1]["event"] == "complete"
    uid = events[-1]["info"]["images"][0]["file_uuid"]
    row = client.get(f"/files/{uid}/", headers=users["alice"]).json()
    assert row["object_key"].startswith("cards/qwen/")
    assert f"users/{config['user_uuid']}/{row['object_key']}" in storage.storage.objects
    assert [r.method for r in calls] == ["POST", "GET"]
    assert calls[0].url.path == "/api/v1/services/aigc/multimodal-generation/generation"
    assert "X-DashScope-Async" not in calls[0].headers
    assert "8.8.8.8" not in response.text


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


def test_image_probe_sse_keepalive_and_headers(client, users, monkeypatch):
    from fivccliche.modules.agent_configs import images
    from fivccliche.utils import sse

    alice = users["alice"]
    config = client.post(CONFIGS, headers=alice, json=CONFIG).json()
    monkeypatch.setattr(images, "stream_images_async", _idle_image_stream)
    monkeypatch.setattr(sse, "SSE_HEARTBEAT_SECONDS", 0.04)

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


def test_qwen_json_reference_generation(client, users, backend):
    storage, calls = backend
    headers = users["alice"]
    config = (
        client.post(
            CONFIGS,
            headers=headers,
            json={**CONFIG, "id": "edit", "model_type": "dashscope", "model": "qwen-image-3.0"},
        )
        .raise_for_status()
        .json()
    )
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, "PNG")
    url = "https://cdn.example.com/bg.jpg"
    request = {
        "prompt": "combine",
        "images": [
            {
                "type": "base64",
                "media_type": "image/png",
                "data": base64.b64encode(buf.getvalue()).decode(),
            },
            {"type": "url", "url": url},
        ],
    }
    response = client.post(CONFIGS + config["uuid"] + "/probe/", headers=headers, json=request)
    assert _sse_events(response)[-1]["event"] == "complete"
    assert storage.storage.objects
    assert json.loads(calls[0].content)["input"]["messages"][0]["content"] == [
        {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()},
        {"image": url},
        {"text": "combine"},
    ]


def test_second_upload_failure_keeps_only_first_file_ready(client, users, backend, monkeypatch):
    from sqlmodel import select

    from fivccliche.modules.storages.models import StorageFile
    from fivccliche.modules.storages.schemas import StorageStatus
    from fivccliche.services.interfaces.storages import IStorageProvider, StorageError

    provider, _ = backend
    # Resolve the production registration, not a mock file service. Only the object store is fake.
    assert isinstance(asyncio.run(deps.get_storage_provider_async("file")), IStorageProvider)
    store = provider.storage
    upload = store.upload_async
    attempted = []

    async def fail_second(object_key, content_type, **kwargs):
        attempted.append(object_key)
        if len(attempted) == 2:
            raise StorageError("simulated second upload failure")
        return await upload(object_key, content_type, **kwargs)

    monkeypatch.setattr(store, "upload_async", fail_second)
    alice = users["alice"]
    cfg = client.post(CONFIGS, headers=alice, json=CONFIG).json()
    response = client.post(
        CONFIGS + cfg["uuid"] + "/probe/",
        headers=alice,
        json={"prompt": "two cats", "count": 2, "key_prefix": "batch-test"},
    )
    events = _sse_events(response)
    assert events[-1]["event"] == "error"
    assert not any(e["event"] == "complete" for e in events)
    assert len(attempted) == 2
    assert attempted[0] != attempted[1]

    async def states():
        async with deps.get_db_session_context_async() as session:
            rows = (
                (
                    await session.execute(
                        select(StorageFile).where(StorageFile.user_uuid == cfg["user_uuid"])
                    )
                )
                .scalars()
                .all()
            )
            return [
                (row.object_key, row.is_public, row.status, row.completed_at is not None)
                for row in rows
            ]

    assert asyncio.run(states()) == [
        (attempted[0].split("/", 2)[-1], False, StorageStatus.READY, True)
    ]


def test_file_provider_registers_content_not_upload_links(client, users, backend, monkeypatch):
    from sqlmodel import select

    from fivccliche.modules.storages.models import StorageFile
    from fivccliche.services.interfaces.storages import StorageDownLink, StorageError, StorageUpLink

    owner = client.post(CONFIGS, headers=users["alice"], json=CONFIG).json()["user_uuid"]
    provider, _ = backend

    async def exercise():
        files = await deps.get_storage_provider_async("file")
        storage = files.get_storage(user_uuid=owner, key_prefix="art")
        up = await storage.upload_async("presign.png", "image/png")
        assert isinstance(up, StorageUpLink)
        link = await storage.upload_async(
            "nested/a.png", "image/png", content=b"image", is_public=True
        )
        assert isinstance(link, StorageDownLink)
        assert link.expires_at is None
        monkeypatch.setattr(provider.storage, "peek_async", AsyncMock(return_value=None))
        with pytest.raises(StorageError, match="verification"):
            await storage.upload_async("failed.png", "image/png", content=b"image")
        async with deps.get_db_session_context_async() as session:
            rows = (
                (await session.execute(select(StorageFile).where(StorageFile.user_uuid == owner)))
                .scalars()
                .all()
            )
            assert [(r.uuid, r.object_key, r.name, r.is_public) for r in rows] == [
                (link.file_uuid, "art/nested/a.png", "a.png", True)
            ]

    asyncio.run(exercise())
