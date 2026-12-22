import json
from unittest.mock import AsyncMock

import httpx
import pytest

from fivccliche.services.interfaces.agent_images import ImageOptions, ImageProviderError


@pytest.fixture
def provider(monkeypatch):
    from fivccliche.services.implements.agent_images import DashScopeImageProvider

    monkeypatch.setattr(
        "fivccliche.services.implements.agent_images.dashscope.asyncio.sleep", AsyncMock()
    )
    return DashScopeImageProvider()


@pytest.fixture
def requests_mock(monkeypatch):
    requests, responses = [], []

    def respond(request):
        requests.append(request)
        return responses.pop(0)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw)
    )
    return requests, responses


@pytest.mark.parametrize("model", ["qwen-image-3.0-pro", "qwen-image-2.1-turbo"])
async def test_task_progress_and_images(provider, requests_mock, model):
    requests, responses = requests_mock
    base = "https://dashscope-intl.aliyuncs.com"
    extra = {"prompt_extend": False, "watermark": True, "seed": 0}
    options = ImageOptions(aspect_ratio="16:9", count=2, extra=extra)
    generator = await provider.get_generator(
        options, model=model, api_key="secret", base_url=base + "/"
    )
    assert generator.get_option() == options
    assert "secret" not in repr(generator)
    for status in ["PENDING", "PENDING", "RUNNING"]:
        responses.append(
            httpx.Response(200, json={"output": {"task_id": "t-1", "task_status": status}})
        )
    urls = [
        f"https://dashscope-result-sz.oss-cn-shenzhen.aliyuncs.com/{n}.png?Expires=123"
        for n in range(2)
    ]
    message = {"content": [{"image": url} for url in urls]}
    responses.extend(
        [
            httpx.Response(
                200,
                json={
                    "output": {
                        "task_id": "t-1",
                        "task_status": "SUCCEEDED",
                        "choices": [{"message": message}],
                    }
                },
            ),
            httpx.Response(200, content=b"one"),
            httpx.Response(200, content=b"two"),
        ]
    )
    events = [event async for event in generator.stream_async("猫")]
    assert [(e.type, e.message, e.image) for e in events] == [
        ("progress", "PENDING", None),
        ("progress", "RUNNING", None),
        ("image", None, b"one"),
        ("image", None, b"two"),
    ]
    assert all(e.progress is None for e in events)
    assert requests[0].url == base + "/api/v1/services/aigc/image-generation/generation"
    assert requests[0].headers["X-DashScope-Async"] == "enable"
    assert json.loads(requests[0].content) == {
        "model": model,
        "input": {"messages": [{"role": "user", "content": [{"text": "猫"}]}]},
        "parameters": {"size": "2688*1536", "n": 2, **extra},
    }
    assert all(r.url == base + "/api/v1/tasks/t-1" for r in requests[1:4])
    assert all(r.headers["Authorization"] == "Bearer secret" for r in requests[:4])
    assert [str(r.url) for r in requests[4:]] == urls
    assert all("Authorization" not in r.headers for r in requests[4:])


@pytest.mark.parametrize(
    "output",
    [
        {"task_status": "PENDING", "task_id": "../other"},
        {"task_status": "FAILED", "message": "private"},
        {"task_status": "CANCELED"},
        {"task_status": "UNKNOWN"},
        {"task_status": "SUCCEEDED", "choices": []},
        {
            "task_status": "SUCCEEDED",
            "choices": [{"message": {"content": [{"image": "https://example.com/private"}]}}],
        },
        {
            "task_status": "SUCCEEDED",
            "choices": [
                {
                    "message": {
                        "content": [
                            {
                                "image": "https://dashscope-result-sh.oss-cn-shanghai.aliyuncs.com.evil.com/a"
                            }
                        ]
                    }
                }
            ],
        },
        None,
    ],
)
async def test_invalid_response_never_downloaded(provider, requests_mock, output):
    requests, responses = requests_mock
    responses.append(httpx.Response(200, json={"output": output}))
    generator = await provider.get_generator(api_key="secret")
    with pytest.raises(ImageProviderError) as exc:
        _ = [event async for event in generator.stream_async("test")]
    assert "private" not in str(exc.value)
    assert len(requests) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"options": ImageOptions(extra={"n": 6})},
        {"options": ImageOptions(extra={"watermark": "false"})},
        {"options": ImageOptions(extra={"seed": True})},
        {"options": ImageOptions(aspect_ratio="99:1")},
        {"options": ImageOptions(count=0)},
        {"model": "qwen-image-2.1-pro", "options": ImageOptions(extra={"negative_prompt": "x"})},
    ],
)
async def test_invalid_config_rejected_before_request(provider, requests_mock, kwargs):
    generator = await provider.get_generator(api_key="secret", **kwargs)
    with pytest.raises(ValueError, match="Unsupported DashScope"):
        _ = [event async for event in generator.stream_async("test")]
    assert not requests_mock[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_url": "https://dashscope.aliyuncs.com.evil.com"},
        {"model": "qwen-plus"},
        {"api_key": ""},
    ],
)
async def test_invalid_factory_config(provider, kwargs):
    with pytest.raises(ValueError, match="DashScope"):
        await provider.get_generator(**{"api_key": "secret", **kwargs})


async def test_failed_task_after_submission(provider, requests_mock):
    requests, responses = requests_mock
    base = "https://ws-123.cn-beijing.maas.aliyuncs.com"
    generator = await provider.get_generator(api_key="secret", base_url=base + "/api/v1")
    responses.extend(
        [
            httpx.Response(200, json={"output": {"task_id": "job1", "task_status": "PENDING"}}),
            httpx.Response(
                200,
                json={
                    "output": {"task_status": "FAILED", "code": "BadInput", "message": "private"}
                },
            ),
        ]
    )
    stream = generator.stream_async("example")
    assert (await anext(stream)).message == "PENDING"
    with pytest.raises(ImageProviderError) as exc:
        await anext(stream)
    assert "private" not in str(exc.value)
    assert requests[1].url == base + "/api/v1/tasks/job1"
