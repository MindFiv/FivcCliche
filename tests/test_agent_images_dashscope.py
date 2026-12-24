import asyncio
import json
import socket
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
async def test_task_progress_and_images(provider, requests_mock, model, monkeypatch):
    lookup = AsyncMock(return_value=[(socket.AF_INET, 1, 6, "", ("8.8.8.8", 443))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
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
        "https://dashscope-result-sz.oss-cn-shenzhen.aliyuncs.com/0.png?Expires=123",
        "https://rotating-cdn.example/1.png?signature=test%2Fvalue",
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
    assert lookup.await_count == 2
    for request, result_url in zip(requests[4:], urls, strict=True):
        original = httpx.URL(result_url)
        assert request.url.host == "8.8.8.8"
        assert request.url.raw_path == original.raw_path
        assert request.headers["Host"] == request.extensions["sni_hostname"] == original.host
    assert all("Authorization" not in r.headers for r in requests[4:])


@pytest.mark.parametrize(
    "output",
    [
        {"task_status": "PENDING", "task_id": "../other"},
        {"task_status": "FAILED", "message": "private"},
        {"task_status": "CANCELED"},
        {"task_status": "UNKNOWN"},
        {"task_status": "SUCCEEDED", "choices": []},
        *(
            {"task_status": "SUCCEEDED", "choices": [{"message": {"content": [{"image": url}]}}]}
            for url in (
                "http://cdn.example/image",
                "https://user@cdn.example/image",
                "https://cdn.example:8443/image",
                "https://127.0.0.1/image",
                "https://169.254.169.254/image",
                "https://[::1]/image",
                "https://[::ffff:127.0.0.1]/image",
                "https://224.0.0.1/image",
            )
        ),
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


_WORKSPACE_ORIGIN = "https://llm-pbm19qg9671grxpg.cn-beijing.maas.aliyuncs.com"


@pytest.mark.parametrize(
    ("base_url", "origin"),
    [
        (
            _WORKSPACE_ORIGIN + "/api/v1/services/aigc/multimodal-generation/generation",
            _WORKSPACE_ORIGIN,
        ),
        (
            _WORKSPACE_ORIGIN + "/api/v1/services/aigc/image-generation/generation",
            _WORKSPACE_ORIGIN,
        ),
        ("https://dashscope.aliyuncs.com/api/v1", "https://dashscope.aliyuncs.com"),
        ("https://dashscope.aliyuncs.com", "https://dashscope.aliyuncs.com"),
        ("https://dashscope.aliyuncs.com/", "https://dashscope.aliyuncs.com"),
        (
            "https://ws-123.cn-beijing.maas.aliyuncs.com",
            "https://ws-123.cn-beijing.maas.aliyuncs.com",
        ),
        (None, "https://dashscope.aliyuncs.com"),
        ("", "https://dashscope.aliyuncs.com"),
    ],
)
async def test_base_url_normalized_to_origin(provider, base_url, origin):
    generator = await provider.get_generator(api_key="secret", base_url=base_url)
    assert generator.base_url == origin


@pytest.mark.parametrize(
    "base_url",
    [
        "https://dashscope.aliyuncs.com.evil.com",
        "https://dashscope.aliyuncs.com.evil.com/api/v1/services/aigc/multimodal-generation/generation",
    ],
)
async def test_evil_dashscope_host_rejected(provider, base_url):
    with pytest.raises(ValueError, match="Unsupported DashScope base URL"):
        await provider.get_generator(api_key="secret", base_url=base_url)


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


async def test_result_hostname_resolving_to_private_ip_rejected(
    provider, requests_mock, monkeypatch
):
    requests, responses = requests_mock
    lookup = AsyncMock(return_value=[(socket.AF_INET, 1, 6, "", ("10.0.0.1", 443))])
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", lookup)
    message = {"content": [{"image": "https://cdn.example/result.png"}]}
    responses.append(httpx.Response(200, json={"output": {"choices": [{"message": message}]}}))
    generator = await provider.get_generator(api_key="secret", model="qwen-image-2.0")
    with pytest.raises(ImageProviderError):
        _ = [e async for e in generator.stream_async("test")]
    lookup.assert_awaited_once()
    assert len(requests) == 1


async def test_result_redirect_not_followed(provider, requests_mock):
    requests, responses = requests_mock
    message = {"content": [{"image": "https://8.8.8.8/result.png"}]}
    responses.extend(
        [
            httpx.Response(200, json={"output": {"choices": [{"message": message}]}}),
            httpx.Response(302, headers={"Location": "https://127.0.0.1/"}),
        ]
    )
    generator = await provider.get_generator(api_key="secret", model="qwen-image-2.0")
    with pytest.raises(httpx.HTTPStatusError):
        _ = [e async for e in generator.stream_async("test")]
    assert len(requests) == 2
