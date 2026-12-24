from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from scripts import smoke_qwen_image as smoke
from fivccliche.services.interfaces.agent_images import ImageGenerationEvent


@pytest.mark.asyncio
async def test_missing_key_stops_before_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    factory = AsyncMock()
    monkeypatch.setattr(smoke.DashScopeImageProvider, "get_generator", factory)
    with pytest.raises(SystemExit, match="DASHSCOPE_API_KEY"):
        await smoke.main()
    factory.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [True, False])
async def test_decodes_before_saving(tmp_path, monkeypatch, valid):
    monkeypatch.setattr(smoke, "ROOT", tmp_path)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-test")
    buf = BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "WEBP")
    data = buf.getvalue() if valid else b"invalid"

    class Generator:
        async def stream_async(self, prompt):
            yield ImageGenerationEvent(type="progress", message="RUNNING")
            yield ImageGenerationEvent(type="image", image=data)

    factory = AsyncMock(return_value=Generator())
    monkeypatch.setattr(smoke.DashScopeImageProvider, "get_generator", factory)
    if valid:
        await smoke.main()
        (output,) = (tmp_path / ".tmp").glob("*.webp")
        assert output.read_bytes() == data
    else:
        with pytest.raises(SystemExit, match="image"):
            await smoke.main()
        assert not list((tmp_path / ".tmp").glob("*"))
    factory.assert_awaited_once()
