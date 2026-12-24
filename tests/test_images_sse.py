import asyncio
import json

from fivccliche.utils.images import stream_image_sse_async


async def test_stream_image_sse_emits_keepalive_while_idle():
    async def slow_events():
        yield {"event": "progress", "info": {"phase": "starting"}}
        await asyncio.sleep(0.12)
        yield {"event": "complete", "info": {"images": []}}

    frames = [
        frame async for frame in stream_image_sse_async(slow_events(), heartbeat_seconds=0.04)
    ]
    assert ": keepalive\n\n" in frames
    payloads = [
        json.loads(frame.removeprefix("data: ")) for frame in frames if frame.startswith("data: ")
    ]
    assert payloads == [
        {"event": "progress", "info": {"phase": "starting"}},
        {"event": "complete", "info": {"images": []}},
    ]
    assert frames[0].startswith("data: ")
    assert frames[-1].startswith("data: ")
