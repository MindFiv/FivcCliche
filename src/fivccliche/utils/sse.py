"""Encode event streams for HTTP, emitting keepalives while the source is idle."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress

SSE_HEARTBEAT_SECONDS = 15.0


async def stream_sse_async(
    events: AsyncIterator[dict[str, object]],
    *,
    heartbeat_seconds: float | None = None,
) -> AsyncIterator[str]:
    """Yield SSE data frames and emit comment keepalives while the source is idle."""
    interval = SSE_HEARTBEAT_SECONDS if heartbeat_seconds is None else heartbeat_seconds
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
