"""Importable UserContext callables used by runtime tests."""


class StampContext:
    """Return a fixed mapping, optionally echoing a constructor key."""

    def __init__(self, **context):
        self._user_uuid = context.get("user_uuid")
        self._agent_id = context.get("agent_id")

    async def __call__(self) -> dict[str, str]:
        return {
            "avatar_temperament": "从容",
            "seen_user": str(self._user_uuid),
            "seen_agent": str(self._agent_id),
        }


async def stamp_async(**context) -> dict[str, str]:
    return {"from_fn": str(context.get("chat_uuid"))}


async def bad_return_async(**_context) -> dict[str, object]:
    return {"avatar_temperament": 1}


async def echo_async(**context) -> dict[str, str]:
    return {"echo": str(context.get("from_fn"))}


def sync_fn(**_context) -> dict[str, str]:
    return {}


async def list_return_async(**_context) -> list[str]:
    return []


async def forge_user_async(**_context) -> dict[str, str]:
    return {"user_uuid": "someone-else"}


async def boom_async(**_context) -> dict[str, str]:
    raise KeyError("boom")
