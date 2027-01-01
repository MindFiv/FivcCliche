"""Assemble per-turn chat context for text and voice agent runs."""

from __future__ import annotations

from typing import Any

from fivccliche.services.interfaces.agent_chats import IChatContextEnricher, IUserChatProvider
from fivccliche.utils.prompt_templates import (
    assemble_runtime_context,
    missing_prompt_placeholders,
    read_context_defaults,
    require_string_mapping,
)


async def assemble_chat_run_context_async(
    *,
    chat_provider: IUserChatProvider,
    user_uuid: str,
    chat_uuid: str,
    agent_id: str,
    persisted_context: dict[str, Any] | None,
    system_prompt: str | None,
    extra: dict[str, Any] | None,
    enricher: IChatContextEnricher | None = None,
) -> dict[str, Any]:
    """Return the runtime context used to expand the agent system prompt."""
    base_context = chat_provider.get_chat_context(
        user_uuid=user_uuid,
        context=persisted_context,
        chat_uuid=chat_uuid,
    )
    enricher_values: dict[str, str] = {}
    if enricher is not None:
        enricher_values = require_string_mapping(
            await enricher.enrich_async(
                user_uuid,
                chat_uuid=chat_uuid,
                agent_id=agent_id,
            ),
            source="chat context enricher",
        )
    assembled = assemble_runtime_context(
        base_context=base_context,
        persisted_context=persisted_context,
        enricher_values=enricher_values,
        context_defaults=read_context_defaults(extra),
    )
    missing = missing_prompt_placeholders(system_prompt, assembled)
    if missing:
        raise ValueError(
            "system_prompt placeholders missing from chat context: " + ", ".join(missing)
        )
    return assembled
