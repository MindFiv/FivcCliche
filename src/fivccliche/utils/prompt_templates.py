"""System-prompt placeholder parsing and per-turn chat context assembly."""

from __future__ import annotations

import re
from string import Template
from typing import Any

BUILTIN_CONTEXT_KEYS = frozenset({"user_uuid", "chat_uuid", "timezone", "time"})
_KEY_RE = re.compile(r"^[_a-z][_a-z0-9]*$")


def list_prompt_placeholders(prompt: str | None) -> set[str]:
    """Return ``${name}`` / ``$name`` placeholders, ignoring ``$$`` escapes."""
    if not prompt:
        return set()
    names: set[str] = set()
    for match in Template.pattern.finditer(prompt):
        named = match.group("named") or match.group("braced")
        if named:
            names.add(named)
    return names


def read_context_defaults(extra: dict[str, Any] | None) -> dict[str, str]:
    """Return validated ``extra.context_defaults``, or an empty dict."""
    if not extra or "context_defaults" not in extra:
        return {}
    raw = extra["context_defaults"]
    if not isinstance(raw, dict):
        raise ValueError("extra.context_defaults must be an object of string values")
    defaults: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not _KEY_RE.match(key):
            raise ValueError(f"invalid context_defaults key: {key!r}")
        if not isinstance(value, str):
            raise ValueError("extra.context_defaults values must be strings")
        defaults[key] = value
    return defaults


def validate_agent_prompt_templates(
    system_prompt: str | None,
    extra: dict[str, Any] | None,
) -> None:
    """Raise ValueError when a custom placeholder has no declared default."""
    defaults = read_context_defaults(extra)
    missing = sorted(
        name
        for name in list_prompt_placeholders(system_prompt)
        if name not in BUILTIN_CONTEXT_KEYS and name not in defaults
    )
    if missing:
        raise ValueError(
            "system_prompt placeholders missing from extra.context_defaults: " + ", ".join(missing)
        )


def assemble_runtime_context(
    *,
    base_context: dict[str, Any],
    persisted_context: dict[str, Any] | None,
    enricher_values: dict[str, str],
    context_defaults: dict[str, str],
) -> dict[str, Any]:
    """Merge base context, enricher values, client context, then defaults."""
    assembled = dict(base_context)
    assembled.update(enricher_values)
    if persisted_context:
        for key, value in persisted_context.items():
            if key not in enricher_values:
                assembled[key] = value
    for key, value in context_defaults.items():
        assembled.setdefault(key, value)
    return assembled


def missing_prompt_placeholders(prompt: str | None, context: dict[str, Any]) -> list[str]:
    """Return prompt placeholders that are absent from the assembled context."""
    return sorted(name for name in list_prompt_placeholders(prompt) if name not in context)


def require_string_mapping(values: dict[str, Any], *, source: str) -> dict[str, str]:
    """Return values if every entry is a string; otherwise raise ValueError."""
    normalized: dict[str, str] = {}
    for key, value in values.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{source} must return string keys and string values")
        normalized[key] = value
    return normalized
