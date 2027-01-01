# Chat Context Prompt Template Implementation Plan

> **For agentic workers:** Implement one task at a time. Stop after each task for review. Do not start the next task until the user says to continue. Do not commit unless the user asks.

**Goal:** Let FivcCliche assemble per-turn chat context from enrichers, client context, and `AgentConfig.extra.context_defaults`, and reject agent configs whose `system_prompt` placeholders have no declared default.

**Architecture:** Keep `get_chat_context` as the sync base merge. Add pure placeholder/default helpers, then HTTP save validation, then async assembly on the text run path, then the voice path. fivcplayground stays unchanged and still expands `${name}` from the context dict it already receives.

**Tech Stack:** Python 3.12, FastAPI, fivcglue DI, pytest, existing `user_agent.extra` JSON.

**Spec:** `/Users/charlie/Works/LunarLane-Doc/technical/specs/2027-01-01-chat-context-prompt-template-design.md`

**Review rule:** After each task, run that task's tests, summarize the diff, and wait.

**DI note:** `fivcglue` can query one component by interface and optional name. It cannot list every implementation of an interface. Task 4 therefore registers at most one optional `IChatContextEnricher`. Multiple enrichers can be added later as a named list if needed.

---

## File map

| File | Responsibility |
| --- | --- |
| Create `src/fivccliche/utils/prompt_templates.py` | Placeholder parsing, builtin keys, `context_defaults` validation, merge of enricher / client / defaults |
| Create `tests/test_prompt_templates.py` | Unit tests for the helpers |
| Modify `src/fivccliche/modules/agent_configs/routers.py` | Call validation on agent create/update; 422 on failure |
| Modify `tests/test_configs_api.py` | Agent save 422 / success cases |
| Modify `src/fivccliche/services/interfaces/agent_chats.py` | Add optional `IChatContextEnricher` |
| Modify `src/fivccliche/modules/agent_chats/services.py` | Assemble context in `UserChatRunImpl.stream_async` before `agent.stream_async` |
| Modify `src/fivccliche/utils/chats/speeches.py` | Assemble the same context on the voice path |
| Modify `src/fivccliche/utils/deps.py` | Optional enricher lookup |
| Modify `docs/architecture.md` | Document merge order and `extra.context_defaults` |
| Test `tests/test_agent_chats_service.py`, `tests/test_agent_chats_voice.py` | Runtime assembly and missing-key failure |

Do not bump `__version__` in this plan.

---

### Task 1: Placeholder and merge helpers

**Files:**
- Create: `src/fivccliche/utils/prompt_templates.py`
- Test: `tests/test_prompt_templates.py`

This task does not change HTTP, DI, or chat runs.

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from fivccliche.utils.prompt_templates import (
    BUILTIN_CONTEXT_KEYS,
    assemble_runtime_context,
    list_prompt_placeholders,
    validate_agent_prompt_templates,
)


def test_list_prompt_placeholders_reads_brace_and_bare_names():
    prompt = "现在是 ${time}，气质 $avatar_temperament，价格 $$5"
    assert list_prompt_placeholders(prompt) == {"time", "avatar_temperament"}


def test_validate_accepts_builtin_and_declared_defaults():
    validate_agent_prompt_templates(
        "你好 ${time}，你是 ${avatar_name}",
        {"context_defaults": {"avatar_name": "月兔"}},
    )


def test_validate_rejects_undeclared_placeholder():
    with pytest.raises(ValueError, match="avatar_name"):
        validate_agent_prompt_templates("你是 ${avatar_name}", {})


def test_validate_rejects_non_string_default():
    with pytest.raises(ValueError, match="context_defaults"):
        validate_agent_prompt_templates(
            "你是 ${avatar_name}",
            {"context_defaults": {"avatar_name": 1}},
        )


def test_assemble_enricher_wins_over_client_and_defaults_fill_gaps():
    assembled = assemble_runtime_context(
        base_context={
            "user_uuid": "u1",
            "chat_uuid": "c1",
            "timezone": "Asia/Shanghai",
            "time": "lazy",
            "profile_uuid": "p1",
            "avatar_temperament": "伪造",
        },
        persisted_context={
            "profile_uuid": "p1",
            "avatar_temperament": "伪造",
            "pages": ["chat"],
        },
        enricher_values={"avatar_temperament": "安静"},
        context_defaults={
            "avatar_temperament": "安静陪伴",
            "avatar_name": "月兔",
        },
    )
    assert assembled["avatar_temperament"] == "安静"
    assert assembled["avatar_name"] == "月兔"
    assert assembled["profile_uuid"] == "p1"
    assert assembled["pages"] == ["chat"]
    assert "time" in assembled
    assert BUILTIN_CONTEXT_KEYS == {"user_uuid", "chat_uuid", "timezone", "time"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_prompt_templates.py -v`

Expected: FAIL with import error for `fivccliche.utils.prompt_templates`.

- [ ] **Step 3: Write the helpers**

```python
"""System-prompt placeholder parsing and per-turn chat context assembly."""

from __future__ import annotations

import re
from string import Template
from typing import Any

BUILTIN_CONTEXT_KEYS = frozenset({"user_uuid", "chat_uuid", "timezone", "time"})
_KEY_RE = re.compile(r"^[_a-z][_a-z0-9]*$")


def list_prompt_placeholders(prompt: str | None) -> set[str]:
    if not prompt:
        return set()
    names: set[str] = set()
    for match in Template.pattern.finditer(prompt):
        named = match.group("named") or match.group("braced")
        if named:
            names.add(named)
    return names


def read_context_defaults(extra: dict[str, Any] | None) -> dict[str, str]:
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
    defaults = read_context_defaults(extra)
    missing = sorted(
        name
        for name in list_prompt_placeholders(system_prompt)
        if name not in BUILTIN_CONTEXT_KEYS and name not in defaults
    )
    if missing:
        raise ValueError(
            "system_prompt placeholders missing from extra.context_defaults: "
            + ", ".join(missing)
        )


def assemble_runtime_context(
    *,
    base_context: dict[str, Any],
    persisted_context: dict[str, Any] | None,
    enricher_values: dict[str, str],
    context_defaults: dict[str, str],
) -> dict[str, Any]:
    assembled = dict(base_context)
    assembled.update(enricher_values)
    if persisted_context:
        for key, value in persisted_context.items():
            if key not in enricher_values:
                assembled[key] = value
    for key, value in context_defaults.items():
        assembled.setdefault(key, value)
    return assembled
```

Python 3.12 `string.Template` only accepts lowercase ASCII identifiers: `[_a-z][_a-z0-9]*`. Keys such as `avatar_name` are valid; `AvatarName` is not. Follow that runtime rule in validation.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_prompt_templates.py -v`

Expected: PASS

- [ ] **Step 5: Stop for review**

Do not start Task 2.

---

### Task 2: Agent create/update validation

**Files:**
- Modify: `src/fivccliche/modules/agent_configs/routers.py`
- Test: `tests/test_configs_api.py`

Validate the prompt and extra that would be stored after the write. Frozen-agent rules stay unchanged.

- [ ] **Step 1: Write failing API tests**

Add to `tests/test_configs_api.py`:

```python
def test_create_agent_rejects_undeclared_placeholder(self, client, auth_token):
    response = client.post(
        "/configs/agents/",
        headers={"Authorization": f"Bearer {auth_token}"},
        json={
            "id": "agent-avatar",
            "model_id": "model123",
            "system_prompt": "你是 ${avatar_name}",
        },
    )
    assert response.status_code == 422


def test_create_agent_accepts_declared_placeholder(self, client, auth_token):
    response = client.post(
        "/configs/agents/",
        headers={"Authorization": f"Bearer {auth_token}"},
        json={
            "id": "agent-avatar-ok",
            "model_id": "model123",
            "system_prompt": "你是 ${avatar_name}，现在 ${time}",
            "extra": {"context_defaults": {"avatar_name": "月兔"}},
        },
    )
    assert response.status_code == 201
    assert response.json()["extra"]["context_defaults"]["avatar_name"] == "月兔"
```

Also add a PATCH case: existing agent with `${time}` only still updates; PATCH that introduces `${avatar_name}` without defaults returns 422.

- [ ] **Step 2: Run the new tests and confirm they fail**

Run: `uv run pytest tests/test_configs_api.py::TestAgentConfigAPI::test_create_agent_rejects_undeclared_placeholder tests/test_configs_api.py::TestAgentConfigAPI::test_create_agent_accepts_declared_placeholder -v`

Use the actual test class name from `tests/test_configs_api.py`.

Expected: FAIL because create currently returns 201 for the undeclared placeholder.

- [ ] **Step 3: Call validation from create and patch**

In `create_agent_config_async`, before `utils.create_agent_config_async`:

```python
from fivccliche.utils.prompt_templates import validate_agent_prompt_templates

try:
    validate_agent_prompt_templates(config_create.system_prompt, config_create.extra)
except ValueError as exc:
    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
```

In `update_agent_config_async`, after frozen check, compute the post-update prompt and extra from `fields_set`, then validate those values the same way.

- [ ] **Step 4: Re-run the new tests and existing agent CRUD tests**

Run: `uv run pytest tests/test_configs_api.py -k agent_config -v`

Expected: PASS

- [ ] **Step 5: Stop for review**

Do not start Task 3.

---

### Task 3: Text chat run assembly without enricher

**Files:**
- Modify: `src/fivccliche/modules/agent_chats/services.py`
- Test: `tests/test_agent_chats_service.py`

Wire `UserChatRunImpl.stream_async` so that after `get_chat_context` it loads the current agent, reads `extra.context_defaults`, assembles context with empty enricher values, and fails the run if any prompt placeholder is still missing. Do not register an enricher yet.

`stream_async` currently builds context before collaborators. Load the agent config from `dependencies.agent_repository.get_agent_config_async(self._agent_id)` after dependencies exist.

If the agent is missing, keep current behavior.

If a placeholder is missing after assembly, raise `ValueError` before calling playground. Do not send `${name}` to the model.

- [ ] **Step 1: Write a failing unit/service test** that stubs the agent repository to return `system_prompt="气质 ${avatar_temperament}"` and `extra={"context_defaults": {"avatar_temperament": "安静陪伴"}}`, then asserts the context passed to `agent.stream_async` contains `avatar_temperament == "安静陪伴"`.

- [ ] **Step 2: Run it and confirm fail**

- [ ] **Step 3: Implement assembly in `stream_async` using `assemble_runtime_context`**

Pass `persisted_context=self._context`, `enricher_values={}`, `context_defaults=read_context_defaults(agent.extra)`.

- [ ] **Step 4: Add a missing-key test** with prompt `${avatar_temperament}` and empty extra; expect the run to fail.

- [ ] **Step 5: Run** `uv run pytest tests/test_agent_chats_service.py tests/test_prompt_templates.py -v`

- [ ] **Step 6: Stop for review**

---

### Task 4: Optional enricher on the text path

**Files:**
- Modify: `src/fivccliche/services/interfaces/agent_chats.py`
- Modify: `src/fivccliche/utils/deps.py`
- Modify: `src/fivccliche/modules/agent_chats/services.py`
- Test: `tests/test_agent_chats_service.py`

```python
class IChatContextEnricher(IComponent):
    @abstractmethod
    async def enrich_async(
        self,
        user_uuid: str,
        *,
        chat_uuid: str,
        agent_id: str,
    ) -> dict[str, str]:
        ...
```

Lookup: `query_component(..., IChatContextEnricher)` may return `None`. Treat `None` as `{}`.

If the enricher raises, let the run fail.

If the enricher returns a non-string value, raise `ValueError`.

Enricher keys overwrite client `chat.context` keys of the same name.

- [ ] Tests: enricher value wins over forged `chat.context`; missing enricher keeps Task 3 behavior.

- [ ] Stop for review

Do not add a default enricher to `services.yml`.

---

### Task 5: Voice path uses the same assembly

**Files:**
- Modify: `src/fivccliche/utils/chats/speeches.py`
- Test: `tests/test_agent_chats_voice.py`

`process_chat_speech_async` already loads `agent_config` and later calls `get_chat_context`. Replace that context with the same assembly used by text runs, including enricher lookup and missing-placeholder failure. Voice failures should close through the existing `channel.fail_async` path if the surrounding handler already maps run errors that way; otherwise raise and let the current voice error handling apply. Keep text and voice assembly in one function so the two paths cannot drift.

Suggested function location: `src/fivccliche/modules/agent_chats/services.py` as `assemble_chat_run_context_async`, imported by `speeches.py`. `speeches.py` already lives under `utils/chats` and currently imports chat interfaces, not `modules`. Putting the assembler in `agent_chats.services` and importing it from `utils/chats/speeches.py` would violate "utils must not import modules". Therefore put `assemble_chat_run_context_async` in `src/fivccliche/utils/chats/context.py` or next to the prompt helpers, and pass in the already-resolved enricher / agent extra.

- [ ] Test voice assembly with a fake agent extra and no enricher.

- [ ] Stop for review

---

### Task 6: Docs

**Files:**
- Modify: `docs/architecture.md`

Document:

- `get_chat_context` remains the base merge
- runtime assembly order
- `extra.context_defaults`
- optional `IChatContextEnricher`
- save-time 422

- [ ] Run `make check` and the tests touched above.

- [ ] Stop for review

---

## Out of scope for this FivcCliche plan

- LunarLane-Api moon-rabbit enricher
- Admin extra editor
- Version bump
- Changing fivcplayground
