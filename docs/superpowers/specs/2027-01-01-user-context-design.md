# UserContext Design

## Summary

Revert the unreleased chat-context prompt-template work on
`feat/chat-context-prompt-template`. Replace it with a first-class
`UserContext` config, the same way agents already reference tools and skills.

An agent stores `context_ids`. Each id points at a `UserContext` row. A row is
either a `functions` list of import paths, or a static `text` value. At the
start of a text or voice turn, FivcCliche builds the runtime context dict,
runs those rows, and lets their string keys override the same names. The
assembled dict is passed to playground and is not written back to
`UserChat.context`.

Playground still expands `${name}` from that dict. This change does not add
`extra.context_defaults` and does not validate prompt placeholders on save.

## Goals

- Drop `IChatContextEnricher`, `extra.context_defaults`, save-time placeholder
  checks, and the current per-turn assembler from this branch.
- Persist `UserContext` rows with user-or-global ownership.
- Let agents reference those rows through `context_ids`.
- Support both import-path callables and static text on exclusive row kinds.
- Assemble the same runtime context for text SSE, text WebSocket, and voice.
- Fail the turn when a referenced row is missing, inactive, unimportable, or
  returns a non-string mapping.

## Non-Goals

- No `IChatContextEnricher` and no product DI enricher.
- No `extra.context_defaults` and no Agent save 422 for undeclared
  placeholders.
- No LunarLane moon-rabbit callable, Admin editor, or Mini protocol change.
- No tools-style `/index/` or `/probe/` routes for contexts.
- No change to fivcplayground template syntax.
- No automatic `ALTER TABLE` inside `fivccliche migrate`.
- No version bump in this change.

## Decisions

| Topic | Choice |
| --- | --- |
| Previous branch work | Revert all of it before implementing this design |
| Config resource | New `user_context` table and `/api/configs/contexts/` CRUD |
| Agent reference | `UserAgent.context_ids`, same id-list style as `tool_ids` / `skill_ids` |
| Empty `context_ids` | `None` and `[]` both mean load no `UserContext` rows |
| Duplicate ids in `context_ids` | Allowed; each occurrence runs in list order |
| Row kinds | `functions` xor `text`; both set or both empty is 422 |
| Static text key | The row `id` is the context key; `text` is the string value |
| Text `id` | Must match `^[_a-z][_a-z0-9]*$` |
| Reserved keys | `user_uuid` and `chat_uuid` cannot be set by text (422) or functions (fails the turn) |
| Who sets `functions` | Superusers only, on global rows; others get 403 and owned rows fail at runtime |
| Callable shape | Import path to a class with `__init__(**context)` and async `__call__()`, or to an async function `(**context)` |
| `__init__` / function context | Builtins plus persisted `chat.context`: `user_uuid`, `chat_uuid`, `agent_id`, `timezone`, `time`, and stored chat keys |
| Return value | `dict[str, str]`; any other shape fails the turn |
| Merge order | Base dict from `get_chat_context` (persisted `chat.context` plus builtins), then `context_ids` in list order; later keys overwrite earlier ones |
| Functions list order | Paths inside one row run in list order; later keys overwrite earlier ones |
| Missing / inactive / error | Fail the turn |
| HTTP extras | CRUD only; list supports `is_global`; no index/probe |
| Ownership | Same as tools: superuser create is global, others own the row; list/get readable; update/delete editable |
| Frozen agents | PATCH may not change `context_ids` except through the existing frozen-update rule |
| Persistence | Runtime merge is not written back to `UserChat.context` |

## Revert

Before adding `UserContext`, restore this branch to `main` for the previous
feature files:

- Remove `IChatContextEnricher`, enricher DI lookup, `prompt_templates.py`,
  `utils/chats/context.py`, and the related tests.
- Restore Agent create/update, text stream, voice assembly, `CLAUDE.md`, and
  `docs/architecture.md` to the pre-feature behavior.
- Keep this spec. The previous plan
  `docs/superpowers/plans/2027-01-01-chat-context-prompt-template.md` is
  obsolete and should be removed with the revert.

## Data Model

### `user_context`

Follow `user_tool` / `user_skill` columns, plus the exclusive payload:

- `uuid`, `id`, `description`, `is_active`, `user_uuid`, `updated_at`,
  `updated_user_uuid`
- unique index on `(id, user_uuid)`
- `functions`: JSON list of import-path strings, or null
- `text`: string, or null

Create and update reject:

- both `functions` and `text` set
- both unset
- `functions` present but empty, or any item not a non-empty string
- `text` present on a row whose `id` is not a placeholder identifier

`id` max length stays 36, same as other configs.

### `user_agent.context_ids`

JSON list of `UserContext.id` values, or null. Playground `AgentConfig` does
not need this field. `UserAgentSchema` exposes `context_ids` the same way it
already exposes `is_frozen`.

Existing databases need:

```sql
ALTER TABLE user_agent ADD COLUMN context_ids JSON;
```

`migrate` creates `user_context` on new and existing databases because the
table is new. It does not add `context_ids` to an existing `user_agent` table.

## HTTP

Mount `/configs/contexts/` next to `/configs/tools/`.

- `POST /` create
- `GET /` list with `skip`, `limit`, `is_global`
- `GET /{config_uuid}/` get
- `PATCH /{config_uuid}/` partial update; `id` is ignored, as for other configs
- `DELETE /{config_uuid}/` delete

List/get use readable ownership and `is_superuser=False` for list. Superuser
get may use `is_superuser=True`. Update/delete use editable ownership and
return 404 when the row is missing or not editable. Duplicate `id` in the same
scope returns 409.

HTTP list/get returns inactive rows. Runtime loading does not.

Agent `POST` / `PATCH` accept `context_ids`. A frozen agent still cannot
change fields other than `is_frozen`.

## Runtime

Runtime assembly goes through `IUserContextProvider`,
`IUserContextRepository`, and `IUserContext`. See
[Context and Speech Interfaces Design](2027-01-02-context-speech-interfaces-design.md).
`get_chat_context` stays a sync method that returns the base dict.

## Testing

- Revert leaves the previous enricher / `context_defaults` tests gone.
- Context CRUD: create text row, create functions row, xor 422, duplicate id
  409, ownership 404, list `is_global`.
- Agent create/patch round-trips `context_ids`; frozen agent cannot change it.
- Text run: static text injects `{id: text}`; a stub callable overrides a
  forged `chat.context` key; `None` / `[]` `context_ids` leave context
  unchanged aside from builtins.
- Missing id, inactive row, import error, and non-string return fail the turn.
- Voice path uses the same assembly and merge order.
- Assembled keys are not written back to `UserChat.context`.

## Out of Scope Follow-ups

LunarLane can later add a global or product `UserContext` whose function
loads the current avatar and returns `avatar_*` strings, then put that id on
the main chat agents. Admin only needs to keep editing agent JSON fields,
including `context_ids`.
