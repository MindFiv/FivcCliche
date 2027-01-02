# Architecture

Module layering, user-or-global ownership, and HTTP CRUD for user-scoped configs. Agent rules that override this file: [AGENTS.md](../AGENTS.md). Map and commands: [CLAUDE.md](../CLAUDE.md).

**`services.interfaces` changes need explicit user approval.** Adding, editing, or deleting any file or symbol under `src/fivccliche/services/interfaces/` requires telling the user first: which file, which types or methods, and why. Wait for an explicit yes before changing the contract. Service interfaces identify the caller by `user_uuid` only. Do not add role or permission parameters such as `is_superuser` to interface methods, and do not pass them through `**kwargs`. Which objects a user may access is decided inside the implementation. `auth.py` is the only place that describes a user's role. See [Service interface design](#service-interface-design).

## Module layering

Each module under `src/fivccliche/modules/` owns its files. Shared HTTP helpers live in `src/fivccliche/utils/` (deps, FilterSet). Per-module shared SQL lives in that module's `utils.py`.

| File | Role |
|------|------|
| `models.py` | SQLModel tables (UUID primary keys) |
| `schemas.py` | Request/response bodies only |
| `filters.py` | Optional. HTTP list FilterSet (or extra Query params), only when list has extra filters |
| `utils.py` | Optional. SQL used by routers and services/jobs/CLI |
| `routers.py` | FastAPI handlers; HTTP-only SQL is written here |
| `services.py` | `ModuleImpl` (registers routers) plus provider/authenticator implementations. Every implementation of a `services.interfaces` contract belongs here. When a module has several providers, expand it into a `services/` package: one file per provider, mirroring the interface files, with `ModuleImpl` and exports in `__init__.py` (see `agent_configs/services/`) |

Do not import SQL from `routers.py` (services would cycle). `utils.py` does not import routers.

Modules: `users`, `agent_configs`, `agent_chats`, `agent_memories`, `storages`. All mounted under `/api`. All HTTP routes are hand-written FastAPI handlers.

### HTTP resources and tables

- Design around resources. Express operations with standard methods on a collection or item, for example creating a job sub-resource for asynchronous work or patching a field to change state. Existing action routes such as `probe` and `index` stay as they are.
- Add a route only when the server has something to do or record.
- Use `self` for the authenticated user's own resource, as in `/users/self/`. Do not use `me`.
- Tables for objects that outside callers look up or reference by id use a `uuid` primary key. Config `id` is an additional scoped name.
- A new kind of config that agents reference follows tools and skills: its own `user_*` table, `/configs/<plural>/` CRUD with the same ownership rules, and an `*_ids` list on `UserAgent`. PATCH ignores `id`.

`storages` owns the `StorageFile` metadata table and `/files` routes. Uploads
use client-direct presigned OSS PUT URLs, completion verifies OSS HEAD metadata,
and rows follow the same user-or-global ownership as configs (`user_uuid` may be
`None`). `is_public` is immutable application-level OSS ACL metadata.
`storages-cleanup` reclaims expired `PENDING` uploads and retries `DELETING`
rows.

`agent_configs` owns embeddings, models, asrs, tts, agents, tools, skills, contexts, and questions. Extra config routes:

- `POST /configs/tools/index/` — index tools for the authenticated user
- `POST /configs/tools/{config_uuid}/probe/` — probe a tool config
- `POST /configs/asrs/{config_uuid}/probe/` — SSE probe of an ASR config with a clip (`url` or `data_b64`); each `SpeechEvent` is one `data:` line (`partial` / `final` / `error`)
- `POST /configs/tts/{config_uuid}/probe/` — SSE probe of a TTS config with request-level voice/audio parameters; audio chunks are Base64 `audio` events followed by `complete` or `error`
- `WEBSOCKET /configs/tts/{config_uuid}/probe/` — realtime-only probe with first-frame JWT authentication; emits `ready`, Base64 `audio`, and `complete` or `error`

Frozen agents: `_reject_frozen_agent_update` / `_reject_frozen_agent_delete` in [`agent_configs/routers.py`](../src/fivccliche/modules/agent_configs/routers.py), called from the agent PATCH and DELETE handlers. A frozen agent cannot be deleted. Updates may only set `is_frozen`; any other field in the PATCH body is 403.

`stdio` and `function` tools run code on the server, so only global rows created by superusers may use them. User-owned tools are limited to `sse` and `streamable_http`. Create, PATCH, and probe return 403 otherwise. The tool repository rejects such writes and hides existing user-owned rows of those types, which their owners can still delete.

UserContext create/update requires exactly one of a non-empty `functions` list or `text`. A text row's `id` must match `^[_a-z][_a-z0-9]*$`. `user_uuid` and `chat_uuid` are reserved and cannot be text ids. Failures return 422. Only global rows created by superusers may set `functions`; other callers get 403. PATCH validates the merged result. See [Runtime chat context](#runtime-chat-context).

HTTP list/get returns every matching row, including inactive tools/skills/contexts. Playground and context repositories filter `is_active` themselves so agents never pick up disabled configs. Question configs have no playground repository. Question list accepts `is_active` and `is_to_user` query parameters. All user-scoped config list endpoints (and storage file list) accept optional `is_global` (`true` → `user_uuid IS NULL`, `false` → not null).

Playground repository methods (fivcplayground ≥0.1.50) accept trailing implement-specific `**kwargs`. Implementations consume only parameters they document and silently ignore the rest. This repository documents:

- Config `list_*_async`: `skip` / `limit`
- `IUserContextRepository.list_contexts_async`: `skip` (default 0) / `limit` (default 100), ignored when `agent_id` is given
- `list_recognizers_async` / `list_synthesizers_async`: `skip` (default 0) / `limit` (default 100)
- [`UserChatRepositoryImpl.list_agent_runs_async`](../src/fivccliche/modules/agent_chats/services.py): `skip` (default 0), `limit` (default 30), `latest` (default `True` so Strands/Pipecat get the newest window when they omit kwargs)

HTTP `GET .../messages/` still uses [`list_chat_messages_async`](../src/fivccliche/modules/agent_chats/utils.py) with default `latest=False` (oldest-first paging) and does not inherit the repository default.

`UserChatMessage` persists `AgentRun.mutters` (fivcplayground ≥0.1.51): a JSON list of `{text}` or `{tool_call}` steps recorded before the last-round reply. `UserChatRepositoryImpl` writes and reloads that list with the run. `GET .../messages/` returns `mutters` on each `UserChatMessageSchema`. SSE and text WebSocket `start` / `tool` / `finish` payloads include `mutters` from the current `AgentRun` snapshot.

Config responses call `config.to_schema()` with no include/exclude arguments. PATCH bodies use `create_partial_model(schema)`. `api_key` is write-only on the schema (`Field(exclude=True)` on `UserEmbeddingSchema` / `UserLLMSchema` / `UserASRSchema` / `UserTTSSchema`).

Config schemas declare the table column limits (`id` 36, `description` 1024, other strings 255), so oversized values return 422 instead of a database error. POST bodies for the four keyed configs use `User{Embedding,LLM,ASR,TTS}CreateSchema`, where `api_key` is required (an empty string is allowed for keyless providers); PATCH keeps it optional, and omitting it keeps the stored key. Every config create route returns 409 when the `id` already exists in the same scope (global or one user), checked with `utils.config_id_exists_async`: the `(id, user_uuid)` unique index does not catch duplicate global rows because Postgres treats NULLs as distinct.

Do not add get/list/count/delete wrappers around `get/list/count_user_scoped_async` or around `session.delete` + `commit`.

Module `utils.py` stages writes (`session.add` / field assignment) and does not `commit`. The caller that opened the session (router, service, job, CLI) commits; refresh after commit when returning DB defaults.

### Dependencies between business modules

A module under `src/fivccliche/modules/` must not import a sibling module, including its ORM models, schemas, routers, or utilities (even for type checking). For a capability owned by another module, define a module-independent contract and its input/output types in `fivccliche.services.interfaces`, register the implementation with the service registry, and consume the contract instead of importing the implementation. Adding or changing those interface files or symbols still requires explicit user approval, as stated at the top of this file. Keep persistence and authorization decisions in the owning module. Put genuinely shared, module-independent helpers in `fivccliche.utils`; do not move business orchestration there to hide a cross-module dependency.

The IGM workflow resolves the `file` component with `deps.get_storage_provider_async("file")`. It implements `IStorageProvider` in `modules/storages/services.py` and delegates object access to the default provider. Each successful direct upload is verified and committed as one `READY` file. A later failure does not roll back earlier files; the probe reports an error instead of returning a partial result. The workflow never imports the storage ORM.

`agent_configs` also implements [`IUserContextProvider`](../src/fivccliche/services/interfaces/agent_contexts.py) in `services/contexts.py` and [`IUserSpeechProvider`](../src/fivccliche/services/interfaces/agent_speeches.py) in `services/speeches.py`. Their repositories return runtime objects, so stored fields such as `functions`, `context_ids`, `model_type`, and `api_key` stay in that module. Both expose the caller's own and global rows for every user, including superusers. See [Context and speech interfaces](superpowers/specs/2027-01-02-context-speech-interfaces-design.md).

### Service interface design

- **Agree first.** Propose complete signatures and get approval before writing code against them. Keep interfaces outside the change untouched.
- **One capability, one provider.** Put a new capability in its own `services/interfaces/agent_*.py` file, or in the file that already covers that domain, with a standalone `IUser*Provider` registered in `services.yml`. `IUserConfigProvider` only hands out playground repositories and backends. Whether an optional capability exists is decided by registration, and its `utils/deps.py` getter returns `None` when it is absent.
- **Provider → repository → object.** `get_*_repository(user_uuid=None, **kwargs)` binds the user. Repositories expose `get_*_async` (returns `None` when unavailable) and plural `list_*_async`, with trailing `**kwargs`. Each kind of object gets its own repository, such as `IUserASRRepository` and `IUserTTSRepository`.
- **Return behavior.** Repositories return objects the caller can use directly. Stored fields, credentials, and DB sessions stay in the implementation, so do not add `*Settings` DTOs. Resolve references such as `context_ids` inside the repository. When a runtime type already exists, as `SpeechRecognizer` does, return it without another wrapper interface.
- **Hide implementation choices.** Do not add parameters or flags for decisions the implementation can make from stored config. For example, `model_type` alone decides whether speech is realtime, and callers do not inspect it.
- **Keep layers distinct.** A named vendor adapter such as `ISpeechProvider` takes credentials and knows nothing about users. User-facing providers sit above it. New runtime callers use the user-facing provider; probe routes inside `agent_configs` may call the adapter.
- **Naming.** Name methods after the returned object and reuse existing terms (`get_recognizer_async` beside `get_recognizer`). Implementations are named `*Impl` and exported from the module's `__init__.py`.
- **Downstream.** Document every new registration in [getting-started.md](getting-started.md), because deployments may supply their own `SERVICE_YAML`. Keep `ModuleImpl` importable from `<module>.services`.

### Shared utility dependency direction

Modules may import `fivccliche.utils`, and shared utilities may import contracts from `fivccliche.services.interfaces`. Nothing in `src/fivccliche/utils/`, including its subpackages, may import `fivccliche.modules`, even for type checking or through a re-export. Keep workflows that need module schemas, ORM models, or ownership queries in the owning module. For example, IGM generation lives in `modules/agent_configs/images.py`, not in shared utilities.

## Ownership

User-scoped configs are either owned (`user_uuid` = the user) or global (`user_uuid is None`).

### SQL ([`agent_configs/utils.py`](../src/fivccliche/modules/agent_configs/utils.py))

[`get_user_scoped_async` / `list_user_scoped_async` / `count_user_scoped_async`](../src/fivccliche/modules/agent_configs/utils.py):

- Lookup by exactly one of `config_uuid` or `config_id`
- Visibility via a required `filters: FilterSet` that includes [`FilterReadableField`](../src/fivccliche/utils/filters.py) (owned or global unless the caller explicitly enables superuser retrieval of one known instance)
- List order: `id` ascending, with `skip` / `limit`

Callers construct [`UserScopedReadableFilterSet`](../src/fivccliche/modules/agent_configs/filters.py) (or a module FilterSet that embeds Readable). Create/update field mapping for playground types stays in `utils.py` and does not `commit`; the HTTP handler or repository commits. Questions create/update/delete SQL is in the HTTP handlers.

### HTTP

- **404** if get/update/delete returns nothing (update/delete look up via `FilterEditableField`)
- **Create:** `None if user.is_superuser else user.uuid` so superusers create globals

Chats use the same Readable/Editable FilterSets for chat ownership; they are not user-or-global configs in the HTTP create sense, but Readable still includes globals for regular users.

HTTP list filters that bind query params to SQL belong in that module's `filters.py` as a `FilterSet` subclass. Do not put them in `schemas.py` or in [`utils/filters.py`](../src/fivccliche/utils/filters.py) (reusable `FilterField` / `FilterSimpleField` / `FilterJsonField` / `FilterReadableField` / `FilterEditableField` / `FilterGlobalField` / `FilterSet`). Do not use FilterSet as a FastAPI `Depends`; declare scalar query params with `Query()` on the handler, instantiate the FilterSet, call `parse(...)` (plus any dotted JSON keys from the request), then pass it into SQL helpers that call `filter(statement)`.

Chat list uses [`ChatFilterSet`](../src/fivccliche/modules/agent_chats/filters.py): `ChatFilterSet(user_uuid, is_superuser=False)` → `parse(agent_id=..., description_contains=..., created_at_from=..., created_at_to=..., updated_at_from=..., updated_at_to=..., context.*=...)` → `filter(statement)` (includes Readable). Chat retrieve uses `is_superuser=True` when the caller is a superuser.

Question list uses [`QuestionFilterSet`](../src/fivccliche/modules/agent_configs/filters.py): `QuestionFilterSet(user_uuid, is_superuser=False)` → `parse(is_active=...)` → passed into `list_user_scoped_async` / `count_user_scoped_async` as `filters`.

- `?agent_id=` exact match on the chat agent
- `?description_contains=` case-insensitive literal substring match on `UserChat.description`; LIKE wildcards are escaped, empty values do not filter, and `NULL` descriptions do not match
- `?created_at_from=` / `?created_at_to=` inclusive bounds (`>=` / `<=`) on `UserChat.created_at` (response field remains `started_at`)
- `?updated_at_from=` / `?updated_at_to=` inclusive bounds (`>=` / `<=`) on `UserChat.updated_at`
- `?context.<key>=<value>` exact match on a top-level JSON key of `context` (one level only). `UserChat.context` stays a persisted dict. WebSocket voice STT/TTS defaults come from the chat agent's `AgentConfig.extra` (`stt_id` / `tts_id`), not from `context`. `UserChatProviderImpl.get_chat_context` returns a copy of that JSON plus `user_uuid`, merged `**kwargs` (for example `chat_uuid`), default `timezone` (`Asia/Shanghai`), and a lazy `time` whose `__str__` computes a timezone-aware ISO string and is not persisted. `create_chat_run` binds the chat context. Runs then merge user contexts, described in [Runtime chat context](#runtime-chat-context).
- Playground `AgentRunSession.context` maps to this persisted value. A repository-created session defaults to an empty JSON object; HTTP-created chats may omit context and remain null, while repository updates use the session context.
- Repeated paths use the last value
- Nested keys such as `context.profile.uuid` return 422; bare `context=` is invalid if passed into `parse`
- Question list: `?is_active=` exact match when provided
- Pagination `skip` / `limit` stay on the handler, not on the FilterSet
- Field classes implement `filter(statement)` and optionally override `parse(value)` to store query-bound state; `FilterSet.filter` always calls every field, and each field decides whether to add a WHERE or return the statement unchanged
- `FilterReadableField` / `FilterEditableField` take `user_uuid` and `is_superuser`: Readable is owned-or-global for regular users; when enabled, superuser Readable is unrestricted. List/count callers must pass `is_superuser=False`; only single-instance retrieval/debug paths may pass `user.is_superuser`. Runtime repositories always pass `is_superuser=False`, and tools never read a role from chat context, which clients can set. Editable is owned-only for regular users and owned-or-global for superusers. GET/LIST use Readable; PATCH/DELETE (and chat message create) look up via Editable and return 404 when the row is not editable.

### Runtime chat context

Text SSE, text WebSocket, and voice build the same per-run context. Playground expands `${name}` in `system_prompt` from it.

1. Start from `get_chat_context`.
2. Ask `IUserContextProvider`'s repository for `list_contexts_async(agent_id=...)`, which follows `UserAgent.context_ids` in order and keeps duplicates. `None` and `[]` load nothing. Without a registered provider this step is skipped.
3. Merge `await user_context(**context)` for each result. Later keys overwrite earlier ones, including keys from the persisted `chat.context`. Callables also receive `agent_id`.

A `UserContext` row is either static `text`, keyed by the row `id`, or a `functions` list of dotted import paths. Each path is a class with `__init__(**context)` and async `__call__()`, or an async function `(**context)`. Callables return `dict[str, str]`.

Tools trust `user_uuid` and `chat_uuid` from this dict, so no context may set them. `functions` import and run server code, so only global rows may use them. Both rules are enforced again at runtime.

Missing, inactive, or unimportable contexts, callable errors, and non-string results fail the run. Text runs assemble inside the run timeout, so a failure releases the mutex. Voice reports `context_failed` (1011). The assembled dict is not written back to `UserChat.context`.

### POST `/{chat_uuid}/messages/`

The handler looks up the chat via Editable (404 if missing), acquires mutex `chats:message:{uuid}` (409 if already held), then starts the agent **before** returning SSE:

1. `create_chat_run(..., context=chat.context)` binds the persisted chat context.
2. `ChatRunParser(..., output_type="sse").parse_async(UserChatRunImpl.stream_async(...))` returns the `(AgentRunEvent, AgentRun)` stream already framed as SSE. `start` / `tool` / `finish` payloads include `query`, `reply`, `tool_calls`, and `mutters`. The chat run resolves `get_chat_context`, merges user contexts, creates the agent plus tool/skill retrievers, and passes empty explicit IDs so the agent merges IDs configured on the agent. Mutex is released in the run `finally`.
3. `StreamingResponse` consumes that stream directly; no background queue or gather task holds the run after response completion.
4. `BackgroundTasks` runs `ChatDescribeJob` when the chat still has an empty description and the query is not a slash command.

`UserChatRunImpl` is not a module job. `ChatDescribeJob` is on `list_jobs()` with `config is None`, so it is not scheduled. This SSE handler starts it through `BackgroundTasks`.

SSE does **not** support frontend/client tools. Client tools are only available on the text WebSocket below (not on voice).

### WebSocket `/{chat_uuid}/text/`

One-shot Strands text run over JSON, with optional frontend tools on the same socket.

1. [`ChatChannel`](../src/fivccliche/utils/chats/channels.py) JWT `auth` → required `register_tools` (empty list allowed) → `tools_ready` → `PREPARED`.
2. Editable chat lookup; then one `user_message` enters `STREAMING`.
3. `ChatToolBridge` injects registered tools into the tool retriever; events (`start` / `stream` / `tool` / `finish` / `error`) are sent as JSON on the same socket. Server may send `tool_call`; client replies `tool_result`.
4. After `finish`/`error` the connection closes (`CLOSED`). No multi-turn on one text socket. Multiple text/voice sockets may connect to the same `chat_uuid`; concurrent runs are still rejected by `chats:message:{uuid}` mutex (`chat_busy` / 1008).

### WebSocket `/{chat_uuid}/voice/`

Full-duplex voice sessions run on **Pipecat** (`fivcplayground.backends.pipecat`) via [`process_chat_speech_async`](../src/fivccliche/utils/chats/speeches.py). Text SSE still uses Strands `stream_async`; voice does **not**. Frontend/client tools are **not** integrated on this path.

Protocol:

1. [`ChatChannel`](../src/fivccliche/utils/chats/channels.py) accepts the socket and requires a first-frame JWT `auth`, then a JSON `start` (`stt_id` / `tts_id` / `language` / `voice`).
2. The handler loads the chat and the chat agent's `AgentConfig.extra`. If `extra.e2e_id` is a non-empty string and that **ModelConfig** exists, the session runs **end-to-end** with `chat.agent_id`'s AgentConfig plus that model, and ignores `stt_id` / `tts_id` (no local STT/TTS/VAD). If `e2e_id` is set but the model is missing → `4404`. If `e2e_id` is unset, cascade uses `chat.agent_id` and resolves `stt_id` / `tts_id` as **`start` → chat `AgentConfig.extra` → `"realtime"`**, loading a recognizer and synthesizer through `IUserSpeechProvider` for any `model_type`. Failures use `channel.fail_async`: missing chat/agent/config `4404`, bad params / config that fails to build `1003`, missing provider `1013`.
3. The session sends a JSON `ready` (`stt_id`, `tts_id`, `input` / `output` format and sample rate). Cascade defaults to PCM 16 kHz in / 24 kHz out; e2e may use the e2e model's `extra.input_sample_rate` / `output_sample_rate` (same defaults when omitted). Channel enters `PREPARED`, acquires `chats:message:{uuid}` (same mutex as SSE; busy closes `1008`), and hands the WebSocket to `FastAPIWebsocketTransport` with `ProtobufFrameSerializer`.
4. Media after `ready` is **Protobuf** (Pipecat frames). Clients must not send JSON control frames for audio turn-taking.
5. Cascade: `agent.run_async(..., stt=recognizer, tts=synthesizer, vad=SileroVADAnalyzer(...), ...)`. E2e: `stt=tts=vad=None` so playground uses the end-to-end realtime model (for example `provider: qwen_realtime`). `ChatChannel.begin_streaming()` marks `STREAMING`; Pipecat exclusively owns the socket after `ready`.

`ChatChannel` states: `CONNECTING` → `AUTHENTICATED` → `PREPARED` → `STREAMING` → `CLOSED`. See [`docs/superpowers/specs/2026-11-04-chat-frontend-tools-design.md`](superpowers/specs/2026-11-04-chat-frontend-tools-design.md).

Cascade voice LLMs use Pipecat providers such as `openai` or `ollama`. A Pipecat OpenAI model with `base_url` set defaults `supports_developer_role` to false, because compatible gateways reject the `developer` role. Set `ModelConfig.extra["supports_developer_role"]` to true to turn it back on. Chat `AgentConfig.extra` keys for voice: `e2e_id` (ModelConfig id), `stt_id`, `tts_id`, plus playground-honored `pipeline_params` / `idle_timeout_secs` on the chat agent. Both `UserLLM.extra` and `UserAgent.extra` are persisted as JSON and round-trip through HTTP CRUD.

`UserChat.updated_at` is set equal to `created_at` on create. It is refreshed when a new message is created (`create_chat_message_async`) and when a description is written (`PATCH /{chat_uuid}/`, `ChatDescribeJob`, and repository session description updates). Updating an existing message does not refresh it. List order stays `created_at` descending.

`PATCH /{chat_uuid}/` updates only a non-empty `description` (Editable lookup, 404 if not editable).
