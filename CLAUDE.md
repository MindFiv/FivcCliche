# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Layering, ownership, and HTTP CRUD: [docs/architecture.md](docs/architecture.md). Scheduled jobs: [docs/scheduler.md](docs/scheduler.md). Memories: [docs/agent-memories.md](docs/agent-memories.md). Speech / ASR / TTS: [docs/agent_speeches.md](docs/agent_speeches.md). Storage: [docs/storages.md](docs/storages.md). Agent rules that override this file: [AGENTS.md](AGENTS.md). Getting started: [docs/getting-started.md](docs/getting-started.md).

**`services.interfaces` is a user-owned contract.** Before adding, editing, or deleting any file or symbol under `src/fivccliche/services/interfaces/`, stop and tell the user. Name the file, the added or changed types/methods, and why the contract needs to change. Wait for an explicit yes. A spec, plan, or earlier feature discussion is not that approval. Service interfaces identify the caller by `user_uuid` only. Do not add role or permission parameters such as `is_superuser` to interface methods, and do not pass them through `**kwargs`. Which objects a user may access is decided inside the implementation. `auth.py` is the only place that describes a user's role. Design rules for new interfaces: [Service interface design](docs/architecture.md#service-interface-design).

## Project Overview

FivcCliche is a multi-user FastAPI backend framework for AI agents. It uses SQLModel (SQLAlchemy + Pydantic) for async database operations, `fivcglue` for dependency injection/component composition, and `fivcplayground` for AI agent capabilities. Python ≥3.11 required.

## Common Commands

```bash
# Package manager is uv
make install-dev          # Install with dev dependencies
make serve                # Start uvicorn dev server with auto-reload (0.0.0.0:8000)

# Code quality
make format               # Black formatter (line-length: 100)
make lint                 # Ruff linter
make typecheck            # MyPy type checker
make check                # All three above
make pre-release          # check + test; required before a version bump commit

# Testing
make test                 # pytest -v
make test-cov             # pytest with HTML coverage report
pytest tests/test_users_api.py -v              # Run a single test file
pytest tests/test_users_api.py::test_name -v   # Run a single test

# CLI
python -m fivccliche.cli serve                 # Start server
python -m fivccliche.cli migrate               # Initialize database tables
python -m fivccliche.cli exec users createsuperuser  # Create admin user (interactive)
python -m fivccliche.cli exec users changepassword   # Change a user's password (interactive)
python -m fivccliche.cli jobs list             # List scheduled jobs
python -m fivccliche.cli jobs show <module> <job>
python -m fivccliche.cli exec <module> <job>   # Same as: jobs exec <module> <job>
```

API tests share [`tests/conftest.py`](tests/conftest.py) (`make_api_client`: isolated pg0 Postgres DB, admin user, session override).

## Architecture

### Dependency Injection via fivcglue

Components are registered in `src/fivccliche/settings/services.yml` mapping interfaces to implementations. The `IComponentSite` registry resolves dependencies. Services are lazy-loaded via `LazyValue` in `src/fivccliche/utils/deps.py`.

Key interfaces (in `src/fivccliche/services/interfaces/`):
- `IDatabase` → `DatabaseImpl` — async engine/session management
- `IUserAuthenticator` → `UserAuthenticatorImpl` — JWT auth, password hashing (Argon2)
- `IUserConfigProvider` → `UserConfigProviderImpl` — LLM/embedding/tool/agent config repos
- `IUserContextProvider` → `UserContextProviderImpl` — `get_context_repository(user_uuid)` yields `IUserContextRepository`; `list_contexts_async(agent_id=...)` returns the agent's `IUserContext` objects, and `await user_context(**context)` returns the keys to merge into the chat context.
- `IUserChatProvider` → `UserChatProviderImpl` — conversation repos and chat context
- `IUserSpeechProvider` → `UserSpeechProviderImpl` — `get_asr_repository(user_uuid)` / `get_tts_repository(user_uuid)` yield `IUserASRRepository` / `IUserTTSRepository`, which return recognizers and synthesizers without exposing credentials.
- `IUserMemoryProvider` → optional `UserMemoryProviderImpl` (Hindsight; requires separate `hindsight-client`)
- `ISpeechProvider` → named DashScope providers `dashscope` (native HTTP) and `dashscope_realtime` (DashScope SDK streaming ASR/TTS). `get_speech_provider_async(name=...)` returns a vendor adapter that creates `fivcplayground.speeches.SpeechRecognizer` / `SpeechSynthesizer` from caller-supplied credentials. Chat voice and `SpeechTranscribe` go through `IUserSpeechProvider`. Chat voice is a Protobuf WebSocket (`WEBSOCKET /api/chats/{chat_uuid}/voice/`) via Pipecat `FastAPIWebsocketTransport`. Chat `AgentConfig.extra.e2e_id` selects an end-to-end `ModelConfig` id used with the chat agent (`stt=tts=vad=None`); otherwise cascade uses `extra.stt_id` / `extra.tts_id` (overridable by the WS `start` frame) plus Silero VAD. Text SSE stays on Strands. `UserASR.model_type` / `UserTTS.model_type` select the adapter `name`. A Pipecat OpenAI model with `base_url` defaults `supports_developer_role` to false; `ModelConfig.extra["supports_developer_role"]` turns it on.
- `IStorageProvider` → `S3StorageProvider` (default; swap to `OssStorageProvider` in `services.yml`) — `get_storage(name=None, key_prefix=…)` yields `IStorage` (upload/download/peek/delete); optional `StorageFolder` binds bucket+prefix; cleanup is scheduled by the `storages` module.
- `IModule` / `IModuleSite` → module registration and FastAPI app mounting

### Module Pattern

Each module in `src/fivccliche/modules/` uses this layout:
- `models.py` — SQLModel tables (UUID primary keys, required for any externally referenced object)
- `schemas.py` — Pydantic request/response bodies only
- `filters.py` — optional; HTTP list FilterSet (or extra Query params), only when list has extra filters
- `utils.py` — optional; SQL shared by routers and services/jobs/CLI (stages writes; callers commit)
- `routers.py` — FastAPI handlers (HTTP-only SQL is written here)
- `services.py` — `ModuleImpl` (registers routers) plus provider/authenticator implementations; not a `UserService` business layer. May be a `services/` package with one file per provider (see `agent_configs/services/`)

Modules: `users`, `agent_configs`, `agent_chats`, `agent_memories`, `storages`. All mounted under `/api`.

HTTP CRUD is hand-written FastAPI handlers in each module's `routers.py`. Design resource-oriented routes and use `self` for the current user's resource ([rules](docs/architecture.md#http-resources-and-tables)). Shared helpers: [`src/fivccliche/utils/filters.py`](src/fivccliche/utils/filters.py) (`FilterSet` / `FilterField` base; not module filter fields; not a route Depends), [`src/fivccliche/utils/deps.py`](src/fivccliche/utils/deps.py).

### Ownership

For regular users, list/get returns the caller's rows plus globals (`user_uuid is None`). Lists always use Readable with `is_superuser=False`; superusers may use Readable with `is_superuser=True` only to retrieve one known instance for debugging. Create: superuser gets `user_uuid=None`, everyone else their own uuid. Update/delete look up via `FilterEditableField` (superuser may change globals; missing/uneditable rows are 404). Details: [docs/architecture.md](docs/architecture.md).

HTTP list/get returns inactive tools/skills/contexts. Playground and context repositories filter `is_active` themselves so agents never pick up disabled configs.

### Scheduled Tasks

Modules expose jobs via `IModule.list_jobs` / `get_job` (`IModuleJob`: `name`, `config`, `run_async`). `IModuleSite` registers them with `list_modules` / `get_module`. `ModuleSiteImpl.create_application` creates a single `AsyncIOScheduler`, attaches it to `app.state.scheduler`, mounts routers via `module.mount(app, ...)`, then registers each job whose `config` is not `None` onto the scheduler (`config is None` skips `add_job`). Lifespan starts/stops the scheduler. CLI: `fivccliche jobs list|show|exec`, and `fivccliche exec` is the same as `jobs exec`. `jobs show` and `jobs exec` locate the module with `get_module`. `agent_chats` lists `ChatDescribeJob` with `config is None` (not scheduled); the SSE message handler starts it through `BackgroundTasks`. The memorize job is still **not** on `list_jobs()`. Chat runs use `UserChatRunProviderImpl`. See [docs/scheduler.md](docs/scheduler.md).

### Authentication Flow

JWT-based (HS256). Login, SSO, and impersonation read the user row and reject `is_active=False` before issuing an access token and a refresh token. Access-token claims are `sub`, `username`, `email`, `is_superuser`, `iat`, and `exp`. Refresh-token claims are `sub`, `username`, `email`, `iat`, `exp`, and `created_at` (the same second written to `user.signed_in_at`). A refresh token has no `is_superuser` claim. Its `exp` is `iat` plus `REFRESH_EXPIRATION_HOURS`, and `jwt.decode` rejects it after that. A later login, SSO, impersonation, or successful refresh moves `signed_in_at` and invalidates refresh tokens whose `created_at` is earlier. `POST /api/users/login/` accepts either `username` plus `password`, or `refresh_token`. `POST /api/users/login/` accepts optional `language` and `timezone`. `GET /api/users/sso/login` accepts the same names as query parameters. A missing value, JSON `null`, or `""` uses `zh-CN` and `Asia/Shanghai` for a preferences key that is absent. A present language must match `^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$` and a present timezone must be an IANA name, or the response is 422 with `language must be a tag such as zh-CN.` or `timezone must be an IANA name such as Asia/Shanghai.` An existing `language` or `timezone` key is not overwritten. Impersonation does not write them. Later changes go through `PATCH /api/users/self/`. Bearer and WebSocket checks decode the access token via `get_authenticated_user_async` and reject a JWT that contains `created_at`. Ordinary users are not read from the user table again. When the claims say `is_superuser`, the local authenticator loads that row and accepts the token only if it is still an active superuser. SSO via CAS is in `modules/users/sso.py`. Configurable via env vars: `SECRET_KEY`, `ALGORITHM`, `EXPIRATION_HOURS` (default 24), `REFRESH_EXPIRATION_HOURS` (default 168).

### Database

Default: embedded PostgreSQL via [pg0](https://github.com/vectorize-io/pg0) (`Pg0(name="fivccliche")`) when `DB_URL` is unset; SQLAlchemy uses `postgresql+asyncpg://...`. Set `DB_URL` to point at an external Postgres (or explicit SQLite). Tests use a session-scoped pg0 instance (`fivccliche-test`) with an isolated database per fixture / API client.

## Code Style

- Black: line-length 100, target Python 3.11-3.12
- Ruff: rules `E, F, W, I, N, UP, B, A, C4, PIE, PT, RUF`; ignores `E501, I001, B008, UP017`
- MyPy: Python 3.11, `warn_return_any = true`
- Full async/await throughout; use `AsyncSession` for all DB operations
- Type annotations expected on function signatures

### No thin wrappers

Do not extract one-liners or 2–4 line pass-throughs into named helpers. They lengthen the call chain without reducing complexity. Repeat a few lines at the call site instead.

Do not wrap, for example:

- `session.add` + `commit` + `refresh`
- `session.delete` + `commit`
- `None if user.is_superuser else user.uuid`
- `config.to_schema(...)` / `Schema.model_validate(...)`
- `datetime.now(timezone.utc)`
- an assert that only forwards error-message strings to another assert

Ownership visibility SQL belongs in `FilterReadableField` / `FilterEditableField` (via module FilterSets), not in ad-hoc named helpers around a single WHERE. Do not add get/list/count/delete wrappers around those helpers. Module `utils.py` must not `commit`; callers own the transaction.

This applies to every refactor, cleanup, and shared-layer extraction. Extract only logic with real rules (uuid/id dual lookup plus user-or-global visibility).

### HTTP filter models

HTTP list/filter models belong in that module's `filters.py` as a `FilterSet` subclass. Do not put them in `schemas.py` (`schemas.py` is request/response bodies only). Do not put module-specific filter fields in `utils/filters.py` (that file is the reusable FilterSet base). Do not inject FilterSet via `Depends`; handlers declare `Query()` params, call `parse`, then `filter` on statements.
