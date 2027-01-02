# AGENTS.md

Project guidance for coding agents. Architecture and commands live in [CLAUDE.md](CLAUDE.md). Module layering, ownership, and HTTP CRUD live in [docs/architecture.md](docs/architecture.md). Follow those files unless a later instruction here is more specific.

## `services.interfaces` changes

**Before adding, editing, or deleting any file or symbol under `src/fivccliche/services/interfaces/`, stop and tell the user.** Name the file, the added or changed types/methods, and why the contract needs to change. Wait for an explicit yes. Do not treat a spec, plan, or earlier feature discussion as that approval. This includes new interface files, new methods on an existing interface, and new DTOs next to those interfaces.

Service interfaces identify the caller by `user_uuid` only. Do not add role or permission parameters such as `is_superuser` to interface methods, and do not pass them through `**kwargs`. Which objects a user may access is decided inside the implementation. `auth.py` is the only place that describes a user's role.

## `services.interfaces` design

Apply these when proposing an interface change. Details: [Service interface design](docs/architecture.md#service-interface-design).

- Propose the full signatures and wait for agreement before implementing against them. Leave unrelated interfaces as they are.
- Give a new capability its own file and standalone `IUser*Provider`. Do not attach lookup methods to `IUserConfigProvider`, which only hands out playground repositories and backends.
- Follow provider → repository → runtime object: `get_*_repository(user_uuid=None, **kwargs)`, then `get_*_async` / `list_*_async`. Use one repository per kind of object.
- Return ready-to-use objects. Do not expose stored config as DTOs, credentials, or DB sessions, and do not add a wrapper layer when a suitable runtime type already exists.
- Keep implementation choices out of signatures. The implementation decides access scope and behavior derived from stored config, such as whether speech is realtime.
- Name methods after what they return, matching existing vocabulary.
- Implementations live in the owning module's `services.py`, or in a `services/` package with one file per provider. Do not put them in loose module files or in `utils`.

## Version bump commits

Before changing `src/fivccliche/__init__.py` `__version__` (or any commit whose purpose is a release/version bump), run `make pre-release` (`make check` + `make test`) and only proceed if it exits 0. Do not bump the version on a failing tree.

## No thin wrappers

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

## HTTP filter models

HTTP list/filter models belong in that module's `filters.py` as a `FilterSet` subclass. Do not put them in `schemas.py` (`schemas.py` is request/response bodies only). Do not put module-specific filter fields in `utils/filters.py` (that file is the reusable FilterSet base). Do not inject FilterSet via `Depends`; handlers declare `Query()` params, call `parse`, then `filter` on statements.

## Config HTTP CRUD

User-scoped config HTTP CRUD is hand-written FastAPI handlers in [`agent_configs/routers.py`](src/fivccliche/modules/agent_configs/routers.py), same as `users`, `agent_chats`, and `agent_memories`. Extra routes (for example tools `index` / `probe`) live on the same routers. Shared SQL used by routers and playground repositories lives in that module's `utils.py`. Do not import SQL from `routers.py`. Do not `commit` inside module `utils.py`.

`api_key` is write-only via `Field(exclude=True)` on the schema (see [`src/fivccliche/modules/agent_configs/schemas.py`](src/fivccliche/modules/agent_configs/schemas.py)).

## HTTP resources and tables

- Model HTTP APIs as resources and use standard methods. Do not add verb routes for things that are a create or update, and do not add a route the client can avoid by simply not calling one.
- The current user's resource is `self` (`/users/self/`), never `me`.
- Any object that outside callers look up or reference by id uses a `uuid` primary key.
- A new kind of agent-referenced config follows tools and skills: its own table, `/configs/<plural>/` CRUD, and an `*_ids` list on `UserAgent`.

## Cross-module imports

Do not import sibling business modules under `src/fivccliche/modules/`. Use a registered service through `services.interfaces` for shared capabilities, or root `utils` for module-independent helpers. See [Dependencies between business modules](docs/architecture.md#dependencies-between-business-modules).

## Shared utility imports

Never import `fivccliche.modules` from `src/fivccliche/utils/` or its subpackages. Imports from `fivccliche.services.interfaces` are allowed. Keep module-dependent orchestration in its owning module; see [Module layering](docs/architecture.md#module-layering).
