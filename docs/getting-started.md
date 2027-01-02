# Getting Started

Run the real FivcCliche app. Do not add a `main.py`, `models.py`, or `database.py` — the CLI already creates the FastAPI application.

## Prerequisites

- Python 3.11 or higher
- [`uv`](https://docs.astral.sh/uv/)

## Install

```bash
cd FivcCliche
uv pip install -e ".[dev]"
```

## Database and admin user

Unset `DB_URL` to use embedded PostgreSQL via [pg0](https://github.com/vectorize-io/pg0) (instance name `fivccliche`). Or set `DB_URL` to any SQLAlchemy URL (for example `postgresql+asyncpg://...`).

```bash
python -m fivccliche.cli migrate
python -m fivccliche.cli exec users createsuperuser
```

`migrate` creates missing tables; it does not alter existing ones. Existing databases
created before `chat.updated_at` was added need:

```sql
ALTER TABLE chat ADD COLUMN updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
UPDATE chat SET updated_at = created_at;
```

Existing databases created before `chat_message.mutters` was added need:

```sql
ALTER TABLE chat_message ADD COLUMN mutters JSON;
```

Existing databases created before `user_agent.context_ids` was added need:

```sql
ALTER TABLE user_agent ADD COLUMN context_ids JSON;
```

`stdio` and `function` tools now run only as global configs. User-owned tools
with those transports are ignored at runtime, so recreate any that are still
needed as a superuser.

Deployments that supply their own `SERVICE_YAML` need these entries. Without
them, user contexts are skipped, cascade chat voice fails with
`provider_unmounted`, and `SpeechTranscribe` raises `ValueError`:

```yaml
- entries:
    - interface: fivccliche.services.interfaces.agent_contexts.IUserContextProvider
  class: fivccliche.modules.agent_configs.UserContextProviderImpl

- entries:
    - interface: fivccliche.services.interfaces.agent_speeches.IUserSpeechProvider
  class: fivccliche.modules.agent_configs.UserSpeechProviderImpl
```

## Run the server

```bash
make serve
# or
python -m fivccliche.cli serve
```

- API: http://localhost:8000
- OpenAPI: http://localhost:8000/docs
- Routes are mounted under `/api`

## Authenticate

Password login:

```bash
curl -X POST http://localhost:8000/api/users/login/ \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "your-password"}'
```

Refresh:

```bash
curl -X POST http://localhost:8000/api/users/login/ \
  -H "Content-Type: application/json" \
  -d '{"refresh_token": "<refresh_token>"}'
```

The JSON response contains `access_token`, `expires_in`, `refresh_token`, and `refresh_expires_in`. Send `Authorization: Bearer <access_token>` on later requests. The refresh token is not a Bearer token. It expires after `refresh_expires_in` seconds (default one week) even if it is never used.

Optional `language` and `timezone` on that login body, or on `GET /api/users/sso/login`, are stored in `preferences` when those keys are absent. The defaults are `zh-CN` and `Asia/Shanghai`. An invalid value returns 422. Change either key later with `PATCH /api/users/self/`.

Create and list user-scoped configs under `/api/configs/` (embeddings, models, asrs, agents, tools, skills, questions). Superusers create globals (`user_uuid` is null); regular users can read those but cannot update or delete them.

## Next

- [Architecture](architecture.md) — module layering, ownership, HTTP CRUD
- [Scheduled Tasks](scheduler.md) — per-module APScheduler jobs
- [Agent Memories](agent-memories.md) — optional Hindsight memory API
- [Speech recognition](agent_speeches.md) — optional ASR/TTS, chat Protobuf WebSocket voice
