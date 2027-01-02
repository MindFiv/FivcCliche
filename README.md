# Fivccliche

A **production-ready, multi-user backend framework** designed specifically for **AI agents**. Built with **FastAPI** and **SQLModel** for high-performance, type-safe async operations that handle concurrent AI agent requests at scale.

## ✨ Features

- **AI Agent Backend** - Purpose-built for multi-user AI agent interactions and orchestration
- **FastAPI** - Modern, fast web framework for building high-performance APIs with Python 3.11+
- **SQLModel** - SQL ORM combining SQLAlchemy and Pydantic for type-safe database operations
- **Async/Await** - Full async support for handling concurrent AI agent requests at scale
- **Type Safety** - Built-in type hints with Pydantic 2.0 validation for reliable data handling
- **Multi-User Support** - Designed for managing multiple AI agents with proper isolation and access control
- **Scheduled Tasks** - APScheduler-based per-module scheduled job support, wired through `IModule.mount`
- **Testing** - Pytest with async support for comprehensive test coverage
- **Code Quality** - Black, Ruff, and MyPy configured for professional code standards
- **Package Management** - `uv` for fast, reliable dependency management

## 🚀 Quick Start

### Prerequisites
- Python 3.11 or higher
- `uv` package manager ([install](https://docs.astral.sh/uv/))

### Installation

```bash
# Clone the repository
git clone https://github.com/MindFiv/FivcCliche.git
cd FivcCliche

# Install production dependencies
uv pip install -e .

# Or install with development tools
uv pip install -e ".[dev]"
```

### Using the CLI

The easiest way to run FivcCliche is using the built-in CLI:

```bash
python -m fivccliche.cli migrate            # Create missing tables
python -m fivccliche.cli exec users createsuperuser  # Interactive admin user
python -m fivccliche.cli serve              # Start the server
python -m fivccliche.cli jobs list          # List scheduled jobs
python -m fivccliche.cli info               # Show project information
python -m fivccliche.cli clean              # Clean temporary files and cache
```

Visit http://localhost:8000/docs for interactive API documentation.

### Configuration APIs

Authenticated users can manage user-scoped AI agent resources under `/configs/`.
Superusers create global configs (`user_uuid = null`) that regular users can read but not update
or delete.

- `/configs/embeddings/` - embedding provider/model configs
- `/configs/models/` - LLM provider/model configs with `id`, `description`, `provider`,
  `model`, `api_key`, `base_url`, `temperature`, `max_tokens`, optional nullable
  `enable_thinking`, `user_uuid`, `updated_at`, and `updated_user_uuid` fields.
  `enable_thinking = null` leaves provider behavior unchanged, `true` enables
  provider-supported thinking output, and `false` disables it.
- `/configs/agents/` - agent configs that compose models, tools, skills, and contexts
- `/configs/tools/` - tool configs, including MCP/function transports. Only superusers
  can configure `stdio` and `function` transports
- `/configs/skills/` - reusable skill configs and resources
- `/configs/contexts/` - static text or importable functions that add values to the
  runtime chat context for `${name}` placeholders in `system_prompt`. Agents reference
  them through `context_ids`. Only superusers can configure functions
- `/configs/questions/` - reusable user question configs with `id`, `question`, optional
  `answer`, `is_active`, `is_to_user`, `user_uuid`, `updated_at`, and `updated_user_uuid`
  fields. `is_to_user` defaults to `false` (the user asks the agent); `true` means the
  agent asks the user. List with `?is_active=true` or `?is_active=false` to filter by
  active state, and `?is_to_user=true` or `?is_to_user=false` to filter by direction

`python -m fivccliche.cli migrate` creates missing tables but does not alter existing
tables. Existing databases created before `user_llm.enable_thinking` was added need a
manual nullable boolean column on `user_llm` or a table rebuild. Existing databases
created before `user_question.is_to_user` was added need:

```sql
ALTER TABLE user_question ADD COLUMN is_to_user BOOLEAN NOT NULL DEFAULT FALSE;
```

Existing databases created before `chat.updated_at` was added need:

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

### CLI Options

```bash
# Custom host and port
python -m fivccliche.cli serve --host 127.0.0.1 --port 9000

# Production mode (no auto-reload)
python -m fivccliche.cli serve --no-reload

# Test configuration without running
python -m fivccliche.cli serve --dry-run

# Verbose output
python -m fivccliche.cli serve --verbose
```

## 📚 Documentation

For detailed information, see the documentation in the `docs/` folder:

- **[Getting Started](docs/getting-started.md)** - Install, migrate, run, and authenticate
- **[Architecture](docs/architecture.md)** - Module layering, ownership, HTTP CRUD
- **[Scheduled Tasks](docs/scheduler.md)** - Per-module APScheduler integration
- **[Agent Memories](docs/agent-memories.md)** - Optional Hindsight memory API

## 🛠️ Development

### CLI Commands
```bash
make format  # Format code with Black
make lint    # Lint with Ruff
make check   # Run all checks (format, lint, type check)
```

### Run Tests
```bash
pytest
pytest -v --cov=src  # With coverage
```

### Code Quality
```bash
black src/ tests/      # Format code
ruff check src/ tests/ # Lint code
mypy src/              # Type check
```

### Project Structure
```
fivccliche/
├── pyproject.toml
├── src/fivccliche/
│   ├── cli.py
│   ├── services/
│   ├── utils/
│   ├── settings/
│   └── modules/
│       ├── users/
│       ├── agent_configs/
│       ├── agent_chats/
│       └── agent_memories/
├── tests/
└── docs/
```

## 📦 Dependencies

**Production Core**: FastAPI, SQLModel, Uvicorn, Pydantic, SQLAlchemy, APScheduler

**CLI & Output**: Typer, Rich, python-dotenv

**Component System**: fivcglue, fivcplayground

**Development**: Pytest, Black, Ruff, MyPy, Coverage

See `pyproject.toml` for complete dependency list and versions.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

Charlie Zhang (sunnypig2002@gmail.com)

## 🔗 Links

- **Repository**: https://github.com/MindFiv/FivcCliche
- **FastAPI**: https://fastapi.tiangolo.com/
- **SQLModel**: https://sqlmodel.tiangolo.com/
- **Pydantic**: https://docs.pydantic.dev/
