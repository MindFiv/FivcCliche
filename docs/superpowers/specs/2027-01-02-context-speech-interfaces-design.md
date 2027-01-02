# Context and Speech Interfaces Design

## Summary

Cross-module access to user contexts and user speech configs goes through
standalone providers. Their repositories return runtime objects, so stored
fields such as `functions`, `model_type`, and `api_key` stay inside
`modules/agent_configs`.

`IUserConfigProvider` goes back to exposing only playground repositories and
backends.

## Interface File Changes

| File under `src/fivccliche/services/interfaces/` | Change |
| --- | --- |
| `agent_chats.py` | Restore to `main`. Remove `IUserChatContext`; `get_chat_context` returns `dict`. |
| `agent_configs.py` | Restore to `main`, then remove `VoiceModelSettings`, `get_voice_settings_async`, and the unused `AsyncSession` and `dataclass` imports. `UserContextSettings` is dropped. |
| `agent_contexts.py` | New file with `IUserContext`, `IUserContextRepository`, and `IUserContextProvider`. |
| `agent_speeches.py` | Keep `ISpeechProvider` unchanged. Add `IUserASRRepository`, `IUserTTSRepository`, and `IUserSpeechProvider`. |

All new interfaces inherit `IComponent`, matching `IUserMemory`.

Interfaces receive only `user_uuid`. They take no `is_superuser` or other role
parameter, including through `**kwargs`, and they do not describe access rules.
Each implementation decides which objects that user may access.

## Context Interfaces

```python
class IUserContext(IComponent):
    """One runnable user context."""

    @abstractmethod
    async def __call__(self, **context: Any) -> dict[str, str]:
        """Return only the keys this context contributes."""


class IUserContextRepository(IComponent):
    """Read-only access to a user's contexts."""

    @abstractmethod
    async def get_context_async(self, context_id: str, **kwargs) -> IUserContext | None:
        """Return a context by id, or None when unavailable."""

    @abstractmethod
    async def list_contexts_async(
        self, *, agent_id: str | None = None, **kwargs
    ) -> list[IUserContext]:
        """List contexts, or the contexts referenced by one agent."""


class IUserContextProvider(IComponent):
    """Factory for user-scoped context repositories."""

    @abstractmethod
    def get_context_repository(
        self, user_uuid: str | None = None, **kwargs
    ) -> IUserContextRepository:
        """Get the user context repository."""
```

### Contract

- `IUserContext.__call__` returns only its own keys. The caller merges them.
- A text context returns `{id: text}`. A functions context runs each path in
  order. Each path receives the input context overlaid with keys from earlier
  paths in the same context.
- An invalid path, import failure, non-async callable, non-dict result, or
  non-string key or value raises `ValueError`. Exceptions raised by the
  callable itself propagate.
- Setting the reserved keys `user_uuid` or `chat_uuid`, or running `functions`
  from a user-owned row, raises `ValueError`.
- `get_context_async` returns `None` when the context is unavailable.
- `list_contexts_async(agent_id=...)` reads that agent's `context_ids` and
  returns one object per id in list order, keeping duplicates. A missing agent
  or `None` / `[]` `context_ids` returns `[]`. An unavailable referenced
  context raises `ValueError`. `skip` and `limit` are ignored in this mode.
- `list_contexts_async()` without `agent_id` lists available contexts
  ordered by id. `skip` defaults to 0 and `limit` to 100.
- Callers do not read `context_ids` from `AgentConfig`.

### Chat Flow

Text SSE, text WebSocket, and voice use the same sequence:

```python
context = chat_provider.get_chat_context(user_uuid, chat.context, chat_uuid=chat_uuid)
if context_provider is not None:
    repository = context_provider.get_context_repository(user_uuid=user_uuid)
    for user_context in await repository.list_contexts_async(agent_id=agent_id):
        context.update(await user_context(**{**context, "agent_id": agent_id}))
```

`agent_id` is visible to context callables and is not added to the dict passed
to the agent unless a callable returns it. The merged dict is not persisted.

`UserChatRunProviderImpl` resolves `IUserContextProvider` from its component
site and passes it to `UserChatRunImpl`. `stream_async` assembles context
inside the existing `try` / `finally` and timeout, so a failure releases the
chat mutex.

`process_chat_speech_async` accepts an optional `context_provider` and falls
back to `deps.get_context_provider_async()`. It assembles context before
acquiring the mutex, as today, and reports a failure as `context_failed`
(1011).

## Speech Interfaces

```python
class IUserASRRepository(IComponent):
    """Read-only access to a user's speech recognizers."""

    @abstractmethod
    async def get_recognizer_async(
        self,
        asr_id: str,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> SpeechRecognizer | None:
        """Return a recognizer by id, or None when unavailable.

        Raises ``RuntimeError`` when the backing ``ISpeechProvider`` is missing,
        and ``SpeechError`` when the instance cannot be built.
        """

    @abstractmethod
    async def list_recognizers_async(
        self,
        options: SpeechRecognizeOption | None = None,
        **kwargs,
    ) -> list[SpeechRecognizer]:
        """List usable recognizers built with ``options``.

        Entries that cannot be built are skipped. ``skip`` and ``limit`` page
        through stored entries.
        """


class IUserTTSRepository(IComponent):
    """Read-only access to a user's speech synthesizers."""

    @abstractmethod
    async def get_synthesizer_async(
        self,
        tts_id: str,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> SpeechSynthesizer | None:
        """Return a synthesizer by id, or None when unavailable.

        Raises ``RuntimeError`` when the backing ``ISpeechProvider`` is missing,
        and ``SpeechError`` when the instance cannot be built.
        """

    @abstractmethod
    async def list_synthesizers_async(
        self,
        options: SpeechSynthesisOption | None = None,
        **kwargs,
    ) -> list[SpeechSynthesizer]:
        """List usable synthesizers built with ``options``.

        Entries that cannot be built are skipped. ``skip`` and ``limit`` page
        through stored entries.
        """


class IUserSpeechProvider(IComponent):
    """Factory for user-scoped speech repositories."""

    @abstractmethod
    def get_asr_repository(self, user_uuid: str | None = None, **kwargs) -> IUserASRRepository:
        """Get the user ASR repository."""

    @abstractmethod
    def get_tts_repository(self, user_uuid: str | None = None, **kwargs) -> IUserTTSRepository:
        """Get the user TTS repository."""
```

### Contract

`ISpeechProvider` remains the vendor adapter registered by name and takes
credentials from its caller. `IUserSpeechProvider` is the user-facing entry
that resolves configs by id and keeps credentials internal. Options are fixed
at construction, so callers pass them on lookup. Whether an instance is
realtime is decided by the implementation.

Getting a recognizer or synthesizer:

1. Return `None` when the config is unavailable.
2. Resolve the named `ISpeechProvider` for `model_type`. If it is not
   registered, raise `RuntimeError`.
3. Call `get_recognizer` or `get_synthesizer` with `options` and the stored
   `api_key`, `model`, `base_url`, and `id`. Vendor `SpeechError` propagates.

Listing builds every instance with the same `options`, ordered by id.
`skip` defaults to
0 and `limit` to 100. Entries whose vendor provider is missing or that raise
`SpeechError` are skipped.

### Chat Voice Setup

`_load_realtime_voice_setup` no longer takes a DB session. It keeps resolving
`stt_id` and `tts_id` and building `options` as today, then gets the
recognizer followed by the synthesizer.

| Condition | Code | Close |
| --- | --- | --- |
| `IUserSpeechProvider` not registered | `provider_unmounted` | 1013 |
| Lookup returns `None` | `asr_not_found` / `tts_not_found` | 4404 |
| Lookup raises `SpeechError` | `invalid_asr` / `invalid_tts` | 1003 |
| Lookup raises `RuntimeError` | `provider_unmounted` | 1013 |

`invalid_asr` / `invalid_tts` use fixed messages so vendor details stay
internal. Other error messages are unchanged.

`SpeechTranscribe` uses `IUserASRRepository` and ignores any `is_superuser`
value in its context. Unavailable configs and providers still raise
`ValueError("No speech provider specified")`.

### Behavior Differences

- Chat voice setup accepts non-realtime configs. A `SpeechError` while
  building an instance is reported as `invalid_asr` / `invalid_tts`.
- The implementation no longer considers `is_superuser`. A superuser, like any
  other user, can load only their own and global ASR or TTS configs.
- When several setup problems occur together, the first reported error can
  differ. An unregistered `IUserSpeechProvider` is reported before lookups,
  and any ASR error is reported before any TTS error.

## Implementation and Registration

- Implementations live in `modules/agent_configs/services/contexts.py` and
  `services/speeches.py`. Tables and HTTP CRUD stay in `modules/agent_configs`.
- Each repository call opens a short-lived DB session. Returned objects hold a
  copy of the needed fields and no session.
- The default implementations expose the caller's own and global rows for
  every user, using `UserScopedReadableFilterSet(..., is_superuser=False)`.
  The context implementation also treats inactive rows as unavailable.
- `UserContextProviderImpl` and `UserSpeechProviderImpl` require `user_uuid`,
  like `UserConfigProviderImpl`.
- `services.yml` registers both providers without a name.
- `utils/deps.py` adds `get_context_provider_async()` and
  `get_user_speech_provider_async()`. Both return `None` when unregistered.
- Callable loading and validation move from `utils/chats/user_contexts.py`
  into `modules/agent_configs`, and that file is deleted.
- Existing ASR/TTS probe routes inside `agent_configs` are unchanged.

## Testing

- Context repository: ownership, inactive filtering, plain listing, agent
  order and duplicates, empty `context_ids`, and missing referenced ids.
- Context objects: text, class and function callables, ordering inside one
  row, and each failure case.
- Text and voice runs merge contexts in order and work without a registered
  provider. A text-run failure releases the mutex.
- Speech repository: ownership, including that a superuser cannot load another
  user's config through chat voice setup, credential forwarding, non-realtime configs,
  unmounted vendor provider, and listing. `SpeechTranscribe` ignores
  `is_superuser` from context.
- Chat voice setup keeps each existing error code.

## Documentation

Update `AGENTS.md`, `CLAUDE.md`, `README.md`, `docs/architecture.md`,
`docs/agent_speeches.md`, `docs/getting-started.md`, and the
runtime section of `2027-01-01-user-context-design.md`.
