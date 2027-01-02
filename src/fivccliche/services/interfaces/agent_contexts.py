from abc import abstractmethod
from typing import Any

from fivcglue import IComponent


class IUserContext(IComponent):
    """One runnable user context."""

    @abstractmethod
    async def __call__(self, **context: Any) -> dict[str, str]:
        """Return only the keys this context contributes.

        The caller merges the result. Raises ``ValueError`` when the context
        cannot produce string keys and values.
        """


class IUserContextRepository(IComponent):
    """Read-only access to a user's contexts."""

    @abstractmethod
    async def get_context_async(self, context_id: str, **kwargs) -> IUserContext | None:
        """Return a context by id, or None when unavailable."""

    @abstractmethod
    async def list_contexts_async(
        self, *, agent_id: str | None = None, **kwargs
    ) -> list[IUserContext]:
        """List contexts, or the contexts referenced by one agent.

        Without ``agent_id``, ``skip`` and ``limit`` page through available
        contexts. With ``agent_id``, return that agent's contexts in configured
        order, keeping duplicates, and ignore paging. An unknown agent yields
        ``[]``; an unavailable referenced context raises ``ValueError``.
        """


class IUserContextProvider(IComponent):
    """Factory for user-scoped context repositories."""

    @abstractmethod
    def get_context_repository(
        self, user_uuid: str | None = None, **kwargs
    ) -> IUserContextRepository:
        """Get the user context repository."""
