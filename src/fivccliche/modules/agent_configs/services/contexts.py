"""Runtime user contexts backed by ``UserContext`` rows."""

import importlib
import inspect
from typing import Any, cast

from fivcglue import IComponentSite

from fivccliche.services.interfaces.agent_contexts import (
    IUserContext,
    IUserContextProvider,
    IUserContextRepository,
)
from fivccliche.utils.deps import get_db_session_context_async
from fivccliche.utils.filters import FilterReadableField, FilterSet, FilterSimpleField

from .. import models, utils
from ..filters import UserScopedReadableFilterSet


async def _invoke_context_callable_async(
    path: str, runtime_context: dict[str, Any]
) -> dict[str, str]:
    module_name, separator, attr_name = path.rpartition(".")
    if not separator or not module_name or not attr_name:
        raise ValueError(f"invalid user context function path: {path}")
    try:
        target = cast(Any, getattr(importlib.import_module(module_name), attr_name))
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"unable to import user context function: {path}") from exc

    result = (
        cast(Any, target)(**runtime_context)()
        if inspect.isclass(target)
        else target(**runtime_context)
    )
    if not inspect.isawaitable(result):
        raise ValueError(f"user context function must be async: {path}")
    values = await result
    if not isinstance(values, dict):
        raise ValueError(f"{path} must return a dict of string values")
    for key, value in values.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{path} must return string keys and string values")
        if key in utils.RESERVED_CONTEXT_KEYS:
            raise ValueError(f"{path} returned reserved key {key}")
    return values


class UserContextImpl(IUserContext):
    """Static text or a sequence of importable callables."""

    def __init__(
        self,
        context_id: str,
        *,
        functions: list[str] | None,
        text: str | None,
        is_global: bool,
    ):
        self._id = context_id
        self._is_global = is_global
        self._functions = list(functions or [])
        self._text = text

    async def __call__(self, **context: Any) -> dict[str, str]:
        if self._text is not None:
            if self._id in utils.RESERVED_CONTEXT_KEYS:
                raise ValueError(f"user context key {self._id} is reserved")
            return {self._id: self._text}
        if not self._functions:
            raise ValueError(f"user context {self._id} has no functions or text")
        if not self._is_global:
            raise ValueError(f"user context {self._id} functions require a global config")
        contributed: dict[str, str] = {}
        for path in self._functions:
            contributed.update(
                await _invoke_context_callable_async(path, {**context, **contributed})
            )
        return contributed


class UserContextRepositoryImpl(IUserContextRepository):
    """Active contexts owned by the user or global."""

    def __init__(self, user_uuid: str):
        self.user_uuid = user_uuid
        self._filters = UserScopedReadableFilterSet(
            models.UserContext.user_uuid, user_uuid, is_superuser=False
        )

    async def get_context_async(self, context_id: str, **kwargs) -> IUserContext | None:
        async with get_db_session_context_async() as db_session:
            row = await utils.get_user_scoped_async(
                db_session, models.UserContext, filters=self._filters, config_id=context_id
            )
            if row is None or not row.is_active:
                return None
            return UserContextImpl(
                row.id, functions=row.functions, text=row.text, is_global=row.user_uuid is None
            )

    async def list_contexts_async(
        self, *, agent_id: str | None = None, **kwargs
    ) -> list[IUserContext]:
        async with get_db_session_context_async() as db_session:
            if agent_id is None:
                filters = FilterSet(
                    [
                        FilterReadableField(
                            "readable",
                            models.UserContext.user_uuid,
                            self.user_uuid,
                            is_superuser=False,
                        ),
                        FilterSimpleField("is_active", models.UserContext.is_active),
                    ]
                )
                filters.parse(is_active=True)
                rows = await utils.list_user_scoped_async(
                    db_session,
                    models.UserContext,
                    filters=filters,
                    skip=kwargs.get("skip", 0),
                    limit=kwargs.get("limit", 100),
                )
                return [
                    UserContextImpl(
                        row.id,
                        functions=row.functions,
                        text=row.text,
                        is_global=row.user_uuid is None,
                    )
                    for row in rows
                ]

            agent = await utils.get_user_scoped_async(
                db_session,
                models.UserAgent,
                filters=UserScopedReadableFilterSet(
                    models.UserAgent.user_uuid, self.user_uuid, is_superuser=False
                ),
                config_id=agent_id,
            )
            contexts: list[IUserContext] = []
            for context_id in (agent.context_ids if agent is not None else None) or []:
                row = await utils.get_user_scoped_async(
                    db_session, models.UserContext, filters=self._filters, config_id=context_id
                )
                if row is None or not row.is_active:
                    raise ValueError(f"user context {context_id} not found or inactive")
                contexts.append(
                    UserContextImpl(
                        row.id,
                        functions=row.functions,
                        text=row.text,
                        is_global=row.user_uuid is None,
                    )
                )
            return contexts


class UserContextProviderImpl(IUserContextProvider):
    """User context provider implementation."""

    def __init__(self, component_site: IComponentSite, **kwargs):
        self.component_site = component_site

    def get_context_repository(
        self, user_uuid: str | None = None, **kwargs
    ) -> IUserContextRepository:
        assert user_uuid is not None, "user_uuid is required"
        return UserContextRepositoryImpl(user_uuid=user_uuid)
