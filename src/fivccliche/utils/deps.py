from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import cast

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fivcglue import IComponentSite, LazyValue, query_component
from fivcglue.interfaces import configs, mutexes
from sqlalchemy.ext.asyncio.session import AsyncSession

from fivccliche.services.implements import service_site
from fivccliche.services.interfaces.agent_chats import IUserChatProvider, IUserChatRunProvider
from fivccliche.services.interfaces.agent_configs import IUserConfigProvider
from fivccliche.services.interfaces.agent_contexts import IUserContextProvider
from fivccliche.services.interfaces.agent_images import IImageProvider
from fivccliche.services.interfaces.agent_memories import IUserMemoryProvider
from fivccliche.services.interfaces.agent_speeches import ISpeechProvider, IUserSpeechProvider
from fivccliche.services.interfaces.auth import IUser, IUserAuthenticator
from fivccliche.services.interfaces.db import IDatabase
from fivccliche.services.interfaces.storages import IStorageProvider
from fivccliche.utils.types import UNSET, UnsetType

default_security = HTTPBearer()
default_security_optional = HTTPBearer(auto_error=False)

default_config: LazyValue[configs.IConfig] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), configs.IConfig)
)

default_mutex_site: LazyValue[mutexes.IMutexSite] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), mutexes.IMutexSite)
)

default_db: LazyValue[IDatabase] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IDatabase)
)

"""Lazy-loaded database service instance. Call default_db() to get the IDatabase instance."""

default_auth: LazyValue[IUserAuthenticator] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserAuthenticator)
)

default_config_provider: LazyValue[IUserConfigProvider] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserConfigProvider)
)

default_context_provider: LazyValue[IUserContextProvider | None] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserContextProvider)
)

default_user_speech_provider: LazyValue[IUserSpeechProvider | None] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserSpeechProvider)
)

default_chat_provider: LazyValue[IUserChatProvider] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserChatProvider)
)

default_chat_run_provider: LazyValue[IUserChatRunProvider] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserChatRunProvider)
)

default_memory_provider: LazyValue[IUserMemoryProvider | None] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IUserMemoryProvider)
)

default_storage_provider: LazyValue[IStorageProvider | None] = LazyValue(
    lambda: query_component(cast(IComponentSite, service_site), IStorageProvider)
)


class SafeMutex(mutexes.IMutex):
    """IMutex wrapper that makes release idempotent per wrapper instance."""

    def __init__(self, mutex: mutexes.IMutex) -> None:
        self._mutex = mutex
        self._acquired = False
        self._released = False

    def acquire(
        self,
        expire: timedelta,
        timeout: timedelta | None = None,
        **kwargs,
    ) -> bool:
        acquired = cast("bool", self._mutex.acquire(expire=expire, timeout=timeout, **kwargs))
        if acquired:
            self._acquired = True
            self._released = False
        return acquired

    async def acquire_async(
        self,
        expire: timedelta,
        timeout: timedelta | None = None,
        **kwargs,
    ) -> bool:
        acquired = cast(
            "bool", await self._mutex.acquire_async(expire=expire, timeout=timeout, **kwargs)
        )
        if acquired:
            self._acquired = True
            self._released = False
        return acquired

    def release(self) -> bool:
        if not self._acquired:
            return False
        if self._released:
            return True

        released = cast("bool", self._mutex.release())
        if released:
            self._released = True
        return released

    async def release_async(self) -> bool:
        if not self._acquired:
            return False
        if self._released:
            return True

        released = cast("bool", await self._mutex.release_async())
        if released:
            self._released = True
        return released


class SafeMutexSite(mutexes.IMutexSite):
    """IMutexSite wrapper that returns SafeMutex instances."""

    def __init__(self, mutex_site: mutexes.IMutexSite) -> None:
        self._mutex_site = mutex_site

    def get_mutex(self, mtx_name: str) -> mutexes.IMutex | None:
        mutex = self._mutex_site.get_mutex(mtx_name)
        if mutex is None:
            return None
        return SafeMutex(mutex)


async def get_mutex_site_async() -> mutexes.IMutexSite | None:
    """Get the distributed mutex site for dependency injection."""
    mutex_site = default_mutex_site()
    return SafeMutexSite(mutex_site) if mutex_site else None


@asynccontextmanager
async def get_mutex_context_async(
    mtx_name: str,
    *,
    expire: timedelta,
    timeout: timedelta | None = None,
    mutex_site: mutexes.IMutexSite | UnsetType | None = UNSET,
) -> AsyncGenerator[mutexes.IMutex | None, None]:
    """Acquire a named mutex for the duration of the block.

    Pass an existing ``mutex_site`` to reuse it (same idea as passing ``session``
    to ``get_db_session_context_async``). When ``mutex_site`` is omitted, resolve
    via ``get_mutex_site_async``.

    Yields ``None`` when the site/mutex is missing or acquire fails (no release).
    On success, yields the acquired mutex and releases it in ``finally``.
    """
    site: mutexes.IMutexSite | None
    if isinstance(mutex_site, UnsetType):
        site = await get_mutex_site_async()
    else:
        site = mutex_site
    if site is None:
        yield None
        return

    mutex = site.get_mutex(mtx_name)
    if mutex is None:
        yield None
        return

    acquired = await mutex.acquire_async(expire=expire, timeout=timeout)
    if not acquired:
        yield None
        return

    try:
        yield mutex
    finally:
        await mutex.release_async()


async def get_db_session_async() -> AsyncGenerator[AsyncSession, None]:
    """Get an async database session for dependency injection."""
    db = default_db()
    async_session = db.create_session()
    try:
        yield async_session
    finally:
        await async_session.close()


@asynccontextmanager
async def get_db_session_context_async(
    session: AsyncSession | None = None,
) -> AsyncGenerator[AsyncSession, None]:
    """Reuse a caller-provided session, or open a short-lived one.

    Use this instead of ``get_db_session_async`` when you need to open a session
    directly (``async with get_db_session_context_async() as session:``). Pass an
    existing ``session`` to reuse it without closing. The bare
    ``get_db_session_async`` async generator is kept for FastAPI ``Depends``.

    Long-running tasks must omit ``session`` so each DB operation checks out a
    connection only for that call.
    """
    if session is not None:
        yield session
        return
    db = default_db()
    async_session = db.create_session()
    try:
        yield async_session
    finally:
        await async_session.close()


async def get_authenticator_async() -> IUserAuthenticator:
    """Get the user authenticator for dependency injection."""
    return cast(IUserAuthenticator, default_auth())


async def get_authenticated_user_async(
    credentials: HTTPAuthorizationCredentials = Depends(default_security),
    auth: IUserAuthenticator = Depends(get_authenticator_async),
) -> IUser:
    """Authenticate without holding a request-scoped DB session."""
    user = await auth.verify_credential_async(credentials.credentials)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def get_authenticated_user_optional_async(
    credentials: HTTPAuthorizationCredentials = Depends(default_security_optional),
) -> IUser | None:
    if not credentials:
        return None

    return cast(
        "IUser | None",
        await default_auth.verify_credential_async(credentials.credentials),
    )


async def get_admin_user_async(
    user: IUser = Depends(get_authenticated_user_async),
):
    """Get the admin user for dependency injection."""
    if not user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not a super user",
        )
    return user


async def get_config_async() -> configs.IConfig:
    """Get the config for dependency injection."""
    return cast(configs.IConfig, default_config())


async def get_config_provider_async() -> IUserConfigProvider:
    """Get the user config provider for dependency injection."""
    return cast(IUserConfigProvider, default_config_provider())


async def get_context_provider_async() -> IUserContextProvider | None:
    """Return the user context provider, or None if not registered."""
    return cast("IUserContextProvider | None", default_context_provider())


async def get_user_speech_provider_async() -> IUserSpeechProvider | None:
    """Return the user speech provider, or None if not registered."""
    return cast("IUserSpeechProvider | None", default_user_speech_provider())


async def get_chat_provider_async() -> IUserChatProvider:
    """Get the user chat provider for dependency injection."""
    return cast(IUserChatProvider, default_chat_provider())


async def get_chat_run_provider_async() -> IUserChatRunProvider:
    """Get the user chat run provider for dependency injection."""
    return cast(IUserChatRunProvider, default_chat_run_provider())


async def get_memory_provider_async() -> IUserMemoryProvider | None:
    """Return the memory provider, or None if not registered."""
    return cast("IUserMemoryProvider | None", default_memory_provider())


async def get_storage_provider_async(name: str = "") -> IStorageProvider | None:
    """Return the mounted storage provider, if one is registered."""
    if name:
        return cast(
            "IStorageProvider | None",
            query_component(cast(IComponentSite, service_site), IStorageProvider, name=name),
        )
    return cast("IStorageProvider | None", default_storage_provider())


async def get_speech_provider_async(name: str = "dashscope") -> ISpeechProvider | None:
    """Return a named speech provider, or None if not registered.

    Default ``name`` is ``dashscope`` (Flash). Use ``dashscope_realtime`` for
    the realtime provider.
    """
    return cast(
        "ISpeechProvider | None",
        query_component(cast(IComponentSite, service_site), ISpeechProvider, name=name),
    )


async def get_image_provider_async(name: str) -> IImageProvider | None:
    """Resolve the named image adapter registered in services.yml."""
    return cast(
        "IImageProvider | None",
        query_component(cast(IComponentSite, service_site), IImageProvider, name=name),
    )
