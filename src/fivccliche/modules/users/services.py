import logging
from datetime import datetime, timezone, timedelta

import jwt
from fastapi import FastAPI
from fivcglue import query_component, IComponentSite
from fivcglue.interfaces.caches import ICache
from fivcglue.interfaces.configs import IConfig

from fivccliche.services.implements.auth_remote import RemoteUserAuthenticatorImpl
from fivccliche.services.interfaces.auth import IUser, UserCredential
from fivccliche.services.interfaces.modules import IModule, IModuleJob
from fivccliche.utils.deps import get_db_session_context_async
from fivccliche.utils.types import to_float

from .jobs import ChangePasswordJob, CreateSuperuserJob
from .models import User
from .routers import router
from .sso import router as sso_router
from .utils import create_user_async, fill_missing_locale, get_user_async

logger = logging.getLogger(__name__)


class UserImpl(IUser):
    """User implementation."""

    def __init__(self, user: User):
        self.user = user

    @property
    def uuid(self) -> str:
        return self.user.uuid

    @property
    def username(self) -> str:
        return self.user.username

    @property
    def email(self) -> str:
        return str(self.user.email)

    @property
    def is_superuser(self) -> bool:
        return self.user.is_superuser


class UserAuthenticatorImpl(RemoteUserAuthenticatorImpl):
    """User authenticator implementation."""

    def __init__(self, component_site: IComponentSite, **kwargs):
        super().__init__(component_site, **kwargs)
        logger.info("users authenticator initialized")
        self.cache = query_component(component_site, ICache)
        config = query_component(component_site, IConfig)
        config = config.get_session("auth")
        self.token_expire_hours = to_float(config.get_value("EXPIRATION_HOURS"), 24)
        self.token_refresh_expire_hours = to_float(
            config.get_value("REFRESH_EXPIRATION_HOURS"), 168
        )

    def _create_access_token(
        self,
        user: User,
        issued_at: datetime | None = None,
        created_at: datetime | None = None,
    ) -> UserCredential:
        """Create an access JWT and a refresh JWT for a user."""
        if issued_at is None:
            issued_at = datetime.now(timezone.utc).replace(microsecond=0)
        if created_at is None:
            created_at = issued_at
        identity = {
            "sub": user.uuid,
            "username": user.username,
            "email": None if user.email is None else str(user.email),
            "iat": issued_at,
        }
        access_token = jwt.encode(
            {
                **identity,
                "is_superuser": user.is_superuser,
                "exp": issued_at + timedelta(hours=self.token_expire_hours),
            },
            self.token_secret_key,
            algorithm=self.token_algorithm,
        )
        refresh_token = jwt.encode(
            {
                **identity,
                "exp": issued_at + timedelta(hours=self.token_refresh_expire_hours),
                "created_at": int(created_at.timestamp()),
            },
            self.token_secret_key,
            algorithm=self.token_algorithm,
        )
        return UserCredential(
            access_token=access_token,
            expires_in=int(self.token_expire_hours * 3600),
            refresh_token=refresh_token,
            refresh_expires_in=int(self.token_refresh_expire_hours * 3600),
        )

    def _sign_in_marks(
        self, user: User, *, refresh_created_at: datetime | None = None
    ) -> tuple[datetime, datetime] | None:
        """Truncate now to UTC seconds, bump past prior signed_in_at, store on user."""
        now = datetime.now(timezone.utc).replace(microsecond=0)
        previous: datetime | None = None
        if user.signed_in_at is not None:
            previous = user.signed_in_at
            if previous.tzinfo is None:
                previous = previous.replace(tzinfo=timezone.utc)
            else:
                previous = previous.astimezone(timezone.utc)
            previous = previous.replace(microsecond=0)
            if refresh_created_at is not None and previous > refresh_created_at:
                return None
        created_mark = now
        if previous is not None and created_mark <= previous:
            created_mark = previous + timedelta(seconds=1)
        user.signed_in_at = created_mark
        return now, created_mark

    async def verify_credential_async(self, access_token: str, **kwargs) -> IUser | None:
        """Decode the token, and confirm superuser claims against the user table."""
        user = await super().verify_credential_async(access_token, **kwargs)
        if user is None or not user.is_superuser:
            return user
        async with get_db_session_context_async() as db_session:
            row = await get_user_async(db_session, user_uuid=user.uuid)
        if row is None or not row.is_active or not row.is_superuser:
            return None
        return user

    async def create_user_async(
        self,
        username: str,
        email: str | None = None,
        full_name: str | None = None,
        password: str | None = None,
        is_superuser: bool = False,
        preferences: dict | None = None,
        **kwargs,
    ) -> IUser | None:
        """Create a new user."""
        async with get_db_session_context_async() as db_session:
            user = await create_user_async(
                db_session,
                username=username,
                email=email,
                full_name=full_name,
                password=password,
                is_superuser=is_superuser,
                preferences=preferences,
            )
            await db_session.commit()
            await db_session.refresh(user)
            return UserImpl(user) if user else None

    async def create_credential_async(
        self,
        username: str,
        password: str,
        ignore_password: bool = False,
        **kwargs,
    ) -> UserCredential | None:
        """Login a user and return a credential."""
        async with get_db_session_context_async() as db_session:
            user = await get_user_async(db_session, username=username)
            if user and not ignore_password and not user.check_password(password):
                user = None
            if user and not user.is_active:
                user = None
            if not user:
                return None
            locale = kwargs.get("locale")
            if locale is not None:
                language, timezone_name = locale
                user.preferences = fill_missing_locale(user.preferences, language, timezone_name)
            marks = self._sign_in_marks(user)
            assert marks is not None
            now, created_mark = marks
            db_session.add(user)
            credential = self._create_access_token(user, now, created_mark)
            await db_session.commit()
            return credential

    async def create_sso_credential_async(
        self,
        username: str,
        attributes: dict,
        **kwargs,
    ) -> UserCredential | None:
        """Create a credential for SSO user.

        This method will get or create a user based on SSO authentication.
        If the user doesn't exist, it will be created without a password.

        Args:
            username: Username from SSO provider
            attributes: Additional attributes from SSO provider (may contain email, etc.)
            **kwargs: Additional arguments (ignored)

        Returns:
            UserCredential if successful, None otherwise
        """
        email = attributes.get("email") or attributes.get("mail")

        async with get_db_session_context_async() as db_session:
            user = await get_user_async(db_session, username=username)
            if not user:
                user = await create_user_async(
                    db_session,
                    username=username,
                    email=email,
                    password=None,  # SSO users don't have passwords
                    is_superuser=False,
                )

            if not user or not user.is_active:
                return None
            locale = kwargs.get("locale")
            if locale is not None:
                language, timezone_name = locale
                user.preferences = fill_missing_locale(user.preferences, language, timezone_name)
            marks = self._sign_in_marks(user)
            assert marks is not None
            now, created_mark = marks
            db_session.add(user)
            credential = self._create_access_token(user, now, created_mark)
            await db_session.commit()
            return credential

    async def refresh_credential_async(
        self,
        refresh_token: str,
        **kwargs,
    ) -> UserCredential | None:
        """Exchange a refresh token for a new credential."""
        try:
            payload = jwt.decode(
                refresh_token, self.token_secret_key, algorithms=[self.token_algorithm]
            )
        except jwt.InvalidTokenError:
            return None

        created_at = payload.get("created_at")
        user_uuid = payload.get("sub")
        username = payload.get("username")
        if "email" not in payload or "is_superuser" in payload:
            return None
        email = payload.get("email")
        if isinstance(created_at, bool) or not isinstance(created_at, int):
            return None
        if not isinstance(user_uuid, str) or not isinstance(username, str):
            return None
        if email is not None and not isinstance(email, str):
            return None

        async with get_db_session_context_async() as db_session:
            user = await get_user_async(db_session, user_uuid=user_uuid)
            if user is None or not user.is_active:
                return None
            locale = kwargs.get("locale")
            if locale is not None:
                language, timezone_name = locale
                user.preferences = fill_missing_locale(user.preferences, language, timezone_name)
            created = datetime.fromtimestamp(created_at, timezone.utc)
            marks = self._sign_in_marks(user, refresh_created_at=created)
            if marks is None:
                return None
            now, created_mark = marks
            db_session.add(user)
            credential = self._create_access_token(user, now, created_mark)
            await db_session.commit()
            return credential


class ModuleImpl(IModule):
    """User module implementation."""

    def __init__(self, component_site: IComponentSite, **kwargs):
        self._jobs: list[IModuleJob] = [
            CreateSuperuserJob(component_site),
            ChangePasswordJob(component_site),
        ]
        logger.info("users module initialized")

    @property
    def name(self):
        return "users"

    @property
    def description(self):
        return "User management module."

    def list_jobs(self) -> list[IModuleJob]:
        return list(self._jobs)

    def get_job(self, job_name: str) -> IModuleJob | None:
        for job in self._jobs:
            if job.name == job_name:
                return job
        return None

    def mount(self, app: FastAPI, **kwargs) -> None:
        logger.info("users module mounted")
        app.include_router(router, **kwargs)
        app.include_router(sso_router, **kwargs)
