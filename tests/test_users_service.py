"""Unit tests for user service layer."""

from unittest.mock import Mock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col, select

from fivccliche.modules.users import utils as methods
from fivccliche.modules.users.models import User
from fivccliche.modules.users.services import UserAuthenticatorImpl
from fivccliche.services.implements.auth_remote import (
    RemoteUserAuthenticatorImpl,
    RemoteUserImpl,
)


@pytest.fixture(autouse=True)
async def patch_db_session_context(session: AsyncSession):
    from contextlib import asynccontextmanager
    from unittest.mock import patch

    @asynccontextmanager
    async def override_ctx(*_args, **_kwargs):
        yield session

    with patch(
        "fivccliche.modules.users.services.get_db_session_context_async",
        override_ctx,
    ):
        yield


class TestUserService:
    """Test cases for user service functions."""

    def test_hash_password(self):
        """Test password hashing."""
        password = "test_password_123"
        user = User(username="testuser")
        user.change_password(password)
        assert user.hashed_password != password
        assert len(user.hashed_password) > 0

    def test_verify_password_correct(self):
        """Test password verification with correct password."""
        password = "test_password_123"
        user = User(username="testuser")
        user.change_password(password)
        assert user.check_password(password) is True

    def test_verify_password_incorrect(self):
        """Test password verification with incorrect password."""
        password = "test_password_123"
        wrong_password = "wrong_password"
        user = User(username="testuser")
        user.change_password(password)
        assert user.check_password(wrong_password) is False

    async def test_create_user(self, session: AsyncSession):
        """Test creating a new user."""
        user = await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )

        assert user.uuid is not None
        assert user.username == "testuser"
        assert user.email == "test@example.com"
        assert user.hashed_password != "password123"
        assert user.is_active is True
        assert user.is_superuser is False

    async def test_create_user_without_email(self, session: AsyncSession):
        """Test creating a new user without email."""
        user = await methods.create_user_async(
            session,
            username="testuser",
            email=None,
            password="password123",
        )

        assert user.uuid is not None
        assert user.username == "testuser"
        assert user.email is None
        assert user.hashed_password != "password123"
        assert user.is_active is True
        assert user.is_superuser is False

    async def test_create_user_with_preferences(self, session: AsyncSession):
        """Test creating a user with JSON preferences."""
        preferences = {"theme": "dark", "notifications": {"email": True}}

        user = await methods.create_user_async(
            session,
            username="prefuser",
            email="pref@example.com",
            password="password123",
            preferences=preferences,
        )

        assert user.preferences == preferences

    async def test_create_user_with_full_name(self, session: AsyncSession):
        """Test creating a user with a full name."""
        user = await methods.create_user_async(
            session,
            username="nameuser",
            email="name@example.com",
            password="password123",
            full_name="Name User",
        )

        assert user.full_name == "Name User"

    async def test_get_user_by_uuid(self, session: AsyncSession):
        """Test getting a user by ID."""
        created_user = await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )
        retrieved_user = await methods.get_user_async(session, user_uuid=created_user.uuid)

        assert retrieved_user is not None
        assert retrieved_user.uuid == created_user.uuid
        assert retrieved_user.username == "testuser"

    async def test_get_user_by_username(self, session: AsyncSession):
        """Test getting a user by username."""
        await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )
        user = await methods.get_user_async(session, username="testuser")

        assert user is not None
        assert user.username == "testuser"

    async def test_get_user_by_email(self, session: AsyncSession):
        """Test getting a user by email."""
        await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )
        user = await methods.get_user_async(session, email="test@example.com")

        assert user is not None
        assert user.email == "test@example.com"

    async def test_get_all_users(self, session: AsyncSession):
        """Test getting all users."""
        for i in range(3):
            await methods.create_user_async(
                session,
                username=f"user{i}",
                email=f"user{i}@example.com",
                password="password123",
            )

        result = await session.execute(select(User).order_by(col(User.created_at).asc()))
        users = list(result.scalars().all())
        assert len(users) == 3

    async def test_get_all_users_pagination(self, session: AsyncSession):
        """Test getting users with pagination."""
        for i in range(5):
            await methods.create_user_async(
                session,
                username=f"user{i}",
                email=f"user{i}@example.com",
                password="password123",
            )

        result = await session.execute(
            select(User).order_by(col(User.created_at).asc()).offset(0).limit(2)
        )
        users = list(result.scalars().all())
        assert len(users) == 2

    async def test_update_user(self, session: AsyncSession):
        """Test updating a user."""
        user = await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )

        updated_user = await methods.update_user_async(session, user, username="newusername")

        assert updated_user.username == "newusername"

    async def test_update_user_replaces_preferences(self, session: AsyncSession):
        """Test updating a user's JSON preferences replaces the previous object."""
        user = await methods.create_user_async(
            session,
            username="prefuser",
            email="pref@example.com",
            password="password123",
            preferences={"theme": "light", "locale": "en-US"},
        )

        updated_user = await methods.update_user_async(
            session,
            user,
            preferences={"theme": "dark"},
        )

        assert updated_user.preferences == {"theme": "dark"}

    async def test_update_user_clears_preferences(self, session: AsyncSession):
        """Test updating a user's JSON preferences to None clears them."""
        user = await methods.create_user_async(
            session,
            username="prefuser",
            email="pref@example.com",
            password="password123",
            preferences={"theme": "light"},
        )

        updated_user = await methods.update_user_async(session, user, preferences=None)

        assert updated_user.preferences is None

    async def test_update_user_replaces_and_clears_full_name(self, session: AsyncSession):
        """Test updating a user's full name can replace and clear it."""
        user = await methods.create_user_async(
            session,
            username="nameuser",
            email="name@example.com",
            password="password123",
            full_name="Original Name",
        )

        updated_user = await methods.update_user_async(session, user, full_name="New Name")
        assert updated_user.full_name == "New Name"

        cleared_user = await methods.update_user_async(session, updated_user, full_name=None)
        assert cleared_user.full_name is None

    async def test_delete_user(self, session: AsyncSession):
        """Test deleting a user."""
        user = await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )
        await session.commit()
        await session.delete(user)
        await session.commit()

        retrieved_user = await methods.get_user_async(session, user_uuid=user.uuid)
        assert retrieved_user is None

    async def test_authenticate_user_success(self, session: AsyncSession):
        """Test successful user authentication."""
        await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )

        user = await methods.get_user_async(session, username="testuser")
        assert user is not None
        assert user.check_password("password123")
        assert user.username == "testuser"

    async def test_authenticate_user_wrong_password(self, session: AsyncSession):
        """Test authentication with wrong password."""
        await methods.create_user_async(
            session,
            username="testuser",
            email="test@example.com",
            password="password123",
        )

        user = await methods.get_user_async(session, username="testuser")
        assert user is not None
        assert not user.check_password("wrongpassword")

    async def test_authenticate_user_not_found(self, session: AsyncSession):
        """Test authentication with non-existent user."""
        user = await methods.get_user_async(session, username="nonexistent")
        assert user is None


class TestSSOAuthentication:
    """Test cases for SSO authentication functionality."""

    @pytest.fixture
    def mock_cache(self):
        """Create a mock cache for testing."""
        return Mock()

    @pytest.fixture
    def mock_config(self):
        """Create a mock config for testing."""
        config_session = Mock()
        config_session.get_value.side_effect = lambda key: {
            "EXPIRATION_HOURS": "12",
            "ALGORITHM": "HS256",
            "SECRET_KEY": "test-secret-key",
        }.get(key)

        config = Mock()
        config.get_session.return_value = config_session
        return config

    @pytest.fixture
    def authenticator(self, mock_cache, mock_config):
        """Create a UserAuthenticatorImpl instance with mocked dependencies."""

        def query_side_effect(site, interface):
            from fivcglue.interfaces.caches import ICache
            from fivcglue.interfaces.configs import IConfig

            if interface == ICache:
                return mock_cache
            elif interface == IConfig:
                return mock_config
            return None

        with (
            patch(
                "fivccliche.modules.users.services.query_component",
                side_effect=query_side_effect,
            ),
            patch(
                "fivccliche.services.implements.auth_remote.query_component",
                side_effect=query_side_effect,
            ),
        ):
            authenticator = UserAuthenticatorImpl(Mock())
            return authenticator

    async def test_create_sso_credential_new_user(
        self, authenticator, mock_cache, session: AsyncSession
    ):
        """Test creating SSO credential for a new user."""
        # Create SSO credential for a user that doesn't exist yet
        credential = await authenticator.create_sso_credential_async(
            username="ssouser",
            attributes={"email": "sso@example.com"},
        )

        # Verify credential was created
        assert credential is not None
        assert credential.access_token is not None
        assert credential.expires_in > 0

        # Verify user was created in database
        user = await methods.get_user_async(session, username="ssouser")
        assert user is not None
        assert user.username == "ssouser"
        assert user.email == "sso@example.com"
        assert user.hashed_password is None  # SSO users don't have passwords

    async def test_create_sso_credential_existing_user(
        self, authenticator, mock_cache, session: AsyncSession
    ):
        """Test creating SSO credential for an existing user."""
        # Create a user first
        existing_user = await methods.create_user_async(
            session,
            username="existinguser",
            email="existing@example.com",
            password=None,
        )

        # Create SSO credential for existing user
        credential = await authenticator.create_sso_credential_async(
            username="existinguser",
            attributes={"email": "different@example.com"},  # Different email in attributes
        )

        # Verify credential was created
        assert credential is not None
        assert credential.access_token is not None
        assert credential.expires_in > 0

        # Verify user still exists with original email (not updated)
        user = await methods.get_user_async(session, username="existinguser")
        assert user is not None
        assert user.uuid == existing_user.uuid
        assert user.email == "existing@example.com"  # Email should not change

    async def test_create_sso_credential_without_email(
        self, authenticator, mock_cache, session: AsyncSession
    ):
        """Test creating SSO credential without email in attributes."""
        # Create SSO credential without email
        credential = await authenticator.create_sso_credential_async(
            username="noemailuser",
            attributes={},
        )

        # Verify credential was created
        assert credential is not None
        assert credential.access_token is not None

        # Verify user was created without email
        user = await methods.get_user_async(session, username="noemailuser")
        assert user is not None
        assert user.username == "noemailuser"
        assert user.email is None
        assert user.hashed_password is None  # SSO users don't have passwords

    async def test_create_sso_credential_inactive_user(self, authenticator, session: AsyncSession):
        """Inactive users do not receive an SSO access token."""
        user = await methods.create_user_async(
            session,
            username="inactive-sso",
            email="inactive-sso@example.com",
            password=None,
        )
        user.is_active = False
        session.add(user)
        await session.commit()

        credential = await authenticator.create_sso_credential_async(
            username="inactive-sso",
            attributes={"email": "inactive-sso@example.com"},
        )

        assert credential is None
        stored = await methods.get_user_async(session, username="inactive-sso")
        assert stored is not None
        assert stored.signed_in_at is None

    async def test_sso_credential_refresh_matches_signed_in_at(
        self, authenticator, session: AsyncSession
    ):
        """SSO stores signed_in_at at the refresh token created_at."""
        import jwt

        credential = await authenticator.create_sso_credential_async(
            username="ssorefresh",
            attributes={"email": "ssorefresh@example.com"},
        )
        assert credential is not None
        assert credential.expires_in == 43200
        assert credential.refresh_expires_in == 604800
        payload = jwt.decode(
            credential.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )
        user = await methods.get_user_async(session, username="ssorefresh")
        assert user is not None
        assert user.signed_in_at is not None
        assert int(user.signed_in_at.timestamp()) == payload["created_at"]
        assert "is_superuser" not in payload
        assert payload["exp"] == int(payload["iat"]) + credential.refresh_expires_in
        access_payload = jwt.decode(
            credential.access_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )
        assert "created_at" not in access_payload
        assert access_payload["is_superuser"] is False

    async def test_sso_does_not_rewind_signed_in_at(self, authenticator, session: AsyncSession):
        """SSO must not move signed_in_at backward and revive a dead refresh token."""
        from datetime import datetime, timedelta, timezone

        await methods.create_user_async(
            session,
            username="ssorewind",
            email="ssorewind@example.com",
            password=None,
        )
        first = await authenticator.create_credential_async("ssorewind", "", ignore_password=True)
        assert first is not None
        second = await authenticator.refresh_credential_async(first.refresh_token)
        assert second is not None
        assert await authenticator.refresh_credential_async(first.refresh_token) is None

        user = await methods.get_user_async(session, username="ssorewind")
        assert user is not None
        ahead = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=30)
        user.signed_in_at = ahead
        session.add(user)
        await session.commit()

        sso = await authenticator.create_sso_credential_async(
            username="ssorewind",
            attributes={"email": "ssorewind@example.com"},
        )
        assert sso is not None
        assert await authenticator.refresh_credential_async(first.refresh_token) is None
        await session.refresh(user)
        assert user.signed_in_at is not None
        assert user.signed_in_at.replace(tzinfo=timezone.utc) >= ahead.replace(tzinfo=timezone.utc)

    async def test_sso_locale_fills_only_missing_keys(self, authenticator, session: AsyncSession):
        """SSO locale fills absent keys and leaves a call without locale unchanged."""
        untouched = await authenticator.create_sso_credential_async(
            username="sso-no-locale",
            attributes={"email": "sso-no-locale@example.com"},
        )
        assert untouched is not None
        stored = await methods.get_user_async(session, username="sso-no-locale")
        assert stored is not None
        assert stored.preferences is None

        defaults = await authenticator.create_sso_credential_async(
            username="sso-default-locale",
            attributes={"email": "sso-default-locale@example.com"},
            locale=(None, None),
        )
        assert defaults is not None
        default_user = await methods.get_user_async(session, username="sso-default-locale")
        assert default_user is not None
        assert default_user.preferences == {"language": "zh-CN", "timezone": "Asia/Shanghai"}

        given = await authenticator.create_sso_credential_async(
            username="sso-given-locale",
            attributes={"email": "sso-given-locale@example.com"},
            locale=("en-US", "UTC"),
        )
        assert given is not None
        given_user = await methods.get_user_async(session, username="sso-given-locale")
        assert given_user is not None
        assert given_user.preferences == {"language": "en-US", "timezone": "UTC"}

        given_user.preferences = {"language": "fr-FR", "theme": "dark"}
        session.add(given_user)
        await session.commit()
        again = await authenticator.create_sso_credential_async(
            username="sso-given-locale",
            attributes={"email": "sso-given-locale@example.com"},
            locale=("en-US", None),
        )
        assert again is not None
        await session.refresh(given_user)
        assert given_user.preferences == {
            "language": "fr-FR",
            "theme": "dark",
            "timezone": "Asia/Shanghai",
        }


class TestUserAuthenticatorCaching:
    """Test cases for UserAuthenticatorImpl caching functionality."""

    @pytest.fixture
    def mock_cache(self):
        """Create a mock cache for testing."""
        return Mock()

    @pytest.fixture
    def mock_config(self):
        """Create a mock config for testing."""
        config_session = Mock()
        config_session.get_value.side_effect = lambda key: {
            "EXPIRATION_HOURS": "12",
            "ALGORITHM": "HS256",
            "SECRET_KEY": "test-secret-key",
        }.get(key)

        config = Mock()
        config.get_session.return_value = config_session
        return config

    @pytest.fixture
    def mock_component_site(self, mock_cache, mock_config):
        """Create a mock component site for testing."""
        component_site = Mock()

        def query_component_side_effect(site, interface):
            from fivcglue.interfaces.caches import ICache
            from fivcglue.interfaces.configs import IConfig

            if interface == ICache:
                return mock_cache
            elif interface == IConfig:
                return mock_config
            return None

        with patch(
            "fivccliche.modules.users.services.query_component",
            side_effect=query_component_side_effect,
        ):
            yield component_site

    @pytest.fixture
    def authenticator(self, mock_cache, mock_config):
        """Create a UserAuthenticatorImpl instance with mocked dependencies."""

        def query_side_effect(site, interface):
            from fivcglue.interfaces.caches import ICache
            from fivcglue.interfaces.configs import IConfig

            if interface == ICache:
                return mock_cache
            elif interface == IConfig:
                return mock_config
            return None

        with (
            patch(
                "fivccliche.modules.users.services.query_component",
                side_effect=query_side_effect,
            ),
            patch(
                "fivccliche.services.implements.auth_remote.query_component",
                side_effect=query_side_effect,
            ),
        ):
            authenticator = UserAuthenticatorImpl(Mock())
            return authenticator

    async def test_cache_hit_verification(self, authenticator, mock_cache, session: AsyncSession):
        """Verification uses token claims and does not read the cache."""
        # Create a test user
        user = await methods.create_user_async(
            session,
            username="cacheuser",
            email="cache@example.com",
            password="password123",
        )

        credential = authenticator._create_access_token(user)
        token = credential.access_token

        result = await authenticator.verify_credential_async(token)

        assert result is not None
        assert result.uuid == user.uuid
        assert result.username == user.username
        assert result.email == user.email
        assert result.is_superuser == user.is_superuser
        mock_cache.get_value.assert_not_called()

    async def test_verify_does_not_open_database(self, authenticator, session: AsyncSession):
        """Verification reads claims and does not open a user database session."""
        user = await methods.create_user_async(
            session,
            username="dbuser",
            email="db@example.com",
            password="password123",
            is_superuser=False,
        )
        credential = authenticator._create_access_token(user)
        user.is_superuser = True

        def fail_open(*_args, **_kwargs):
            raise AssertionError("verify must not open a database session")

        with patch(
            "fivccliche.modules.users.services.get_db_session_context_async",
            fail_open,
        ):
            result = await authenticator.verify_credential_async(credential.access_token)

        assert result is not None
        assert result.uuid == user.uuid
        assert result.username == "dbuser"
        assert result.email == "db@example.com"
        assert result.is_superuser is False

    async def test_superuser_claim_requires_active_superuser_row(
        self, authenticator, session: AsyncSession
    ):
        """A superuser claim is honored only while that row is still an active superuser."""
        user = await methods.create_user_async(
            session,
            username="superuser",
            email="super@example.com",
            password="password123",
            is_superuser=True,
        )
        credential = authenticator._create_access_token(user)
        await session.commit()

        result = await authenticator.verify_credential_async(credential.access_token)
        assert result is not None
        assert result.uuid == user.uuid
        assert result.is_superuser is True

        user.is_superuser = False
        session.add(user)
        await session.commit()
        assert await authenticator.verify_credential_async(credential.access_token) is None

        user.is_superuser = True
        user.is_active = False
        session.add(user)
        await session.commit()
        assert await authenticator.verify_credential_async(credential.access_token) is None

    async def test_invalid_token_not_cached(self, authenticator, mock_cache, session: AsyncSession):
        """Test that invalid tokens don't trigger cache operations."""
        invalid_token = "invalid.token.format"

        # Setup cache
        mock_cache.get_value.return_value = None

        # Verify invalid token
        result = await authenticator.verify_credential_async(invalid_token)

        # Should return None
        assert result is None

        # Cache should not be set for invalid tokens
        mock_cache.set_value.assert_not_called()

    async def test_expired_token_not_cached(self, authenticator, mock_cache, session: AsyncSession):
        """Test that expired tokens don't trigger cache operations."""
        from datetime import datetime, timezone, timedelta
        import jwt

        # Create an expired token
        time_now = datetime.now(timezone.utc)
        time_expire = time_now - timedelta(hours=1)  # Expired 1 hour ago

        expired_token = jwt.encode(
            {
                "sub": "test-user-id",
                "username": "expired-user",
                "email": "expired@example.com",
                "is_superuser": False,
                "iat": time_now,
                "exp": time_expire,
            },
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )

        # Setup cache
        mock_cache.get_value.return_value = None

        # Verify expired token
        result = await authenticator.verify_credential_async(expired_token)

        # Should return None
        assert result is None

        # Cache should not be set for expired tokens
        mock_cache.set_value.assert_not_called()

    async def test_token_isolation_different_users(
        self, authenticator, mock_cache, session: AsyncSession
    ):
        """Test that different users' tokens are cached separately."""
        # Create two test users
        user1 = await methods.create_user_async(
            session,
            username="user1cache",
            email="user1cache@example.com",
            password="password123",
        )

        user2 = await methods.create_user_async(
            session,
            username="user2cache",
            email="user2cache@example.com",
            password="password123",
        )

        # Create tokens for both users
        credential1 = authenticator._create_access_token(user1)
        token1 = credential1.access_token
        credential2 = authenticator._create_access_token(user2)
        token2 = credential2.access_token

        # Setup cache to return None initially
        mock_cache.get_value.return_value = None

        # Verify token1
        result1 = await authenticator.verify_credential_async(token1)
        assert result1.uuid == user1.uuid

        # Verify token2
        result2 = await authenticator.verify_credential_async(token2)
        assert result2 is not None
        assert result2.uuid == user2.uuid

    async def test_token_missing_claims_rejected(self, authenticator):
        """Tokens that only carry a subject are rejected."""
        from datetime import datetime, timezone, timedelta
        import jwt

        now = datetime.now(timezone.utc)
        token = jwt.encode(
            {
                "sub": "test-user-id",
                "iat": now,
                "exp": now + timedelta(hours=1),
            },
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )

        assert await authenticator.verify_credential_async(token) is None

    async def test_user_impl_wrapping(self, authenticator, session: AsyncSession):
        """Verified principals come from token claims."""
        user = await methods.create_user_async(
            session,
            username="impluser",
            email="impl@example.com",
            password="password123",
        )

        credential = authenticator._create_access_token(user)
        result = await authenticator.verify_credential_async(credential.access_token)

        assert isinstance(result, RemoteUserImpl)
        assert result.uuid == user.uuid
        assert result.username == user.username
        assert result.email == user.email
        assert result.is_superuser == user.is_superuser

    async def test_remote_authenticator_verifies_local_token(
        self, authenticator, mock_config, session: AsyncSession
    ):
        """A remote authenticator with the same secret reads claims from a local token."""
        from datetime import datetime, timezone, timedelta
        import jwt

        user = await methods.create_user_async(
            session,
            username="remoteuser",
            email="remote@example.com",
            password="password123",
            is_superuser=True,
        )
        credential = authenticator._create_access_token(user)

        with patch("fivccliche.services.implements.auth_remote.query_component") as mock_query:
            mock_query.return_value = mock_config
            remote = RemoteUserAuthenticatorImpl(Mock())

        result = await remote.verify_credential_async(credential.access_token)
        assert isinstance(result, RemoteUserImpl)
        assert result.uuid == user.uuid
        assert result.username == user.username
        assert result.email == user.email
        assert result.is_superuser is True

        now = datetime.now(timezone.utc)
        missing_claims = jwt.encode(
            {"sub": user.uuid, "iat": now, "exp": now + timedelta(hours=1)},
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )
        assert await remote.verify_credential_async(missing_claims) is None

        expired = jwt.encode(
            {
                "sub": user.uuid,
                "username": user.username,
                "email": user.email,
                "is_superuser": True,
                "iat": now,
                "exp": now - timedelta(hours=1),
            },
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )
        assert await remote.verify_credential_async(expired) is None


class TestTokenVerification:
    @pytest.fixture
    def mock_cache(self):
        """Create a mock cache for testing."""
        return Mock()

    @pytest.fixture
    def mock_config(self):
        """Create a mock config for testing."""
        config_session = Mock()
        config_session.get_value.side_effect = lambda key: {
            "EXPIRATION_HOURS": "12",
            "ALGORITHM": "HS256",
            "SECRET_KEY": "test-secret-key",
        }.get(key)

        config = Mock()
        config.get_session.return_value = config_session
        return config

    @pytest.fixture
    def authenticator(self, mock_cache, mock_config):
        """Create a UserAuthenticatorImpl instance with mocked dependencies."""

        def query_side_effect(site, interface):
            from fivcglue.interfaces.caches import ICache
            from fivcglue.interfaces.configs import IConfig

            if interface == ICache:
                return mock_cache
            elif interface == IConfig:
                return mock_config
            return None

        with (
            patch(
                "fivccliche.modules.users.services.query_component",
                side_effect=query_side_effect,
            ),
            patch(
                "fivccliche.services.implements.auth_remote.query_component",
                side_effect=query_side_effect,
            ),
        ):
            authenticator = UserAuthenticatorImpl(Mock())
            return authenticator

    async def test_refresh_token_is_not_an_access_token(self, authenticator, session: AsyncSession):
        """A refresh JWT cannot authorize a Bearer request."""
        user = await methods.create_user_async(
            session,
            username="bearerrefresh",
            email="bearerrefresh@example.com",
            password="password123",
        )
        credential = authenticator._create_access_token(user)
        assert await authenticator.verify_credential_async(credential.access_token) is not None
        assert await authenticator.verify_credential_async(credential.refresh_token) is None


class TestRefreshCredential:
    """Refresh token exchange."""

    @pytest.fixture
    def mock_cache(self):
        return Mock()

    @pytest.fixture
    def mock_config(self):
        config_session = Mock()
        config_session.get_value.side_effect = lambda key: {
            "EXPIRATION_HOURS": "12",
            "ALGORITHM": "HS256",
            "SECRET_KEY": "test-secret-key",
        }.get(key)
        config = Mock()
        config.get_session.return_value = config_session
        return config

    @pytest.fixture
    def authenticator(self, mock_cache, mock_config):
        def query_side_effect(site, interface):
            from fivcglue.interfaces.caches import ICache
            from fivcglue.interfaces.configs import IConfig

            if interface == ICache:
                return mock_cache
            if interface == IConfig:
                return mock_config
            return None

        with (
            patch(
                "fivccliche.modules.users.services.query_component",
                side_effect=query_side_effect,
            ),
            patch(
                "fivccliche.services.implements.auth_remote.query_component",
                side_effect=query_side_effect,
            ),
        ):
            return UserAuthenticatorImpl(Mock())

    async def test_refresh_rotates_token(self, authenticator, session: AsyncSession):
        """The presented refresh token dies and the new one can be exchanged."""
        import jwt
        from datetime import datetime, timedelta, timezone

        await methods.create_user_async(
            session,
            username="rotuser",
            email="rot@example.com",
            password="password123",
        )
        first = await authenticator.create_credential_async("rotuser", "password123")
        assert first is not None
        second = await authenticator.refresh_credential_async(first.refresh_token)
        assert second is not None
        assert second.refresh_token != first.refresh_token
        assert await authenticator.refresh_credential_async(first.refresh_token) is None
        third = await authenticator.refresh_credential_async(second.refresh_token)
        assert third is not None
        user = await methods.get_user_async(session, username="rotuser")
        assert user is not None
        assert (
            int(user.signed_in_at.timestamp())
            == jwt.decode(
                third.refresh_token,
                authenticator.token_secret_key,
                algorithms=[authenticator.token_algorithm],
            )["created_at"]
        )

        issued = jwt.decode(
            third.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )["created_at"]
        user.signed_in_at = datetime.fromtimestamp(issued, timezone.utc)
        session.add(user)
        await session.commit()
        same_time = await authenticator.refresh_credential_async(third.refresh_token)
        assert same_time is not None

        same_created = jwt.decode(
            same_time.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )["created_at"]
        user.signed_in_at = datetime.fromtimestamp(same_created, timezone.utc) + timedelta(
            seconds=1
        )
        kept = user.signed_in_at
        session.add(user)
        await session.commit()
        assert await authenticator.refresh_credential_async(same_time.refresh_token) is None
        await session.refresh(user)
        assert user.signed_in_at == kept

    async def test_refresh_accepts_naive_signed_in_at_equal_created_at(
        self, authenticator, session: AsyncSession
    ):
        """SQLite naive signed_in_at must compare safely with aware refresh created_at."""
        import jwt
        from datetime import datetime

        await methods.create_user_async(
            session,
            username="naive-signed-in",
            email="naive@example.com",
            password="password123",
        )
        credential = await authenticator.create_credential_async("naive-signed-in", "password123")
        assert credential is not None
        created_at = jwt.decode(
            credential.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )["created_at"]
        user = await methods.get_user_async(session, username="naive-signed-in")
        assert user is not None
        user.signed_in_at = datetime.utcfromtimestamp(created_at)
        session.add(user)
        await session.commit()

        refreshed = await authenticator.refresh_credential_async(credential.refresh_token)
        assert refreshed is not None

    async def test_refresh_inactive_user_does_not_write_signed_in_at(
        self, authenticator, session: AsyncSession
    ):
        """An inactive user cannot refresh, and signed_in_at stays put."""
        await methods.create_user_async(
            session,
            username="inactive-refresh",
            email="inactive-refresh@example.com",
            password="password123",
        )
        credential = await authenticator.create_credential_async("inactive-refresh", "password123")
        assert credential is not None
        user = await methods.get_user_async(session, username="inactive-refresh")
        assert user is not None
        kept = user.signed_in_at
        user.is_active = False
        session.add(user)
        await session.commit()
        assert await authenticator.refresh_credential_async(credential.refresh_token) is None
        await session.refresh(user)
        assert user.signed_in_at == kept

    async def test_refresh_rejects_access_token(self, authenticator, session: AsyncSession):
        """An access token is not a refresh token."""
        await methods.create_user_async(
            session,
            username="access-as-refresh",
            email="access-as-refresh@example.com",
            password="password123",
        )
        credential = await authenticator.create_credential_async("access-as-refresh", "password123")
        assert credential is not None
        assert await authenticator.refresh_credential_async(credential.access_token) is None

    async def test_refresh_omits_superuser_and_expires(self, authenticator, session: AsyncSession):
        """Refresh tokens expire and do not carry an admin claim."""
        import jwt
        from datetime import datetime, timedelta, timezone

        await methods.create_user_async(
            session,
            username="refresh-claims",
            email="refresh-claims@example.com",
            password="password123",
            is_superuser=True,
        )
        credential = await authenticator.create_credential_async("refresh-claims", "password123")
        assert credential is not None
        payload = jwt.decode(
            credential.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )
        assert "is_superuser" not in payload
        assert payload["exp"] == int(payload["iat"]) + credential.refresh_expires_in
        expired = jwt.encode(
            {**payload, "exp": datetime.now(timezone.utc) - timedelta(seconds=5)},
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )
        assert await authenticator.refresh_credential_async(expired) is None
        with_admin_claim = jwt.encode(
            {**payload, "is_superuser": True},
            authenticator.token_secret_key,
            algorithm=authenticator.token_algorithm,
        )
        assert await authenticator.refresh_credential_async(with_admin_claim) is None
        refreshed = await authenticator.refresh_credential_async(credential.refresh_token)
        assert refreshed is not None
        access_payload = jwt.decode(
            refreshed.access_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )
        assert access_payload["is_superuser"] is True

    async def test_remote_refresh_is_not_implemented(self, mock_config):
        """Remote verifiers do not exchange refresh tokens."""
        with patch(
            "fivccliche.services.implements.auth_remote.query_component",
            return_value=mock_config,
        ):
            remote = RemoteUserAuthenticatorImpl(Mock())
        with pytest.raises(NotImplementedError):
            await remote.refresh_credential_async("not-a-token")
