# Refresh Token Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Issue a JWT refresh token with every credential and exchange it for a new pair on `POST /api/users/login/`, invalidating it when `signed_in_at` moves later than `created_at`.

**Architecture:** `UserAuthenticatorImpl` signs both JWTs from one second-truncated timestamp and stores that timestamp on `user.signed_in_at`. Refresh decodes the JWT, compares `created_at` with `signed_in_at`, then writes a new timestamp and a new pair. The login route accepts either a password body or a refresh-token body. Bearer verification rejects any JWT that contains `created_at`.

**Tech Stack:** FastAPI, Pydantic v2, PyJWT, SQLModel async sessions, pytest with `asyncio_mode = auto`, existing pg0 API client in `tests/conftest.py`.

## Global Constraints

- Python `>=3.11`. Black line length 100. Do not bump `src/fivccliche/__init__.py`.
- No new HTTP route. Refresh uses `POST /users/login/`.
- Do not store refresh tokens in `ICache`.
- `EXPIRATION_HOURS` default is `24`. `REFRESH_EXPIRATION_HOURS` default is `168`. A configured value wins.
- Access JWT claims: `sub`, `username`, `email`, `is_superuser`, `iat`, `exp`. Refresh JWT adds integer `created_at`.
- `signed_in_at > created_at` makes the refresh token invalid. Equal timestamps stay valid.
- Password failure detail stays `Invalid username or password`. Refresh failure detail is `Invalid refresh token`.
- 422 both-credentials detail: `Provide either username and password or a refresh token, not both.`
- 422 incomplete-body detail: `Provide username and password, or a refresh token.`
- Only `""` counts as an absent body field. A string of spaces counts as present.
- `RemoteUserAuthenticatorImpl.refresh_credential_async` raises `NotImplementedError`.
- Do not extract a helper whose only job is to forward three lines. Repeat the `issued_at` assignment at each caller.
- Module `utils.py` does not commit. Callers commit.

**Spec:** `docs/superpowers/specs/2026-12-10-refresh-token-design.md`

Continue on branch `cursor/refresh-token-design-5b42`. The spec commit is already on that branch.

---

## File Structure

- Modify `src/fivccliche/services/interfaces/auth.py`: credential fields and `refresh_credential_async`.
- Modify `src/fivccliche/services/implements/auth_remote.py`: reject `created_at` on Bearer verify; remote refresh raises `NotImplementedError`.
- Modify `src/fivccliche/modules/users/services.py`: lifetimes, both JWTs, `signed_in_at`, refresh exchange.
- Modify `src/fivccliche/modules/users/schemas.py`: login body rule and response fields.
- Modify `src/fivccliche/modules/users/routers.py`: login branches, both success responses include the refresh fields.
- Modify `tests/test_users_api.py` and `tests/test_users_service.py`.
- Modify `CLAUDE.md` and `docs/getting-started.md`.

`_create_access_token(user, issued_at=None)` keeps its name. Callers that already pass only `user` still receive an access token without `created_at`, plus a refresh token.

---

### Task 1: Issue both tokens

**Files:**
- Modify: `src/fivccliche/services/interfaces/auth.py`
- Modify: `src/fivccliche/modules/users/services.py`
- Modify: `src/fivccliche/modules/users/schemas.py` (`UserLoginResponse` only)
- Modify: `src/fivccliche/modules/users/routers.py` (both `UserLoginResponse` returns)
- Test: `tests/test_users_api.py`
- Test: `tests/test_users_service.py`

**Interfaces:**
- Consumes: existing `create_credential_async` and `create_sso_credential_async`.
- Produces: `UserCredential.refresh_token: str`, `UserCredential.refresh_expires_in: int`. `UserLoginResponse` has the same two required fields. `_create_access_token(self, user: User, issued_at: datetime | None = None) -> UserCredential`.

- [ ] **Step 1: Write the failing tests**

Add this test to `TestUsersAPI` in `tests/test_users_api.py`:

```python
def test_login_returns_refresh_token_with_default_lifetimes(self, client: TestClient):
    """Default access lifetime is one day and refresh lifetime is seven days."""
    admin_headers = self._get_admin_headers(client)
    client.post(
        "/users/",
        json={
            "username": "refreshuser",
            "email": "refresh@example.com",
            "password": "password123",
        },
        headers=admin_headers,
    )
    response = client.post(
        "/users/login",
        json={"username": "refreshuser", "password": "password123"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["expires_in"] == 86400
    assert data["refresh_expires_in"] == 604800
    assert len(data["refresh_token"]) > 0
```

Add this test to `TestSSOAuthentication` in `tests/test_users_service.py`. The class fixture already sets `EXPIRATION_HOURS` to `"12"` and leaves `REFRESH_EXPIRATION_HOURS` unset:

```python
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
    access_payload = jwt.decode(
        credential.access_token,
        authenticator.token_secret_key,
        algorithms=[authenticator.token_algorithm],
    )
    assert "created_at" not in access_payload
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_users_api.py::TestUsersAPI::test_login_returns_refresh_token_with_default_lifetimes tests/test_users_service.py::TestSSOAuthentication::test_sso_credential_refresh_matches_signed_in_at -v`

Expected: FAIL. The API response has no `refresh_expires_in`. The service credential has no `refresh_token`.

- [ ] **Step 3: Write the minimal implementation**

In `UserCredential` add:

```python
refresh_token: str = Field(..., description="JWT refresh token")
refresh_expires_in: int = Field(..., description="Refresh token lifetime in seconds")
```

In `UserLoginResponse` add:

```python
refresh_token: str = Field(..., description="JWT refresh token")
refresh_expires_in: int = Field(..., description="Refresh token lifetime in seconds")
```

In both router returns (`login_user_async` and `impersonate_user_async`) pass the two new fields:

```python
return schemas.UserLoginResponse(
    access_token=credential.access_token,
    expires_in=credential.expires_in,
    refresh_token=credential.refresh_token,
    refresh_expires_in=credential.refresh_expires_in,
)
```

In `UserAuthenticatorImpl.__init__`, change the access default and read the refresh lifetime:

```python
self.token_expire_hours = to_float(config.get_value("EXPIRATION_HOURS"), 24)
self.token_refresh_expire_hours = to_float(config.get_value("REFRESH_EXPIRATION_HOURS"), 168)
```

Replace `_create_access_token` with:

```python
def _create_access_token(self, user: User, issued_at: datetime | None = None) -> UserCredential:
    """Create an access JWT and a refresh JWT for a user."""
    if issued_at is None:
        issued_at = datetime.now(timezone.utc).replace(microsecond=0)
    claims = {
        "sub": user.uuid,
        "username": user.username,
        "email": None if user.email is None else str(user.email),
        "is_superuser": user.is_superuser,
        "iat": issued_at,
    }
    access_token = jwt.encode(
        {**claims, "exp": issued_at + timedelta(hours=self.token_expire_hours)},
        self.token_secret_key,
        algorithm=self.token_algorithm,
    )
    refresh_token = jwt.encode(
        {
            **claims,
            "exp": issued_at + timedelta(hours=self.token_refresh_expire_hours),
            "created_at": int(issued_at.timestamp()),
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
```

In `create_credential_async` and `create_sso_credential_async`, replace the `signed_in_at = datetime.now(...)` plus `_create_access_token(user)` pair with:

```python
issued_at = datetime.now(timezone.utc).replace(microsecond=0)
user.signed_in_at = issued_at
db_session.add(user)
credential = self._create_access_token(user, issued_at)
await db_session.commit()
return credential
```

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_users_api.py::TestUsersAPI::test_login_returns_refresh_token_with_default_lifetimes tests/test_users_service.py::TestSSOAuthentication tests/test_users_api.py::TestImpersonateUser::test_impersonate_success -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/services/interfaces/auth.py \
  src/fivccliche/modules/users/services.py \
  src/fivccliche/modules/users/schemas.py \
  src/fivccliche/modules/users/routers.py \
  tests/test_users_api.py tests/test_users_service.py
git commit -m "feat(auth): issue a JWT refresh token with each credential"
```

---

### Task 2: Reject a refresh token used as a Bearer token

**Files:**
- Modify: `src/fivccliche/services/implements/auth_remote.py`
- Test: `tests/test_users_service.py`

**Interfaces:**
- Consumes: `UserCredential.refresh_token` from Task 1.
- Produces: `verify_credential_async` returns `None` when the payload contains `created_at`.

- [ ] **Step 1: Write the failing test**

Add to `TestTokenVerification`:

```python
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
```

- [ ] **Step 2: Run the test and verify it fails**

Run: `pytest tests/test_users_service.py::TestTokenVerification::test_refresh_token_is_not_an_access_token -v`

Expected: FAIL because `verify_credential_async(credential.refresh_token)` returns a user.

- [ ] **Step 3: Write the minimal implementation**

In `RemoteUserAuthenticatorImpl.verify_credential_async`, immediately after a successful `jwt.decode` and before reading `sub`:

```python
if "created_at" in payload:
    return None
```

- [ ] **Step 4: Run the test and verify it passes**

Run: `pytest tests/test_users_service.py::TestTokenVerification -v`

Expected: PASS. Existing access-token tests still pass because those tokens have no `created_at`.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/services/implements/auth_remote.py tests/test_users_service.py
git commit -m "fix(auth): reject refresh JWTs presented as access tokens"
```

---

### Task 3: Exchange a refresh token

**Files:**
- Modify: `src/fivccliche/services/interfaces/auth.py`
- Modify: `src/fivccliche/services/implements/auth_remote.py`
- Modify: `src/fivccliche/modules/users/services.py`
- Test: `tests/test_users_service.py`

**Interfaces:**
- Consumes: `_create_access_token(user, issued_at)` and the `created_at` claim from Task 1.
- Produces: `IUserAuthenticator.refresh_credential_async(self, refresh_token: str, **kwargs) -> UserCredential | None`.

- [ ] **Step 1: Write the failing tests**

Add this class to `tests/test_users_service.py`:

```python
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
        assert int(user.signed_in_at.timestamp()) == jwt.decode(
            third.refresh_token,
            authenticator.token_secret_key,
            algorithms=[authenticator.token_algorithm],
        )["created_at"]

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
        credential = await authenticator.create_credential_async(
            "inactive-refresh", "password123"
        )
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
        credential = await authenticator.create_credential_async(
            "access-as-refresh", "password123"
        )
        assert credential is not None
        assert await authenticator.refresh_credential_async(credential.access_token) is None

    async def test_remote_refresh_is_not_implemented(self, mock_config):
        """Remote verifiers do not exchange refresh tokens."""
        with patch(
            "fivccliche.services.implements.auth_remote.query_component",
            return_value=mock_config,
        ):
            remote = RemoteUserAuthenticatorImpl(Mock())
        with pytest.raises(NotImplementedError):
            await remote.refresh_credential_async("not-a-token")
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_users_service.py::TestRefreshCredential -v`

Expected: FAIL with `AttributeError` because `refresh_credential_async` does not exist.

- [ ] **Step 3: Write the minimal implementation**

Add the abstract method to `IUserAuthenticator` after `create_sso_credential_async`:

```python
@abstractmethod
async def refresh_credential_async(
    self,
    refresh_token: str,
    **kwargs,  # ignore additional arguments
) -> UserCredential | None:
    """Exchange a refresh token for a new credential."""
```

Add this method to `RemoteUserAuthenticatorImpl` next to the other issuing methods:

```python
async def refresh_credential_async(
    self,
    refresh_token: str,
    **kwargs,
) -> UserCredential | None:
    """Exchange a refresh token for a new credential."""
    raise NotImplementedError
```

Add this method to `UserAuthenticatorImpl`:

```python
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
    is_superuser = payload.get("is_superuser")
    if "email" not in payload:
        return None
    email = payload.get("email")
    if isinstance(created_at, bool) or not isinstance(created_at, int):
        return None
    if not isinstance(user_uuid, str) or not isinstance(username, str):
        return None
    if not isinstance(is_superuser, bool):
        return None
    if email is not None and not isinstance(email, str):
        return None

    async with get_db_session_context_async() as db_session:
        user = await get_user_async(db_session, user_uuid=user_uuid)
        if user is None or not user.is_active:
            return None
        created = datetime.fromtimestamp(created_at, timezone.utc)
        if user.signed_in_at is not None and user.signed_in_at > created:
            return None
        issued_at = datetime.now(timezone.utc).replace(microsecond=0)
        user.signed_in_at = issued_at
        db_session.add(user)
        credential = self._create_access_token(user, issued_at)
        await db_session.commit()
        return credential
```

`isinstance(True, int)` is true in Python, so a boolean `created_at` is rejected before the `int` check.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_users_service.py::TestRefreshCredential tests/test_users_service.py::TestTokenVerification -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/services/interfaces/auth.py \
  src/fivccliche/services/implements/auth_remote.py \
  src/fivccliche/modules/users/services.py \
  tests/test_users_service.py
git commit -m "feat(auth): exchange a refresh token for a new credential"
```

---

### Task 4: Accept the refresh token on the login route

**Files:**
- Modify: `src/fivccliche/modules/users/schemas.py`
- Modify: `src/fivccliche/modules/users/routers.py`
- Test: `tests/test_users_api.py`

**Interfaces:**
- Consumes: `refresh_credential_async(refresh_token: str, **kwargs) -> UserCredential | None`.
- Produces: `POST /users/login/` refresh and 422 behavior. Impersonation response includes `refresh_token`.

- [ ] **Step 1: Write the failing tests**

Add this class to `tests/test_users_api.py`:

```python
class TestRefreshLogin:
    """Refresh tokens exchanged through POST /users/login/."""

    def _create_user(self, client: TestClient, username: str) -> None:
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        client.post(
            "/users/",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "password123",
            },
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )

    def test_login_refresh_rotates_and_password_login_invalidates(
        self, client: TestClient
    ):
        """Refresh rotates the token. A later password login kills the previous one."""
        self._create_user(client, "httprefresh")
        first = client.post(
            "/users/login",
            json={"username": "httprefresh", "password": "password123"},
        )
        assert first.status_code == 200
        second = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"]},
        )
        assert second.status_code == 200
        assert second.json()["refresh_token"] != first.json()["refresh_token"]
        stale = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"]},
        )
        assert stale.status_code == 401
        assert stale.json()["detail"] == "Invalid refresh token"
        third = client.post(
            "/users/login",
            json={"refresh_token": second.json()["refresh_token"]},
        )
        assert third.status_code == 200
        password_again = client.post(
            "/users/login",
            json={"username": "httprefresh", "password": "password123"},
        )
        assert password_again.status_code == 200
        killed = client.post(
            "/users/login",
            json={"refresh_token": third.json()["refresh_token"]},
        )
        assert killed.status_code == 401

    def test_refresh_token_cannot_be_bearer(self, client: TestClient):
        """The access token authorizes /users/self. The refresh token does not."""
        self._create_user(client, "bearerhttp")
        login = client.post(
            "/users/login",
            json={"username": "bearerhttp", "password": "password123"},
        )
        access = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        )
        refresh = client.get(
            "/users/self",
            headers={"Authorization": f"Bearer {login.json()['refresh_token']}"},
        )
        assert access.status_code == 200
        assert refresh.status_code == 401

    def test_login_body_must_be_exactly_one_credential(self, client: TestClient):
        """Empty, partial, and mixed login bodies are 422."""
        empty = client.post("/users/login", json={})
        username_only = client.post("/users/login", json={"username": "admin"})
        mixed = client.post(
            "/users/login",
            json={"refresh_token": "token", "password": "secret"},
        )
        assert empty.status_code == 422
        assert username_only.status_code == 422
        assert mixed.status_code == 422
        assert "Provide username and password, or a refresh token." in empty.text
        assert "Provide username and password, or a refresh token." in username_only.text
        assert (
            "Provide either username and password or a refresh token, not both." in mixed.text
        )

    def test_signed_in_at_after_created_at_rejects_refresh(self, client: TestClient):
        """A later signed_in_at kills the refresh token. An equal one does not."""
        import jwt
        from datetime import datetime, timedelta, timezone
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        self._create_user(client, "signcompare")
        login = client.post(
            "/users/login",
            json={"username": "signcompare", "password": "password123"},
        )
        refresh_token = login.json()["refresh_token"]
        created_at = jwt.decode(refresh_token, options={"verify_signature": False})["created_at"]

        async def set_signed_in_at(when: datetime) -> None:
            result = await client.async_session.execute(
                select(User).where(User.username == "signcompare")
            )
            user = result.scalar_one()
            user.signed_in_at = when
            client.async_session.add(user)
            await client.async_session.commit()

        client.loop.run_until_complete(
            set_signed_in_at(datetime.fromtimestamp(created_at, timezone.utc))
        )
        equal = client.post("/users/login", json={"refresh_token": refresh_token})
        assert equal.status_code == 200

        newer_token = equal.json()["refresh_token"]
        newer_created = jwt.decode(newer_token, options={"verify_signature": False})["created_at"]
        client.loop.run_until_complete(
            set_signed_in_at(
                datetime.fromtimestamp(newer_created, timezone.utc) + timedelta(seconds=1)
            )
        )
        rejected = client.post("/users/login", json={"refresh_token": newer_token})
        assert rejected.status_code == 401
        assert rejected.json()["detail"] == "Invalid refresh token"

    def test_inactive_user_refresh_keeps_signed_in_at(self, client: TestClient):
        """Deactivation blocks refresh and leaves signed_in_at unchanged."""
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        self._create_user(client, "httpoff")
        login = client.post(
            "/users/login",
            json={"username": "httpoff", "password": "password123"},
        )
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})

        async def read_signed_in_at():
            result = await client.async_session.execute(
                select(User).where(User.username == "httpoff")
            )
            user = result.scalar_one()
            await client.async_session.refresh(user)
            return user.uuid, user.signed_in_at

        user_uuid, before = client.loop.run_until_complete(read_signed_in_at())
        status = client.patch(
            f"/users/{user_uuid}/status/",
            json={"is_active": False},
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert status.status_code == 200
        refreshed = client.post(
            "/users/login",
            json={"refresh_token": login.json()["refresh_token"]},
        )
        assert refreshed.status_code == 401
        _, after = client.loop.run_until_complete(read_signed_in_at())
        assert after == before

    def test_impersonation_returns_refresh_and_kills_previous(self, client: TestClient):
        """Impersonation returns a refresh token and invalidates the user's previous one."""
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        admin_headers = {"Authorization": f"Bearer {admin.json()['access_token']}"}
        created = client.post(
            "/users/",
            json={
                "username": "imprefresh",
                "email": "imprefresh@example.com",
                "password": "password123",
            },
            headers=admin_headers,
        )
        login = client.post(
            "/users/login",
            json={"username": "imprefresh", "password": "password123"},
        )
        impersonated = client.get(
            f"/users/{created.json()['uuid']}/impersonate/",
            headers=admin_headers,
        )
        assert impersonated.status_code == 200
        assert len(impersonated.json()["refresh_token"]) > 0
        stale = client.post(
            "/users/login",
            json={"refresh_token": login.json()["refresh_token"]},
        )
        assert stale.status_code == 401
```

- [ ] **Step 2: Run the tests and verify they fail**

Run: `pytest tests/test_users_api.py::TestRefreshLogin -v`

Expected: FAIL. `POST /users/login/` with only `refresh_token` is 422 because `username` and `password` are still required. Mixed and empty bodies do not yet use the spec's detail strings.

- [ ] **Step 3: Write the minimal implementation**

Replace `UserLogin` with:

```python
class UserLogin(BaseModel):
    """Schema for password login or refresh."""

    username: str | None = Field(None, description="Username or email")
    password: str | None = Field(None, description="User password")
    refresh_token: str | None = Field(None, description="JWT refresh token")

    @model_validator(mode="after")
    def exactly_one_credential(self) -> "UserLogin":
        """Accept a password pair or a refresh token, and nothing else."""
        has_refresh = bool(self.refresh_token)
        has_username = bool(self.username)
        has_password = bool(self.password)
        if has_refresh and (has_username or has_password):
            raise ValueError(
                "Provide either username and password or a refresh token, not both."
            )
        if has_refresh or (has_username and has_password):
            return self
        raise ValueError("Provide username and password, or a refresh token.")
```

Import `model_validator` from `pydantic` in `schemas.py`.

Replace the body of `login_user_async` with:

```python
async def login_user_async(
    user_login: schemas.UserLogin,
) -> schemas.UserLoginResponse:
    """Authenticate with a password or exchange a refresh token."""
    if user_login.refresh_token:
        credential = await default_auth.refresh_credential_async(user_login.refresh_token)
        if not credential:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token",
            )
    else:
        username = user_login.username
        password = user_login.password
        if not username or not password:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide username and password, or a refresh token.",
            )
        credential = await default_auth.create_credential_async(username, password)
        if not credential:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
            )
    return schemas.UserLoginResponse(
        access_token=credential.access_token,
        expires_in=credential.expires_in,
        refresh_token=credential.refresh_token,
        refresh_expires_in=credential.refresh_expires_in,
    )
```

The `else` branch repeats the 422 check so mypy sees `username` and `password` as `str`. The model validator already rejects that body.

- [ ] **Step 4: Run the tests and verify they pass**

Run: `pytest tests/test_users_api.py::TestRefreshLogin tests/test_users_api.py::TestUsersAPI::test_login_success tests/test_users_api.py::TestUsersAPI::test_login_wrong_password tests/test_users_api.py::TestImpersonateUser -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/modules/users/schemas.py \
  src/fivccliche/modules/users/routers.py \
  tests/test_users_api.py
git commit -m "feat(auth): exchange refresh tokens on the login route"
```

---

### Task 5: Document the login contract

**Files:**
- Modify: `CLAUDE.md`
- Modify: `docs/getting-started.md`

**Interfaces:**
- Consumes: the route and claim behavior from Tasks 1–4.
- Produces: docs that name both lifetimes, `created_at`, `signed_in_at`, and `REFRESH_EXPIRATION_HOURS`.

- [ ] **Step 1: Update the docs**

Replace the Authentication Flow paragraph in `CLAUDE.md` with:

```markdown
JWT-based (HS256). Login, SSO, and impersonation read the user row and reject `is_active=False` before issuing an access token and a refresh token. Access-token claims are `sub`, `username`, `email`, `is_superuser`, `iat`, and `exp`. The refresh token adds `created_at`, the same second written to `user.signed_in_at`. A later login, SSO, impersonation, or successful refresh moves `signed_in_at` and invalidates refresh tokens whose `created_at` is earlier. `POST /api/users/login/` accepts either `username` plus `password`, or `refresh_token`. Bearer and WebSocket checks decode the access token via `get_authenticated_user_async` and reject a JWT that contains `created_at`. Ordinary users are not read from the user table again. When the claims say `is_superuser`, the local authenticator loads that row and accepts the token only if it is still an active superuser. SSO via CAS is in `modules/users/sso.py`. Configurable via env vars: `SECRET_KEY`, `ALGORITHM`, `EXPIRATION_HOURS` (default 24), `REFRESH_EXPIRATION_HOURS` (default 168).
```

Replace the Authenticate section in `docs/getting-started.md` with:

```markdown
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

The JSON response contains `access_token`, `expires_in`, `refresh_token`, and `refresh_expires_in`. Send `Authorization: Bearer <access_token>` on later requests. The refresh token is not a Bearer token.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md docs/getting-started.md
git commit -m "docs: describe refresh tokens on the login route"
```

---

## Self-review

Spec coverage:

- Credential fields and both JWTs: Task 1.
- Default 24h / 168h and configured `EXPIRATION_HOURS`: Task 1 tests (`86400`, `43200`, `604800`).
- `created_at` equals `signed_in_at`: Task 1 SSO test and Task 3 rotation test.
- Bearer rejection: Task 2 and Task 4 `test_refresh_token_cannot_be_bearer`.
- Used token dies, new token works, later password login kills the previous token: Task 3 and Task 4.
- Equal timestamp remains valid, later `signed_in_at` does not write: Task 3 and Task 4.
- Inactive user does not move `signed_in_at`: Task 3 and Task 4.
- Login body 422 rules and exact details: Task 4.
- Impersonation returns a refresh token and kills the previous one: Task 4.
- Remote `NotImplementedError`: Task 3.
- Docs: Task 5.
- No cache, no new route, no password-change revocation, no access-token revocation: constraints. No task adds those.

Placeholder scan: no TBD, TODO, or "similar to task N".

Type consistency: `refresh_credential_async(self, refresh_token: str, **kwargs) -> UserCredential | None` and `_create_access_token(self, user: User, issued_at: datetime | None = None)` are the same in every task.
