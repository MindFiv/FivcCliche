# Login Locale Preferences Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fill missing `preferences.language` and `preferences.timezone` on successful password login, refresh, and SSO, without overwriting keys that already exist.

**Architecture:** HTTP validates the optional values and passes `locale=(language, timezone)` into the local authenticator. The authenticator assigns the missing keys on the user row and commits them with `signed_in_at`. Omitting `locale` leaves preferences untouched, which is how impersonation stays unchanged.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, SQLModel, `zoneinfo`, pytest.

## Global Constraints

- Python `>=3.11`. Black line length 100. Do not bump `src/fivccliche/__init__.py`.
- Absent means the field is missing, JSON `null`, or exactly `""`. A string of spaces is present.
- A present language must match `^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$`. The 422 text is `language must be a tag such as zh-CN.`
- A present timezone must be accepted by `zoneinfo.ZoneInfo`. The 422 text is `timezone must be an IANA name such as Asia/Shanghai.`
- When both are bad, both sentences are present and the language sentence comes first.
- Defaults for a missing preference key are `zh-CN` and `Asia/Shanghai`.
- A preferences key that is already present is not overwritten, including when its stored value is JSON `null` or `""`. Other keys stay.
- `locale is None` or an omitted `locale` does not read or write preferences. `locale=(None, None)` fills both defaults.
- Impersonation does not pass `locale`.
- SSO validates the query before the already-authenticated redirect and before CAS configuration lookup.
- `PATCH /api/users/self/` still replaces the whole `preferences` object. Do not add locale validation there.
- Do not extract a helper whose only job is to forward a few lines. `checked_locale_field` and `fill_missing_locale` are the real rules and are the allowed helpers.
- Module `utils.py` does not commit. Callers commit.
- Tests run with `export PATH="$HOME/.local/bin:$PATH"` and `uv run pytest`. Pre-existing `PytestDeprecationWarning` and `InsecureKeyLengthWarning` are already in this suite. Do not change pytest config or the test secret to silence them.

---

### Task 1: Validate login locale fields

**Files:**
- Modify: `src/fivccliche/modules/users/schemas.py`
- Test: `tests/test_users_api.py`

**Interfaces:**
- Consumes: existing `UserLogin.exactly_one_credential`.
- Produces: `UserLogin.language: str | None`, `UserLogin.timezone: str | None`, and `checked_locale_field(field: str, value: str | None) -> str | None`. `""` and `None` return `None`. Invalid values raise `ValueError` with the sentences in Global Constraints.

- [ ] **Step 1: Write the failing test**

Add this class at the end of `tests/test_users_api.py`:

```python
class TestLoginLocaleValidation:
    """Login rejects a bad language or timezone before authentication."""

    def test_invalid_locale_is_422(self, client: TestClient):
        language = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "language": "zh_CN"},
        )
        timezone = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "timezone": "Asia/Shangha"},
        )
        spaces = client.post(
            "/users/login",
            json={"username": "admin", "password": "admin123", "language": " zh-CN"},
        )
        both = client.post(
            "/users/login",
            json={
                "username": "admin",
                "password": "admin123",
                "language": "zh_CN",
                "timezone": "Not/AZone",
            },
        )
        assert language.status_code == 422
        assert timezone.status_code == 422
        assert spaces.status_code == 422
        assert both.status_code == 422
        assert "language must be a tag such as zh-CN." in language.text
        assert "timezone must be an IANA name such as Asia/Shanghai." in timezone.text
        assert "language must be a tag such as zh-CN." in spaces.text
        assert both.text.index("language must be a tag such as zh-CN.") < both.text.index(
            "timezone must be an IANA name such as Asia/Shanghai."
        )

    def test_empty_locale_fields_are_absent(self):
        from fivccliche.modules.users.schemas import UserLogin

        body = UserLogin(username="admin", password="admin123", language="", timezone="")
        assert body.language is None
        assert body.timezone is None
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocaleValidation -q --tb=short`

Expected: FAIL because `UserLogin` has no `language` field, or the HTTP response is 200.

- [ ] **Step 3: Implement validation**

In `src/fivccliche/modules/users/schemas.py`, add imports `import re` and `from zoneinfo import ZoneInfo, ZoneInfoNotFoundError`. Add `field_validator` to the existing pydantic import.

```python
_LANGUAGE_TAG = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


def checked_locale_field(field: str, value: str | None) -> str | None:
    """Return None for an absent locale value, or the value when it is valid."""
    if value is None or value == "":
        return None
    if field == "language":
        if _LANGUAGE_TAG.fullmatch(value) is None:
            raise ValueError("language must be a tag such as zh-CN.")
        return value
    try:
        ZoneInfo(value)
    except ZoneInfoNotFoundError:
        raise ValueError("timezone must be an IANA name such as Asia/Shanghai.") from None
    return value
```

Add the fields and validator to `UserLogin` before `exactly_one_credential`:

```python
    language: str | None = Field(None, description="BCP 47 language tag such as zh-CN")
    timezone: str | None = Field(None, description="IANA timezone such as Asia/Shanghai")

    @field_validator("language", "timezone")
    @classmethod
    def locale_fields(cls, value: str | None, info) -> str | None:
        """Reject a present locale value that is not a tag or an IANA name."""
        return checked_locale_field(info.field_name, value)
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocaleValidation tests/test_users_api.py::TestRefreshLogin::test_login_body_must_be_exactly_one_credential -q --tb=short`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/modules/users/schemas.py tests/test_users_api.py
git commit -m "feat(auth): validate language and timezone on login"
```

---

### Task 2: Fill missing locale on password login

**Files:**
- Modify: `src/fivccliche/modules/users/utils.py`
- Modify: `src/fivccliche/modules/users/services.py` (`create_credential_async` only)
- Modify: `src/fivccliche/modules/users/routers.py` (`login_user_async` password branch only)
- Test: `tests/test_users_api.py`

**Interfaces:**
- Consumes: `UserLogin.language` and `UserLogin.timezone` from Task 1. `checked_locale_field` is not called again here.
- Produces: `fill_missing_locale(preferences: dict | None, language: str | None, timezone_name: str | None) -> dict`. `create_credential_async(..., locale: tuple[str | None, str | None] | None = None)` writes only when `locale` is a tuple. The password branch passes `locale=(user_login.language, user_login.timezone)`.

- [ ] **Step 1: Write the failing test**

Add `TestLoginLocale` to `tests/test_users_api.py`. Use the same admin-create pattern as `TestRefreshLogin._create_user`. Read preferences with `client.async_session.expire_all()` before the select, because `expire_on_commit` is false.

```python
class TestLoginLocale:
    """Password login fills missing preference locale keys."""

    def _create_user(self, client: TestClient, username: str, preferences: dict | None = None) -> str:
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        created = client.post(
            "/users/",
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": "password123",
                "preferences": preferences,
            },
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert created.status_code == 201
        return created.json()["uuid"]

    def _preferences(self, client: TestClient, username: str) -> dict | None:
        from sqlmodel import select

        from fivccliche.modules.users.models import User

        async def load() -> dict | None:
            client.async_session.expire_all()
            result = await client.async_session.execute(select(User).where(User.username == username))
            return result.scalar_one().preferences

        return client.loop.run_until_complete(load())

    def test_password_login_stores_defaults(self, client: TestClient):
        self._create_user(client, "locale-default")
        response = client.post(
            "/users/login",
            json={"username": "locale-default", "password": "password123"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-default") == {
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_password_login_stores_request_values_and_keeps_other_keys(self, client: TestClient):
        self._create_user(client, "locale-given", {"theme": "dark"})
        response = client.post(
            "/users/login",
            json={
                "username": "locale-given",
                "password": "password123",
                "language": "en-US",
                "timezone": "America/New_York",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-given") == {
            "theme": "dark",
            "language": "en-US",
            "timezone": "America/New_York",
        }

    def test_empty_strings_use_defaults(self, client: TestClient):
        self._create_user(client, "locale-empty")
        response = client.post(
            "/users/login",
            json={
                "username": "locale-empty",
                "password": "password123",
                "language": "",
                "timezone": "",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-empty") == {
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_existing_keys_are_not_overwritten(self, client: TestClient):
        self._create_user(
            client,
            "locale-keep",
            {"language": None, "timezone": "UTC", "theme": "dark"},
        )
        response = client.post(
            "/users/login",
            json={
                "username": "locale-keep",
                "password": "password123",
                "language": "en-US",
                "timezone": "Asia/Shanghai",
            },
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-keep") == {
            "language": None,
            "timezone": "UTC",
            "theme": "dark",
        }

    def test_only_missing_key_is_filled(self, client: TestClient):
        self._create_user(client, "locale-partial", {"language": "en-US"})
        response = client.post(
            "/users/login",
            json={"username": "locale-partial", "password": "password123", "language": "zh-CN"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-partial") == {
            "language": "en-US",
            "timezone": "Asia/Shanghai",
        }

    def test_failed_login_does_not_write_preferences(self, client: TestClient):
        self._create_user(client, "locale-fail")
        response = client.post(
            "/users/login",
            json={"username": "locale-fail", "password": "wrongpassword"},
        )
        assert response.status_code == 401
        assert self._preferences(client, "locale-fail") is None

    def test_impersonation_does_not_write_preferences(self, client: TestClient):
        user_uuid = self._create_user(client, "locale-impersonate")
        admin = client.post("/users/login", json={"username": "admin", "password": "admin123"})
        response = client.get(
            f"/users/{user_uuid}/impersonate/",
            headers={"Authorization": f"Bearer {admin.json()['access_token']}"},
        )
        assert response.status_code == 200
        assert self._preferences(client, "locale-impersonate") is None

    def test_self_patch_wins_over_later_login(self, client: TestClient):
        self._create_user(client, "locale-patch")
        login = client.post(
            "/users/login",
            json={"username": "locale-patch", "password": "password123"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        patched = client.patch(
            "/users/self/",
            json={"preferences": {"language": "en-US", "timezone": "UTC", "theme": "dark"}},
            headers=headers,
        )
        assert patched.status_code == 200
        again = client.post(
            "/users/login",
            json={
                "username": "locale-patch",
                "password": "password123",
                "language": "zh-CN",
                "timezone": "Asia/Shanghai",
            },
        )
        assert again.status_code == 200
        assert self._preferences(client, "locale-patch") == {
            "language": "en-US",
            "timezone": "UTC",
            "theme": "dark",
        }
```

Confirm the create-user route returns 201. If the existing create route returns 200, assert that status instead. Do not change the create route.

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocale -q --tb=line`

Expected: FAIL. Defaults are not stored, so the preferences assertion fails.

- [ ] **Step 3: Implement the fill**

Add to `src/fivccliche/modules/users/utils.py`:

```python
def fill_missing_locale(
    preferences: dict | None,
    language: str | None,
    timezone_name: str | None,
) -> dict:
    """Copy preferences and set language or timezone only when that key is absent."""
    stored = {} if preferences is None else dict(preferences)
    if "language" not in stored:
        stored["language"] = "zh-CN" if language is None else language
    if "timezone" not in stored:
        stored["timezone"] = "Asia/Shanghai" if timezone_name is None else timezone_name
    return stored
```

In `create_credential_async`, after `if not user: return None` and before `_sign_in_marks`:

```python
            locale = kwargs.get("locale")
            if locale is not None:
                language, timezone_name = locale
                user.preferences = fill_missing_locale(user.preferences, language, timezone_name)
```

Import `fill_missing_locale` from `.utils`. In the password branch of `login_user_async`, pass the pair:

```python
        credential = await default_auth.create_credential_async(
            username,
            password,
            locale=(user_login.language, user_login.timezone),
        )
```

Do not pass `locale` from `impersonate_user_async`. Do not change `refresh_credential_async` in this task.

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocale tests/test_users_api.py::TestImpersonateUser -q --tb=short`

Expected: PASS. The impersonation class is `TestImpersonateUser`. Create-user returns 201.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/modules/users/utils.py src/fivccliche/modules/users/services.py src/fivccliche/modules/users/routers.py tests/test_users_api.py
git commit -m "feat(auth): store missing locale on password login"
```

---

### Task 3: Fill missing locale on refresh

**Files:**
- Modify: `src/fivccliche/modules/users/services.py` (`refresh_credential_async`)
- Modify: `src/fivccliche/modules/users/routers.py` (refresh branch of `login_user_async`)
- Test: `tests/test_users_api.py`

**Interfaces:**
- Consumes: `fill_missing_locale` from Task 2. `UserLogin.language` and `UserLogin.timezone`.
- Produces: `refresh_credential_async` writes preferences only when `locale` is a tuple, using the same assignment as `create_credential_async`. The refresh branch passes `locale=(user_login.language, user_login.timezone)`.

- [ ] **Step 1: Write the failing test**

Add these methods to `TestLoginLocale`:

```python
    def test_refresh_stores_defaults_when_missing(self, client: TestClient):
        self._create_user(client, "locale-refresh")
        first = client.post(
            "/users/login",
            json={"username": "locale-refresh", "password": "password123"},
        )
        assert first.status_code == 200
        user = self._preferences(client, "locale-refresh")
        assert user == {"language": "zh-CN", "timezone": "Asia/Shanghai"}
        cleared = client.patch(
            "/users/self/",
            json={"preferences": {"theme": "dark"}},
            headers={"Authorization": f"Bearer {first.json()['access_token']}"},
        )
        assert cleared.status_code == 200
        refreshed = client.post(
            "/users/login",
            json={"refresh_token": first.json()["refresh_token"], "language": "", "timezone": ""},
        )
        assert refreshed.status_code == 200
        assert self._preferences(client, "locale-refresh") == {
            "theme": "dark",
            "language": "zh-CN",
            "timezone": "Asia/Shanghai",
        }

    def test_refresh_does_not_overwrite_existing_keys(self, client: TestClient):
        self._create_user(client, "locale-refresh-keep", {"language": "en-US", "timezone": "UTC"})
        first = client.post(
            "/users/login",
            json={"username": "locale-refresh-keep", "password": "password123"},
        )
        refreshed = client.post(
            "/users/login",
            json={
                "refresh_token": first.json()["refresh_token"],
                "language": "zh-CN",
                "timezone": "Asia/Shanghai",
            },
        )
        assert refreshed.status_code == 200
        assert self._preferences(client, "locale-refresh-keep") == {
            "language": "en-US",
            "timezone": "UTC",
        }
```

The first test clears locale with self patch because Task 2 already filled the defaults on password login. The refresh token from that login is still the one being exchanged. Do not log in with a password between the patch and the refresh. A password login would move `signed_in_at` and kill the refresh token.

- [ ] **Step 2: Run the test to verify it fails**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocale::test_refresh_stores_defaults_when_missing tests/test_users_api.py::TestLoginLocale::test_refresh_does_not_overwrite_existing_keys -q --tb=short`

Expected: FAIL because refresh leaves `theme` without `language`.

- [ ] **Step 3: Implement the refresh fill**

In `refresh_credential_async`, after the inactive-user return and before `_sign_in_marks`:

```python
            locale = kwargs.get("locale")
            if locale is not None:
                language, timezone_name = locale
                user.preferences = fill_missing_locale(user.preferences, language, timezone_name)
```

In the refresh branch of `login_user_async`:

```python
        credential = await default_auth.refresh_credential_async(
            user_login.refresh_token,
            locale=(user_login.language, user_login.timezone),
        )
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `uv run pytest tests/test_users_api.py::TestLoginLocale tests/test_users_api.py::TestRefreshLogin -q --tb=short`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/modules/users/services.py src/fivccliche/modules/users/routers.py tests/test_users_api.py
git commit -m "feat(auth): store missing locale on refresh"
```

---

### Task 4: Validate and store locale on SSO

**Files:**
- Modify: `src/fivccliche/modules/users/sso.py`
- Modify: `src/fivccliche/modules/users/services.py` (`mount` and `create_sso_credential_async`)
- Test: `tests/test_users_api.py`
- Test: `tests/test_users_service.py`

**Interfaces:**
- Consumes: `checked_locale_field(field, value)` from Task 1. `fill_missing_locale` from Task 2.
- Produces: `GET /users/sso/login` on the test client, which is `/api/users/sso/login` in production. Query names are `language` and `timezone`. One bad field returns 422 with `detail` equal to that sentence. Both bad fields return 422 with `detail` equal to the two-sentence list, language first. `create_sso_credential_async(..., locale=...)` uses the same write rule as password login. The SSO route passes `locale` only after a ticket produces a credential.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_users_api.py`:

```python
class TestSsoLocale:
    """SSO query validation happens before CAS and before a redirect."""

    def test_invalid_language_is_422_without_redirect(self, client: TestClient):
        response = client.get("/users/sso/login", params={"language": "zh_CN"}, follow_redirects=False)
        assert response.status_code == 422
        assert response.json()["detail"] == "language must be a tag such as zh-CN."
        assert "location" not in {key.lower() for key in response.headers}

    def test_both_invalid_locale_values_list_language_first(self, client: TestClient):
        response = client.get(
            "/users/sso/login",
            params={"language": "zh_CN", "timezone": "Not/AZone"},
            follow_redirects=False,
        )
        assert response.status_code == 422
        assert response.json()["detail"] == [
            "language must be a tag such as zh-CN.",
            "timezone must be an IANA name such as Asia/Shanghai.",
        ]
```

Add to `TestSSOAuthentication` in `tests/test_users_service.py`:

```python
    async def test_sso_locale_fills_only_missing_keys(self, authenticator, session: AsyncSession):
        """SSO locale fills absent keys and leaves a call without locale unchanged."""
        from fivccliche.modules.users import utils as methods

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
```

`methods` is already imported at the top of `tests/test_users_service.py`. Do not import it again inside the test.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_users_api.py::TestSsoLocale tests/test_users_service.py::TestSSOAuthentication::test_sso_locale_fills_only_missing_keys -q --tb=short`

Expected: FAIL. The HTTP route is 404 because the SSO router is not mounted. The service test fails because preferences stay `None`.

- [ ] **Step 3: Implement SSO validation, mounting, and the fill**

Change the SSO router prefix to `/users/sso`. Add query parameters `language: str | None = None` and `timezone: str | None = None` to `login`. At the top of the function, before the already-authenticated redirect:

```python
    from fivccliche.modules.users.schemas import checked_locale_field

    errors: list[str] = []
    clean_language: str | None = None
    clean_timezone: str | None = None
    for field, value in (("language", language), ("timezone", timezone)):
        try:
            checked = checked_locale_field(field, value)
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if field == "language":
                clean_language = checked
            else:
                clean_timezone = checked
    if len(errors) == 1:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors[0])
    if errors:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=errors)
```

Put the import at module top, not inside the function. After a successful ticket, pass the cleaned pair:

```python
    credential = await auth.create_sso_credential_async(
        username=username,
        attributes=attributes or {},
        locale=(clean_language, clean_timezone),
    )
```

In `ModuleImpl.mount`, include the SSO router next to the users router:

```python
        from .sso import router as sso_router

        app.include_router(router, **kwargs)
        app.include_router(sso_router, **kwargs)
```

Keep the import at module top if that matches the file. Do not include the SSO router twice.

In `create_sso_credential_async`, after the inactive-user return and before `_sign_in_marks`, copy the same `locale` block used by `create_credential_async`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_users_api.py::TestSsoLocale tests/test_users_service.py::TestSSOAuthentication -q --tb=short`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/fivccliche/modules/users/sso.py src/fivccliche/modules/users/services.py tests/test_users_api.py tests/test_users_service.py
git commit -m "feat(auth): store missing locale on SSO login"
```

---

### Task 5: Document the login locale contract

**Files:**
- Modify: `CLAUDE.md`
- Modify: `docs/getting-started.md`

**Interfaces:**
- Consumes: the behavior from Tasks 1-4.
- Produces: the authentication paragraph and the getting-started login section describe the fields, the defaults, the 422 sentences, and that an existing key is not overwritten.

- [ ] **Step 1: Update the docs**

In `CLAUDE.md`, append this sentence to the Authentication Flow paragraph:

```markdown
`POST /api/users/login/` accepts optional `language` and `timezone`. `GET /api/users/sso/login` accepts the same names as query parameters. A missing value, JSON `null`, or `""` uses `zh-CN` and `Asia/Shanghai` for a preferences key that is absent. A present language must match `^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$` and a present timezone must be an IANA name, or the response is 422 with `language must be a tag such as zh-CN.` or `timezone must be an IANA name such as Asia/Shanghai.` An existing `language` or `timezone` key is not overwritten. Impersonation does not write them. Later changes go through `PATCH /api/users/self/`.
```

In `docs/getting-started.md`, after the refresh paragraph, add:

```markdown
Optional `language` and `timezone` on that login body, or on `GET /api/users/sso/login`, are stored in `preferences` when those keys are absent. The defaults are `zh-CN` and `Asia/Shanghai`. An invalid value returns 422. Change either key later with `PATCH /api/users/self/`.
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md docs/getting-started.md
git commit -m "docs: describe login language and timezone"
```

---

## Self-review notes

- Spec coverage: validation, defaults, partial keys, null stored language, failed login, impersonation, self patch, refresh, SSO 422, SSO fill, and docs each have a task.
- `""` is absent in Task 1 and stored as defaults in Task 2.
- Refresh tests patch preferences back to a dict without locale keys so the refresh path is what fills them.
- SSO HTTP success is not required. CAS is not configured in tests. The service test covers the write.
