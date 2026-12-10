# Refresh Token Design

## Summary

Password login, SSO, and impersonation issue a JWT refresh token together
with the access token. The client exchanges that refresh token for a new
pair at the existing login route. A refresh token dies when the user's
`signed_in_at` moves later than the token's `created_at`, which happens on
every later login and every successful refresh.

## Goals

- Add `refresh_token` and `refresh_expires_in` to `UserCredential` and to
  the login JSON.
- Keep the access token as a JWT. Default lifetime is one day.
- Make the refresh token a JWT. Default lifetime is seven days.
- Reject a used refresh token, and reject every refresh token issued before
  the latest `signed_in_at`.
- Accept either a password login or a refresh token on
  `POST /api/users/login/`.
- Reject a refresh token presented as a Bearer access token.

## Non-Goals

- No `POST /api/users/refresh/` route.
- No cache entry for refresh tokens.
- No `device_id` and no per-client login routes.
- No revocation when the user changes their password. Password change does
  not write `signed_in_at`, so refresh tokens already issued stay valid
  until they expire or a later login or refresh moves `signed_in_at`.
- No revocation of access tokens. A refresh or a later login does not
  invalidate access tokens already issued. They last until their own `exp`.
- No change to how an ordinary user's access token is checked. Bearer auth
  still trusts the JWT and does not read the user table again. A superuser
  access token still must match an active superuser row.
- SSO still redirects and still does not put the credential in the HTTP
  response.

## Decisions

| Topic | Choice |
|-------|--------|
| Refresh token format | JWT, same `auth` secret and algorithm as the access token |
| Extra refresh claim | `created_at`, integer Unix seconds |
| Access token lifetime | `EXPIRATION_HOURS`, default **24** (was 12) |
| Refresh token lifetime | `REFRESH_EXPIRATION_HOURS`, default **168** |
| Storage | None. Validity is the signature, `exp`, and `signed_in_at` |
| Invalid when | Normalized `signed_in_at > created_at` |
| Clock unit | One second. Truncate to UTC; drop microseconds before compare or store |
| Login route | `POST /api/users/login/` for both password login and refresh |
| Body rule | Exactly one credential. Otherwise 422 |
| Refresh failure | 401, detail `Invalid refresh token` |
| Password failure | 401, detail `Invalid username or password` (unchanged) |
| Bearer of a refresh token | Rejected because the payload contains `created_at` |

## Tokens

Each sign-in takes `now` from `datetime.now(timezone.utc)` truncated to the
second (microseconds zeroed). `iat` and access/refresh `exp` use `now`.
`created_at` on the refresh JWT and `user.signed_in_at` share a
`created_mark` that starts as `now`. When the user already has
`signed_in_at`, normalize it to aware UTC with microseconds zeroed (naive
values get `timezone.utc`; aware values use `astimezone`). If `created_mark`
is not later than that normalized prior value, set
`created_mark = prior + 1 second`. Password login, SSO, impersonation, and
refresh all follow this rule via `_sign_in_marks`.

Access token claims stay `sub`, `username`, `email`, `is_superuser`, `iat`,
and `exp`. `exp` is `now` plus `EXPIRATION_HOURS`. `expires_in` is
`int(hours * 3600)`.

Refresh token claims are `sub`, `username`, `email`, `iat`, `exp`, and
`created_at` (`int(created_mark.timestamp())`). They do not include
`is_superuser`. `exp` is `now` plus `REFRESH_EXPIRATION_HOURS`, so an unused
refresh token expires. `jwt.decode` rejects that expiry before any user row
is loaded. `refresh_expires_in` is `int(hours * 3600)`.

`email` is JSON `null` when the user has no email, matching the access
token. Both tokens are signed with the authenticator's existing
`token_secret_key` and `token_algorithm`.

`verify_credential_async` decodes the Bearer token as it does today, then
returns `None` when the payload contains `created_at`. The check lives in
`RemoteUserAuthenticatorImpl`, so the local authenticator inherits it.

A configured `EXPIRATION_HOURS` or `REFRESH_EXPIRATION_HOURS` overrides the
default. Both are read from the `auth` config session with `to_float`.

## Interface

[`src/fivccliche/services/interfaces/auth.py`](../../../src/fivccliche/services/interfaces/auth.py)

`UserCredential` gains two required fields:

```python
refresh_token: str = Field(..., description="JWT refresh token")
refresh_expires_in: int = Field(..., description="Refresh token lifetime in seconds")
```

`IUserAuthenticator` gains:

```python
async def refresh_credential_async(
    self,
    refresh_token: str,
    **kwargs,
) -> UserCredential | None:
    """Exchange a refresh token for a new credential."""
```

`RemoteUserAuthenticatorImpl.refresh_credential_async` raises
`NotImplementedError`, same as its other credential-issuing methods. It has
no user table to read or update.

`UserAuthenticatorImpl.refresh_credential_async` performs the exchange
below. Password login and SSO call the same issuance helper so each
returned credential includes both tokens.

## When `signed_in_at` moves

These paths call `_sign_in_marks`, which writes `created_mark` to
`signed_in_at` and puts the same value on the new refresh token's
`created_at`:

- Password login (`create_credential_async`)
- SSO (`create_sso_credential_async`)
- Impersonation, because it calls `create_credential_async`
- A successful refresh

Any refresh token whose `created_at` is strictly earlier than normalized
stored `signed_in_at` is dead. A new sign-in never moves `signed_in_at`
backward; if the clock is still on or before the prior mark, `created_mark`
advances by one second so used refresh tokens stay dead.

SSO still returns only a redirect. The new refresh token is discarded with
the credential, and the `signed_in_at` write invalidates refresh tokens the
client already holds.

Impersonation returns the new access token and refresh token to the admin.
That write invalidates refresh tokens the impersonated user already holds.

A successful refresh also moves `signed_in_at`, so the presented refresh
token and every earlier one become invalid. The response carries the new
pair.

If two refreshes of a still-valid token run concurrently, the later
committed `signed_in_at` wins. The refresh token from the earlier commit
can already be invalid when the client receives it.

Deactivating a user or changing a password does not by itself move
`signed_in_at`.

## Refresh procedure

1. Decode the JWT with the auth secret and algorithm. A bad signature or an
   expired token produces no credential.
2. Require `created_at` to be an `int` and `sub` to be a string. Require
   `username` to be a string, the `email` key to be present, and `email` to
   be a string or JSON `null`. Reject a payload that contains
   `is_superuser`. Anything else produces no credential.
3. Load the user by `sub`. A missing user or `is_active is False` produces
   no credential and does not write `signed_in_at`.
4. When normalized `signed_in_at` is set and is later than `created_at`,
   produce no credential and do not write. A null `signed_in_at` does not
   fail this comparison.
5. Call `_sign_in_marks` with the token's `created_at` so `signed_in_at`
   advances and both JWTs are issued from the current user row (`username`,
   `email`, and `is_superuser` match the database at refresh time).
6. Commit, then return the credential. A failed commit does not return a
   credential.

The HTTP layer maps a `None` result to 401.

## HTTP

Route stays `POST /users/login/` on the users router (mounted at `/api`).

`UserLogin` makes `username`, `password`, and `refresh_token` optional,
defaulting to `None`. A model validator applies these rules. Only the empty
string counts as absent. A string of spaces counts as present.

| Body | Result |
|------|--------|
| Non-empty `refresh_token` and neither username nor password | Refresh |
| Non-empty `username` and non-empty `password`, no refresh token | Password login |
| Refresh token together with username or password | 422 |
| None of the three, or only one of username and password | 422 |

422 detail:

- Both kinds of credential: `Provide either username and password or a refresh token, not both.`
- Incomplete body: `Provide username and password, or a refresh token.`

The handler calls `refresh_credential_async` or `create_credential_async`.
`None` from refresh is 401 `Invalid refresh token`. `None` from password
login stays 401 `Invalid username or password`.

`UserLoginResponse` requires `refresh_token` and `refresh_expires_in` in
addition to `access_token` and `expires_in`. Password login, refresh, and
impersonation all return those four fields. The impersonation route keeps
its path and its admin dependency.

## Documentation

Update the authentication paragraph in
[`CLAUDE.md`](../../../CLAUDE.md) so it records both lifetimes, the
`created_at` claim, the `signed_in_at` check, and
`REFRESH_EXPIRATION_HOURS`.

Update the login example in
[`docs/getting-started.md`](../../getting-started.md) with the two request
bodies and the four response fields.

## Tests

API tests in `tests/test_users_api.py`:

- Password login returns `refresh_token` and `refresh_expires_in`. With the
  default config, `expires_in` is 86400 and `refresh_expires_in` is 604800.
- `POST /users/login/` with that refresh token returns a new pair. The old
  refresh token then returns 401. The new one can be exchanged again.
- A second password login makes the previous refresh token return 401.
- Setting normalized `signed_in_at` to a time after `created_at` makes that
  refresh token return 401.
- An inactive user's refresh token returns 401 and leaves `signed_in_at`
  unchanged.
- The access token authorizes a Bearer request. The refresh token does not.
- These bodies return 422: empty object, username only, and refresh token
  plus password.
- Impersonation returns a refresh token and makes the user's previous
  refresh token return 401.
- A configured `EXPIRATION_HOURS` still controls `expires_in`.

Service tests in `tests/test_users_service.py`:

- SSO credential creation returns a refresh token and sets `signed_in_at`
  to that token's `created_at`.
- `verify_credential_async` returns `None` for a refresh token.
- `RemoteUserAuthenticatorImpl.refresh_credential_async` raises
  `NotImplementedError`.
