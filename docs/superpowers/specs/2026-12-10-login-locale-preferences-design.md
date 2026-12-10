# Login Locale Preferences

## Summary

A successful password login, refresh, or SSO sign-in fills missing
`language` and `timezone` keys on `user.preferences`. The values come from
that HTTP request. Missing values use `zh-CN` and `Asia/Shanghai`. Keys
that are already present stay as they are. Later changes go through
`PATCH /api/users/self/`.

## Goals

- Record `preferences.language` and `preferences.timezone` on successful
  password login, refresh-token exchange, and SSO.
- Read those values from the login JSON body, or from the SSO query string.
- Use `zh-CN` and `Asia/Shanghai` when the request does not provide a value.
- Leave an existing `language` or `timezone` key unchanged.
- Reject a provided value that is not a language tag or an IANA timezone
  with HTTP 422, and do not issue a credential.

## Non-Goals

- No `Accept-Language` header and no `X-Timezone` header.
- No new database columns. Both values live in the existing `preferences`
  JSON object.
- Impersonation does not write these keys.
- `PATCH /api/users/self/` stays a full replacement of `preferences`. This
  work does not add locale validation to that route.
- A failed login does not write preferences.
- The already-authenticated SSO redirect does not write preferences.

## Request values

`POST /api/users/login/` accepts optional JSON fields `language` and
`timezone` on both the password body and the refresh-token body. These
fields do not change the rule that the body is either username plus
password, or a refresh token.

`GET /api/users/sso/login` accepts the same names as query parameters.

A value is absent when the field is missing, JSON `null`, or exactly `""`.
An absent value does not mean the key is invalid. A string of spaces is
present.

A present `language` must match `^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$`.
Examples that pass: `zh`, `zh-CN`, `zh-Hans`, `en-US`. Examples that fail:
`zh_CN`, ` zh-CN`, `zh-CN `, `123`.

A present `timezone` must be accepted by `zoneinfo.ZoneInfo`.
`Asia/Shanghai` and `UTC` pass. `Asia/Shangha` fails.

The 422 body contains `language must be a tag such as zh-CN.` for a bad
language, and `timezone must be an IANA name such as Asia/Shanghai.` for a
bad timezone. When both are bad, both sentences are present and the
language sentence comes first. Login reports them as two request-validation
errors. SSO reports them as the HTTPException `detail`: one sentence when
one field is bad, and a list of the two sentences when both are bad.

SSO validates the query before the already-authenticated redirect and
before any CAS configuration lookup. An invalid query returns 422 and does
not redirect.

## Write rules

The local authenticator writes the keys in the same transaction as
`signed_in_at`. The HTTP handlers pass `locale=(language, timezone)` only
after validation. Each element is `str | None`. `None` means that field was
absent.

`create_credential_async`, `refresh_credential_async`, and
`create_sso_credential_async` accept that pair through the existing
`locale` keyword. Omitting `locale`, or passing `locale=None`, does not
read or write `preferences`. Impersonation keeps its current call and does
not pass `locale`. The remote authenticator ignores unknown keywords and
still does not issue credentials.

On the success path, after the user row is loaded and before commit:

- `preferences is None` is treated as `{}`.
- A missing `language` key is set to the request value, or to `zh-CN` when
  that element is `None`.
- A missing `timezone` key is set to the request value, or to
  `Asia/Shanghai` when that element is `None`.
- A key that is already present is left unchanged, including when its
  stored value is `null` or `""`.
- Every other preferences key is left unchanged.
- An inactive user, a bad password, a bad refresh token, and a failed SSO
  credential return no credential and do not write preferences.

Password login passes `locale` into `create_credential_async`. Refresh
passes it into `refresh_credential_async`. SSO passes it into
`create_sso_credential_async` only after the ticket succeeds.

## Tests

- Password login with neither field stores `zh-CN` and `Asia/Shanghai`
  when `preferences` was `null`.
- Password login with `en-US` and `America/New_York` stores those values
  when both keys are missing, and keeps any other preferences key.
- Password login with only `language` already stored fills `timezone` and
  leaves `language` unchanged. A stored `language` of JSON `null` counts as
  present and is not replaced.
- Password login with both keys already stored leaves both unchanged when
  the body sends different valid values.
- `""` is absent and uses the default for a missing key.
- A whitespace language, `zh_CN`, and an unknown timezone return 422, no
  credential, and no preferences write. A wrong password is not required
  for this assertion.
- Refresh with absent fields fills missing keys. Refresh with both keys
  already stored leaves them unchanged.
- A failed password login leaves `preferences` unchanged.
- Impersonation leaves `preferences` unchanged.
- `GET /api/users/sso/login?language=zh_CN` returns 422 and does not
  redirect.
- `create_sso_credential_async(..., locale=(None, None))` fills both
  defaults. `locale=("en-US", "UTC")` stores those values when the keys
  are missing. A call without `locale` leaves `preferences` unchanged.
- After `PATCH /api/users/self/` replaces `preferences`, a later login
  does not overwrite the `language` and `timezone` keys that patch wrote.

## Docs

Update the authentication paragraph in `CLAUDE.md` and the login section
in `docs/getting-started.md` with the two fields, the defaults, the
422 rule, and the statement that an existing key is not overwritten.
