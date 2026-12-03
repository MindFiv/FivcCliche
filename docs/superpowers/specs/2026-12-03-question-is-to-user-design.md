# Question Direction (`is_to_user`) Design

## Summary

`user_question` stores a reusable question config. Add a non-null boolean
`is_to_user` so each row records whether `question` is asked to the user.

- `false` (default): the user asks the agent. `question` is the user's
  question. `answer`, when set, is the agent's reply.
- `true`: the agent asks the user. `question` is the agent's question.
  `answer`, when set, is the user's reply.

Create may omit the field. Omitted creates and existing rows are `false`.
List accepts `?is_to_user=true` or `?is_to_user=false`.

## Goals

- Persist who the question is addressed to on `user_question`.
- Return the flag from create, get, list, and update.
- Let create omit it and store `false`.
- Let PATCH set it to `true` or `false`.
- Let list filter by it, including together with `is_active` and `is_global`.
- Keep existing rows as user-asks-agent when the column is added.

## Non-Goals

- No playground repository and no agent runtime that reads the flag.
- No change to chat messages or to any table other than `user_question`.
- No change to the `(id, user_uuid)` unique index. Direction is a property of
  one row. The same `id` cannot exist twice in one scope for the two
  directions.
- No automatic `ALTER TABLE` inside `fivccliche migrate`. Migrate still only
  creates missing tables.
- No rename of the `question` or `answer` columns.

## Decisions

| Topic | Choice |
|-------|--------|
| Column | `is_to_user BOOLEAN NOT NULL DEFAULT FALSE` |
| `true` | The question is asked to the user (agent → user) |
| `false` | The question is asked to the agent (user → agent) |
| Create omit | Store `false` |
| Existing rows | `false` via the column default |
| PATCH omit | Leave the stored value |
| PATCH `null` | 422. `create_partial_model` keeps the field as `bool`, same as `is_active` |
| List omit | Return both directions |
| List value | Equality filter, AND-ed with the other question filters |

## Data Model

Add the field on `UserQuestion` in
[`src/fivccliche/modules/agent_configs/models.py`](../../../src/fivccliche/modules/agent_configs/models.py),
immediately after `is_active`:

```python
is_to_user: bool = Field(
    default=False,
    description="Whether the question is asked to the user.",
)
```

`to_schema()` copies `is_to_user`.

Field descriptions on the model and on `UserQuestionSchema` stop saying that
both texts belong to the user:

- `question`: "Question text."
- `answer`: "Reply from the other party."

`answer` stays optional. A row may store only the question.

## HTTP

Routes stay on `/configs/questions/`. Ownership is unchanged: a superuser
create sets `user_uuid` to null; everyone else sets their own uuid. Update and
delete still use editable ownership and return 404 when the row is missing.

### Schema

[`UserQuestionSchema`](../../../src/fivccliche/modules/agent_configs/schemas.py)
gains:

```python
is_to_user: bool = Field(
    default=False,
    description=(
        "Whether the question is asked to the user. "
        "False means the user asks the agent."
    ),
)
```

The create body is this schema. The update body stays
`create_partial_model(UserQuestionSchema)`. A non-boolean value returns 422.

### Create

`POST /configs/questions/` assigns `is_to_user=config_create.is_to_user`.
Pydantic fills `false` when the client omits the key. The 201 body includes
the stored boolean.

### Update

`PATCH /configs/questions/{config_uuid}/` follows `is_active`:

```python
if "is_to_user" in fields_set and config_update.is_to_user is not None:
    config.is_to_user = config_update.is_to_user
```

`true` and `false` both write. An omitted key leaves the stored value. JSON
`null` does not reach this assignment: `create_partial_model` keeps
`is_to_user` as `bool`, so a null body fails validation with 422, the same as
`is_active`. The `is not None` guard stays so the handler matches that field.

### Read

Get and list items include `is_to_user` through `to_schema()`.

### List filter

`GET /configs/questions/` adds `is_to_user: bool | None = Query(None)` and
passes it to `QuestionFilterSet.parse`. The filter set gains:

```python
FilterSimpleField("is_to_user", models.UserQuestion.is_to_user, operator.eq)
```

Omitted means no predicate. `true` and `false` each match that stored value.
The predicate AND-s with readable ownership, `is_active`, and `is_global`.

## Existing Databases

`python -m fivccliche.cli migrate` does not add columns to a table that
already exists. Document this next to the other manual column notes in
[`README.md`](../../../README.md):

```sql
ALTER TABLE user_question ADD COLUMN is_to_user BOOLEAN NOT NULL DEFAULT FALSE;
```

A database created after the model change gets the column from table creation.
No separate backfill is required. The default marks every existing row as
user-asks-agent.

Also update the `/configs/questions/` bullet in the README so it lists
`is_to_user` and the list filter. In
[`docs/architecture.md`](../../architecture.md), state that question list
accepts `is_active` and `is_to_user`.

## Tests

API tests in [`tests/test_configs_api.py`](../../../tests/test_configs_api.py):

- Create without `is_to_user` returns `false`.
- Create with `true` returns `true`.
- PATCH to `true`, then to `false`, persists each value.
- PATCH that omits `is_to_user` leaves the stored value.
- List `?is_to_user=true` returns only rows stored as `true`.
- List `?is_to_user=false` returns only rows stored as `false`.
- List without the parameter returns both.
- The response field set includes `is_to_user`, and the value is a boolean.

Service tests in [`tests/test_configs_service.py`](../../../tests/test_configs_service.py):

- `UserQuestion` defaults `is_to_user` to `false`.
- `to_schema()` copies `is_to_user`.
- `_create_question_async` writes `config_create.is_to_user`.
- `_update_question_async` applies `is_to_user` with the same `fields_set`
  and `is not None` rule as the PATCH handler.

## Error Handling

- A missing or unknown question id remains 404.
- A duplicate `(id, user_uuid)` remains 409. `is_to_user` does not participate
  in that check.
- A non-boolean `is_to_user`, including JSON `null` on create or PATCH, is a
  request validation error (422). Clients change the flag by sending `true`
  or `false`.
