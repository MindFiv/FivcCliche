import pytest

from fivccliche.utils.prompt_templates import (
    BUILTIN_CONTEXT_KEYS,
    assemble_runtime_context,
    list_prompt_placeholders,
    validate_agent_prompt_templates,
)


def test_list_prompt_placeholders_reads_brace_and_bare_names():
    prompt = "now ${time}, temperament $avatar_temperament, price $$5"
    assert list_prompt_placeholders(prompt) == {"time", "avatar_temperament"}


def test_validate_accepts_builtin_and_declared_defaults():
    validate_agent_prompt_templates(
        "hello ${time}, you are ${avatar_name}",
        {"context_defaults": {"avatar_name": "月兔"}},
    )


def test_validate_rejects_undeclared_placeholder():
    with pytest.raises(ValueError, match="avatar_name"):
        validate_agent_prompt_templates("你是 ${avatar_name}", {})


def test_validate_rejects_non_string_default():
    with pytest.raises(ValueError, match="context_defaults"):
        validate_agent_prompt_templates(
            "你是 ${avatar_name}",
            {"context_defaults": {"avatar_name": 1}},
        )


def test_assemble_enricher_wins_over_client_and_defaults_fill_gaps():
    assembled = assemble_runtime_context(
        base_context={
            "user_uuid": "u1",
            "chat_uuid": "c1",
            "timezone": "Asia/Shanghai",
            "time": "lazy",
            "profile_uuid": "p1",
            "avatar_temperament": "伪造",
        },
        persisted_context={
            "profile_uuid": "p1",
            "avatar_temperament": "伪造",
            "pages": ["chat"],
        },
        enricher_values={"avatar_temperament": "安静"},
        context_defaults={
            "avatar_temperament": "安静陪伴",
            "avatar_name": "月兔",
        },
    )
    assert assembled["avatar_temperament"] == "安静"
    assert assembled["avatar_name"] == "月兔"
    assert assembled["profile_uuid"] == "p1"
    assert assembled["pages"] == ["chat"]
    assert "time" in assembled
    assert BUILTIN_CONTEXT_KEYS == {"user_uuid", "chat_uuid", "timezone", "time"}
