from rpent.planner.codex_config import codex_mcp_config_overrides


def test_codex_reasoning_effort_is_optional_and_explicit() -> None:
    default = codex_mcp_config_overrides(mcp_url="http://127.0.0.1:1/mcp", base_url=None)
    medium = codex_mcp_config_overrides(
        mcp_url="http://127.0.0.1:1/mcp",
        base_url=None,
        reasoning_effort="medium",
    )

    assert not any("model_reasoning_effort" in item for item in default)
    assert 'model_reasoning_effort="medium"' in medium
