# Copyright 2026 RPent Contributors

from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.providers.anthropic import AnthropicProvider

from rpent.planner.api_loop import _build_model_settings


def test_kimi_reasoning_effort_can_use_anthropic_extra_body() -> None:
    model = AnthropicModel(
        "k3",
        provider=AnthropicProvider(
            api_key="test-key",
            base_url="https://api.kimi.com/coding",
        ),
    )

    settings = _build_model_settings(
        model,
        8192,
        reasoning_effort="medium",
        reasoning_extra_body=True,
    )

    assert settings["max_tokens"] == 8192
    assert settings["extra_body"] == {"reasoning_effort": "medium"}
