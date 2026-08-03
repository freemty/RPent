"""Pure Codex configuration serialization shared by the SDK planner and tests."""

from __future__ import annotations

import json
from typing import Any


PROVIDER_ID = "rpent_proxy"
PROVIDER_ENV_KEY = "RPENT_CODEX_PROVIDER_KEY"


def codex_mcp_config_overrides(
    *,
    mcp_url: str,
    base_url: str | None,
    reasoning_effort: str | None = None,
) -> list[str]:
    config: list[tuple[str, Any]] = [("mcp_servers.rpent.url", mcp_url)]
    if base_url:
        normalized = base_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = normalized + "/v1"
        config.extend(
            [
                ("model_provider", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.name", PROVIDER_ID),
                (f"model_providers.{PROVIDER_ID}.base_url", normalized),
                (f"model_providers.{PROVIDER_ID}.wire_api", "responses"),
                (f"model_providers.{PROVIDER_ID}.env_key", PROVIDER_ENV_KEY),
            ]
        )
    if reasoning_effort:
        config.append(("model_reasoning_effort", reasoning_effort))
    return [f"{key}={json.dumps(value)}" for key, value in config]
