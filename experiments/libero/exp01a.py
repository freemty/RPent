# Copyright 2026 RPent Contributors

"""Run the Exp01A native-API Harness comparison with Kimi Code K3."""

from __future__ import annotations

import json
import os
import sys
from typing import Sequence

from experiments.libero import exp00c_runtime

EXPERIMENT_ID = "exp01a"
PROVIDER_PROFILE = "kimi_code_k3_anthropic_medium_v1"
PLANNER = "api"
MODEL = "anthropic:k3"
BASE_URL = "https://api.kimi.com/coding"
REASONING_EFFORT = "medium"
MAX_OUTPUT_TOKENS = 8192


def profile_manifest() -> dict[str, object]:
    """Return the frozen, credential-free Exp01A planner identity."""
    return {
        "schema": "rpent.exp01a-native-api-profile.v1",
        "experiment_id": EXPERIMENT_ID,
        "provider_profile": PROVIDER_PROFILE,
        "planner": PLANNER,
        "protocol": "anthropic_messages",
        "model": MODEL,
        "base_url": BASE_URL,
        "reasoning_effort": REASONING_EFFORT,
        "reasoning_transport": "top_level_request_field",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "images_enabled": True,
        "task_protocol": "exp00c_five_task_memory_transfer",
    }


def campaign_args(argv: Sequence[str] | None = None):
    """Parse shared campaign flags and bind the frozen Kimi profile."""
    arguments = list(argv if argv is not None else sys.argv[1:])
    args = exp00c_runtime.build_parser().parse_args(["run-campaign", *arguments])
    conflicts = {
        "model": (args.model, MODEL),
        "base_url": (args.base_url, BASE_URL),
        "reasoning_effort": (args.reasoning_effort, REASONING_EFFORT),
    }
    for name, (provided, expected) in conflicts.items():
        if provided is not None and provided != expected:
            raise SystemExit(
                f"Exp01A freezes --{name.replace('_', '-')}={expected}; "
                f"received {provided}"
            )
    if args.no_images:
        raise SystemExit("Exp01A freezes image input as enabled")
    args.experiment_id = EXPERIMENT_ID
    args.planner = PLANNER
    args.model = MODEL
    args.base_url = BASE_URL
    args.reasoning_effort = REASONING_EFFORT
    args.reasoning_extra_body = True
    args.max_tokens = MAX_OUTPUT_TOKENS
    return args


def _bind_provider_key() -> None:
    """Map the shared credential name without persisting or printing its value."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    native_key = os.environ.get("NATIVE_MODEL_API_KEY")
    if not native_key:
        raise SystemExit(
            "Exp01A requires ANTHROPIC_API_KEY or NATIVE_MODEL_API_KEY in the "
            "process environment"
        )
    os.environ["ANTHROPIC_API_KEY"] = native_key


def main(argv: Sequence[str] | None = None) -> int:
    """Run the frozen five-task campaign through RPent's native API loop."""
    args = campaign_args(argv)
    _bind_provider_key()
    payload = exp00c_runtime.run_campaign(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
