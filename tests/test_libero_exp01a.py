# Copyright 2026 RPent Contributors

from experiments.libero.exp00c_runtime import _child_command
from experiments.libero.exp01a import (
    BASE_URL,
    MODEL,
    REASONING_EFFORT,
    campaign_args,
    profile_manifest,
)


def test_exp01a_freezes_native_kimi_k3_medium_profile(tmp_path) -> None:
    args = campaign_args(["--output-root", str(tmp_path / "run")])
    profile = profile_manifest()

    assert args.experiment_id == "exp01a"
    assert args.planner == "api"
    assert args.model == MODEL == "anthropic:k3"
    assert args.base_url == BASE_URL == "https://api.kimi.com/coding"
    assert args.reasoning_effort == REASONING_EFFORT == "medium"
    assert args.reasoning_extra_body
    assert not args.no_images
    assert profile["reasoning_transport"] == "top_level_request_field"


def test_exp01a_child_process_retains_native_planner_identity(tmp_path) -> None:
    args = campaign_args(["--output-root", str(tmp_path / "run")])
    args.vla_endpoint = "http://127.0.0.1:10101"
    args.sam3_endpoint = "http://127.0.0.1:10102"

    command = _child_command(
        args,
        "_bootstrap-one",
        task=1,
        run_root=tmp_path / "task-01",
    )

    joined = " ".join(command)
    assert "--experiment-id exp01a" in joined
    assert "--planner api" in joined
    assert "--model anthropic:k3" in joined
    assert "--base-url https://api.kimi.com/coding" in joined
    assert "--reasoning-effort medium" in joined
    assert "--reasoning-extra-body" in command
