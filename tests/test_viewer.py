# Copyright 2026 RPent Contributors

"""Tests for the read-only Exp00B Viewer."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from viewer.app import SUMMARY_SCHEMA, create_app, load_exp00b


def _fixture_summary(tmp_path: Path) -> Path:
    run = tmp_path / "libero_goal_task-t01-s0"
    (run / "images").mkdir(parents=True)
    (run / "images/image_00.png").write_bytes(b"png-evidence")
    (run / "episode.mp4").write_bytes(b"mp4-evidence")
    (run / "states.json").write_text(
        json.dumps(
            [
                {
                    "step_idx": 0,
                    "task_language": "Put the plate on the stove",
                    "libero_terminated": True,
                    "episode_truncated": False,
                    "state": {"robot0_eef_pos": [0, 0, 1]},
                }
            ]
        )
    )
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            {
                "schema": SUMMARY_SCHEMA,
                "suite": "libero_goal_task",
                "seed": 0,
                "runs": [
                    {
                        "task": 1,
                        "seed": 0,
                        "output_dir": str(run),
                        "verdict": "official_success",
                    }
                ],
            }
        )
    )
    return summary


def test_viewer_normalizes_trusted_state_and_claim_boundary(tmp_path: Path) -> None:
    payload = load_exp00b(_fixture_summary(tmp_path))

    assert payload["official_successes"] == 1
    assert payload["scored"] is False
    assert payload["support_only_not_a_benchmark_score"] is True
    assert payload["protocol"] == {
        "tasks": 1,
        "episodes_per_task": 1,
        "cross_episode_memory": False,
        "episode_retry": False,
        "seed": 0,
    }
    assert payload["runs"][0]["verdict"] == "official_success"
    assert payload["runs"][0]["attempts_allowed"] == 1
    assert payload["runs"][0]["cross_episode_memory"] is False
    assert payload["runs"][0]["episode_retry"] is False
    assert payload["runs"][0]["verdict_matches_summary"] is True
    assert payload["runs"][0]["video_kind"] == "continuous_episode"
    assert payload["runs"][0]["steps"][0]["media"][0]["id"] == "agentview"


def test_viewer_serves_ui_and_restricted_artifacts(tmp_path: Path) -> None:
    client = TestClient(create_app(_fixture_summary(tmp_path)))

    assert client.get("/").status_code == 200
    assert b"10-task single-pass baseline" in client.get("/").content
    assert client.get("/static/rpent-ui.css").status_code == 200
    assert client.get("/api/exp00b").status_code == 200
    assert client.get("/artifacts/1/images/image_00.png").content == b"png-evidence"
    assert client.get("/artifacts/1/states.json").status_code == 200
    assert client.get("/artifacts/1/world/world_00.npy").status_code == 404
    assert client.get("/artifacts/1/../states.json").status_code == 404
