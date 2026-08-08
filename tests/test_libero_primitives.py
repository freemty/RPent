# Copyright 2026 RPent Contributors

import numpy as np

from experiments.libero.exp00b import _agent_runtime_capabilities
from robots.libero.tools import LiberoPrimitives


class _FakeEnv:
    episode_terminated = False
    episode_truncated = False

    def raw_obs(self):
        return {"robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0])}


def _primitive() -> LiberoPrimitives:
    primitive = LiberoPrimitives.__new__(LiberoPrimitives)
    primitive.env = _FakeEnv()
    primitive._last_obs_eef_pos = np.zeros(3, dtype=np.float32)
    return primitive


def test_move_to_stops_after_bounded_no_progress_window() -> None:
    primitive = _primitive()
    primitive._step_env = lambda _action: None

    result = primitive.move_to(
        [0.0, 0.0, 0.2],
        max_steps=100,
        stall_window=6,
        stall_epsilon=0.001,
    )

    assert result["stalled"]
    assert result["steps_used"] == 5
    assert result["final_dist_m"] == 0.2
    assert "move_pose" in result["suggested_recovery"]


def test_move_to_reaches_target_without_false_stall() -> None:
    primitive = _primitive()

    def advance(action) -> None:
        primitive._last_obs_eef_pos += action[:3] * 0.05

    primitive._step_env = advance
    result = primitive.move_to([0.0, 0.0, 0.1], max_steps=20)

    assert not result["stalled"]
    assert result["steps_used"] == 4
    assert result["final_dist_m"] == 0.0


def test_move_pose_stops_after_bounded_no_progress_window() -> None:
    primitive = _primitive()
    primitive._step_env = lambda _action: None

    result = primitive.move_pose(
        [0.0, 0.0, 0.2],
        target_pitch=0.0,
        max_steps=100,
        stall_window=6,
        stall_epsilon=0.001,
    )

    assert result["stalled"]
    assert result["steps_used"] == 5
    assert result["final_dist_m"] == 0.2
    assert "do not repeat" in result["suggested_recovery"]


def test_orientation_primitives_dependency_is_available() -> None:
    primitive = _primitive()
    primitive._step_env = lambda _action: None

    capabilities = _agent_runtime_capabilities()
    pitch = primitive.rotate_pitch(delta_pitch=0.0)
    pose = primitive.move_pose([0.0, 0.0, 0.0])

    assert capabilities["orientation_primitives_ready"]
    assert pitch["final_err"] == 0.0
    assert pose["final_dist_m"] == 0.0
