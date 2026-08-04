# Copyright 2026 RPent Contributors

from pathlib import Path

import numpy as np
import pytest

from experiments.robotwin.exp00a import NativeQposRoboTwinPort


class FakeEnvironment:
    def __init__(self) -> None:
        self.joints = np.arange(14, dtype=np.float32)
        self.eval_success = False
        self.actions = []

    def get_obs(self):
        image = np.zeros((4, 5, 3), dtype=np.uint8)
        return {
            "observation": {
                "head_camera": {"rgb": image},
                "left_camera": {"rgb": image},
                "right_camera": {"rgb": image},
            },
            "joint_action": {"vector": self.joints.copy()},
        }

    def take_action(self, action, *, action_type):
        assert action_type == "qpos"
        self.actions.append(np.asarray(action).copy())
        self.joints = np.asarray(action, dtype=np.float32)


class FakeRuntime:
    output_root = Path("/tmp/exp00a-test")
    actual_seed = 100_000
    is_terminal = False
    last_receipt = None

    def __init__(self) -> None:
        self.environment = FakeEnvironment()

    def _require_environment(self):
        return self.environment


def test_native_qpos_port_enforces_state_tokens() -> None:
    runtime = FakeRuntime()
    port = NativeQposRoboTwinPort(runtime)
    state = port.capture_native_control_state()
    assert state["joint_position_14d"].shape == (14,)
    assert set(state["cameras"]) == {"head_camera", "left_camera", "right_camera"}

    receipt = port.execute_native_control(
        action_space="absolute_dual_arm_qpos_14d",
        values=np.ones(14),
        expected_state_token=state["state_token"],
    )
    assert receipt["state_token_after"] != state["state_token"]
    assert len(runtime.environment.actions) == 1

    with pytest.raises(RuntimeError, match="stale"):
        port.execute_native_control(
            action_space="absolute_dual_arm_qpos_14d",
            values=np.ones(14),
            expected_state_token=state["state_token"],
        )


def test_native_qpos_port_registers_public_receipt() -> None:
    runtime = FakeRuntime()
    port = NativeQposRoboTwinPort(runtime)
    port.register_external_action_receipt({"path": "receipt.json", "sha256": "abc"})
    assert runtime.last_receipt == {"path": "receipt.json", "sha256": "abc"}
