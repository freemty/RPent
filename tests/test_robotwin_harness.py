from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from rpent.harnesses.robotwin import LingBotVLAExecutor, RPentRoboTwinBridge
from rpent.harnesses.robotwin.campaign import (
    HarnessVLACampaign,
    HarnessVLACampaignSpec,
)
import rpent.harnesses.robotwin.campaign as campaign_module


class FakeEnvironmentPort:
    actual_seed = 100
    is_terminal = False

    def __init__(self, root: Path) -> None:
        self.output_root = root
        self.sequence = 0
        self.actions: list[dict] = []
        self.native_actions: list[list[float]] = []
        self.last_receipt = None

    def start(self):
        return {"ok": True}

    def observe(self, observation_root: Path):
        observation_id = f"obs-{self.sequence}"
        target = observation_root / observation_id / "head_camera"
        target.mkdir(parents=True)
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        rgb[3, 4] = [10, 20, 30]
        depth = np.full((8, 8), 1000, dtype=np.float32)
        Image.fromarray(rgb).save(target / "rgb.png")
        np.save(target / "rgb.npy", rgb, allow_pickle=False)
        np.save(target / "depth-mm.npy", depth, allow_pickle=False)
        calibration = {
            "intrinsic_cv": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "extrinsic_cv": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        }
        (target / "calibration.json").write_text(json.dumps(calibration))
        payload = {
            "observation_id": observation_id,
            "cameras": {
                "head_camera": {
                    "width": 8,
                    "height": 8,
                    "files": {
                        "rgb_preview": {"path": "head_camera/rgb.png", "sha256": "rgb"},
                        "rgb_numpy": {"path": "head_camera/rgb.npy"},
                        "depth_numpy_mm": {"path": "head_camera/depth-mm.npy"},
                        "calibration": {"path": "head_camera/calibration.json"},
                    },
                }
            },
            "proprioception": {
                "end_effectors": {
                    "left": {"pose_xyz_xyzw": [0, 0, 1, 0, 0, 0, 1], "gripper": 1.0},
                    "right": {"pose_xyz_xyzw": [0, 0, 1, 0, 0, 0, 1], "gripper": 1.0},
                }
            },
            "previous_execution_receipt": self.last_receipt,
        }
        self.sequence += 1
        return payload, [target / "rgb.png"]

    def execute(self, action):
        self.actions.append(action)
        receipt = self.output_root / "receipts" / f"semantic-{len(self.actions)}.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text("{}")
        return {"path": receipt.relative_to(self.output_root).as_posix(), "sha256": "receipt", "receipt": {"consumed": True}}

    def capture_native_control_state(self):
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        return {
            "state_token": f"native-{len(self.native_actions):08d}",
            "cameras": {
                "head_camera": rgb,
                "left_camera": rgb,
                "right_camera": rgb,
            },
            "joint_position_14d": np.zeros(14, dtype=np.float32),
        }

    def execute_native_control(self, *, action_space, values, expected_state_token):
        assert action_space == "absolute_dual_arm_qpos_14d"
        assert expected_state_token == f"native-{len(self.native_actions):08d}"
        action = np.asarray(values).tolist()
        self.native_actions.append(action)
        return {
            "state_token_after": f"native-{len(self.native_actions):08d}",
            "action_space": action_space,
            "action_qpos_14d": action,
            "before_qpos_14d": [0.0] * 14,
            "after_qpos_14d": action,
            "environment_terminal": False,
        }

    def register_external_action_receipt(self, record):
        self.last_receipt = record

    def abort(self, _reason):
        self.is_terminal = True

    def persist_official_verdict(self):
        return {"path": "official-verdict.json", "sha256": "verdict", "verdict": {"official_success": False}}

    def close(self):
        pass


class FakeLingBotClient:
    def reset(self, robo_name):
        assert robo_name == "robotwin"

    def infer(self, observation):
        assert observation["observation.state"].shape == (14,)
        return {"action": np.ones((2, 14), dtype=np.float64)}

    def get_server_metadata(self):
        return {"model_id": "fake"}


def test_bridge_is_owned_by_rpent_and_refreshes_after_action(tmp_path: Path) -> None:
    runtime = FakeEnvironmentPort(tmp_path / "env")
    bridge = RPentRoboTwinBridge(
        runtime=runtime,
        policy_root=tmp_path / "policy",
        task_instruction="Open the microwave.",
    )
    bridge.start()
    projection = bridge.back_project(row=3, col=4)
    assert projection["rgb"] == [10, 20, 30]
    before = bridge.current["observation_id"]
    result = bridge.move_to(arm="left", xyz=[0.1, 0.1, 1.0], gripper=0.0)
    assert runtime.actions[0]["observation_id"] == before
    assert result["fresh_observation_id"] != before


def test_vla_executor_uses_only_neutral_native_control_port(tmp_path: Path) -> None:
    runtime = FakeEnvironmentPort(tmp_path / "env")
    executor = LingBotVLAExecutor(
        runtime=runtime,
        client=FakeLingBotClient(),
        expected_chunk_length=2,
    )
    record = executor.execute(
        prompt="Pull the microwave door open.",
        max_chunks=1,
        observation_id="obs-0",
        receipt_index=0,
    )
    assert len(runtime.native_actions) == 2
    assert record["receipt"]["native_action_count"] == 2
    assert runtime.last_receipt["sha256"] == record["sha256"]


def test_rpent_robotwin_harness_has_no_outer_control_plane_imports() -> None:
    root = Path(__file__).resolve().parents[1] / "rpent" / "harnesses" / "robotwin"
    text = "\n".join(path.read_text() for path in root.glob("*.py"))
    assert "benchmark." not in text
    assert "runtime.robotwin" not in text
    assert "agent_as_policy" not in text


def test_bootstrap_campaign_owns_planner_loop_and_compiles_memory(
    tmp_path: Path, monkeypatch
) -> None:
    class SuccessfulPort(FakeEnvironmentPort):
        def execute(self, action):
            receipt = super().execute(action)
            self.is_terminal = True
            return receipt

        def persist_official_verdict(self):
            path = self.output_root / "official-verdict.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"official_success": True}) + "\n")
            import hashlib

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            return {
                "path": path.relative_to(self.output_root).as_posix(),
                "sha256": digest,
                "verdict": {"official_success": True},
            }

    class FakePlanner:
        def __init__(self, **_kwargs):
            pass

        def solve(self, *, toolkit, **_kwargs):
            toolkit.execute_tool(
                "move_to",
                {"arm": "left", "xyz": [0.1, 0.1, 1.0], "gripper": 0.0},
            )
            return SimpleNamespace(
                error=None,
                finish_result={"status": "completed"},
                stats={"turns": 1},
            )

    monkeypatch.setattr(campaign_module, "CodexPlanner", FakePlanner)
    spec = HarnessVLACampaignSpec(
        campaign_id="mock-campaign",
        plan_hash="a" * 64,
        job_id="mock-job",
        task="open_microwave",
        task_instruction="Open the microwave.",
        build_seed=100,
        evaluation_seeds=(2,),
        reset_budget=0,
        action_chunk_length=2,
        max_turns=4,
        model_call_timeout_s=10,
        model="mock",
        reasoning_effort="medium",
        harness_revision="test",
    )
    campaign = HarnessVLACampaign(
        spec=spec,
        campaign_root=tmp_path / "campaign",
        environment_factory=lambda _seed, _episode, root: SuccessfulPort(root),
        vla_client=FakeLingBotClient(),
    )

    result = campaign.run_bootstrap()

    assert result["status"] == "memory_ready"
    assert result["successful_attempt"] == 0
    assert (tmp_path / "campaign/memory/manifest.json").is_file()
    events = (tmp_path / "campaign/bootstrap/public-trajectory.jsonl").read_text()
    assert "physical_tool_proposed" in events
    assert "official_verdict" in events
