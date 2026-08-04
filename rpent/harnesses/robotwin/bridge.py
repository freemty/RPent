"""RPent-owned RoboTwin Harness bridge over a neutral environment port."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

from .contracts import RobotTwinEnvironmentPort


EventSink = Callable[[str, Mapping[str, Any]], None]


def _backproject_pixel(
    depth_mm: Any,
    intrinsic_cv: Any,
    extrinsic_cv: Any,
    col: int,
    row: int,
    *,
    patch_radius: int,
) -> list[float]:
    import numpy as np

    depth = np.asarray(depth_mm, dtype=np.float64)
    patch = depth[
        max(0, row - patch_radius) : row + patch_radius + 1,
        max(0, col - patch_radius) : col + patch_radius + 1,
    ]
    valid = patch[np.isfinite(patch) & (patch > 1e-6)]
    if not valid.size:
        raise ValueError("selected depth patch contains no valid metric depth")
    z_m = float(np.median(valid)) / 1000.0
    intrinsic = np.asarray(intrinsic_cv, dtype=np.float64)
    extrinsic = np.asarray(extrinsic_cv, dtype=np.float64)
    if intrinsic.shape != (3, 3) or extrinsic.shape not in {(3, 4), (4, 4)}:
        raise ValueError("camera calibration must be 3x3 intrinsic and 3x4/4x4 extrinsic")
    if extrinsic.shape == (3, 4):
        extrinsic = np.vstack([extrinsic, [0.0, 0.0, 0.0, 1.0]])
    x_m = (col - float(intrinsic[0, 2])) * z_m / float(intrinsic[0, 0])
    y_m = (row - float(intrinsic[1, 2])) * z_m / float(intrinsic[1, 1])
    world_xyz = np.linalg.inv(extrinsic) @ np.asarray([x_m, y_m, z_m, 1.0])
    return [round(float(value), 6) for value in world_xyz[:3]]


class RPentRoboTwinBridge:
    """One-writer Harness bridge with no simulator or benchmark imports."""

    def __init__(
        self,
        *,
        runtime: RobotTwinEnvironmentPort,
        policy_root: Path,
        task_instruction: str,
        event_sink: EventSink | None = None,
    ) -> None:
        self.runtime = runtime
        self.policy_root = policy_root.expanduser().resolve()
        self.observation_root = self.policy_root / "observations"
        self.task_instruction = task_instruction
        self.event_sink = event_sink or (lambda _name, _payload: None)
        self.observations: list[dict[str, Any]] = []
        self.action_count = 0
        self.started = False
        self.finalized = False

    @property
    def current(self) -> dict[str, Any]:
        if not self.observations:
            raise RuntimeError("RPent bridge has no published observation")
        return self.observations[-1]

    def start(self) -> dict[str, Any]:
        if self.started:
            raise RuntimeError("RPent bridge is already started")
        reset = dict(self.runtime.start())
        self.started = True
        self.event_sink("environment_reset", {"actual_seed": self.runtime.actual_seed})
        self._publish_observation(cause="reset")
        return reset

    def _publish_observation(self, *, cause: str) -> dict[str, Any]:
        observation, _ = self.runtime.observe(self.observation_root)
        self.observations.append(observation)
        self.event_sink(
            "observation_published",
            {
                "observation_id": observation["observation_id"],
                "step": len(self.observations) - 1,
                "cause": cause,
            },
        )
        return observation

    def _select(self, step: int | None) -> tuple[int, dict[str, Any], Path]:
        if step is None:
            index = len(self.observations) - 1
        elif isinstance(step, bool) or not isinstance(step, int):
            raise ValueError("step must be an integer or null")
        else:
            index = step
        if index < 0 or index >= len(self.observations):
            raise ValueError(f"unknown saved observation step: {index}")
        observation = self.observations[index]
        root = self.observation_root / observation["observation_id"]
        return index, observation, root

    def view_driver_state(self, step: int | None = None) -> dict[str, Any]:
        index, observation, root = self._select(step)
        cameras: dict[str, Any] = {}
        image_bytes: list[bytes] = []
        preferred = ("head_camera", "front_camera", "left_camera", "right_camera")
        for camera_name in preferred:
            camera = observation["cameras"].get(camera_name)
            if not isinstance(camera, Mapping):
                continue
            rgb_path = root / camera["files"]["rgb_preview"]["path"]
            cameras[camera_name] = {
                "rgb_path": str(rgb_path),
                "width": camera["width"],
                "height": camera["height"],
                "rgb_sha256": camera["files"]["rgb_preview"]["sha256"],
            }
            if len(image_bytes) < 3:
                image_bytes.append(rgb_path.read_bytes())
        payload: dict[str, Any] = {
            "step": index,
            "observation_id": observation["observation_id"],
            "task_language": self.task_instruction,
            "cameras": cameras,
            "proprioception": observation["proprioception"],
            "previous_execution_receipt": observation["previous_execution_receipt"],
            "note": "Policy-visible evidence only; no success signal is included.",
        }
        for key, data in zip(
            ("_image_bytes", "_image_cam_bytes", "_image_wrist_bytes"), image_bytes
        ):
            payload[key] = data
        self.event_sink(
            "inspection_tool_result",
            {
                "tool": "view_driver_state",
                "step": index,
                "observation_id": observation["observation_id"],
            },
        )
        return payload

    def view_camera_meta(self, camera: str = "head_camera") -> dict[str, Any]:
        index, observation, root = self._select(None)
        record = observation["cameras"].get(camera)
        if not isinstance(record, Mapping):
            raise ValueError(f"unknown current camera: {camera}")
        calibration = json.loads(
            (root / record["files"]["calibration"]["path"]).read_text(encoding="utf-8")
        )
        return {
            "step": index,
            "observation_id": observation["observation_id"],
            "camera": camera,
            "width": record["width"],
            "height": record["height"],
            "calibration": calibration,
        }

    def back_project(
        self,
        *,
        row: int,
        col: int,
        camera: str = "head_camera",
        step: int | None = None,
        patch_radius: int = 3,
    ) -> dict[str, Any]:
        import numpy as np

        index, observation, root = self._select(step)
        record = observation["cameras"].get(camera)
        if not isinstance(record, Mapping):
            raise ValueError(f"unknown camera: {camera}")
        if isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < record["height"]:
            raise ValueError(f"row is outside [0,{record['height']})")
        if isinstance(col, bool) or not isinstance(col, int) or not 0 <= col < record["width"]:
            raise ValueError(f"col is outside [0,{record['width']})")
        if isinstance(patch_radius, bool) or not isinstance(patch_radius, int) or not 0 <= patch_radius <= 8:
            raise ValueError("patch_radius must be an integer in [0,8]")
        depth = np.load(root / record["files"]["depth_numpy_mm"]["path"], allow_pickle=False)
        rgb = np.load(root / record["files"]["rgb_numpy"]["path"], allow_pickle=False)
        calibration = json.loads(
            (root / record["files"]["calibration"]["path"]).read_text(encoding="utf-8")
        )
        xyz = _backproject_pixel(
            depth,
            calibration["intrinsic_cv"],
            calibration["extrinsic_cv"],
            col,
            row,
            patch_radius=patch_radius,
        )
        patch = depth[
            max(0, row - patch_radius) : row + patch_radius + 1,
            max(0, col - patch_radius) : col + patch_radius + 1,
        ]
        valid = patch[np.isfinite(patch) & (patch > 1e-6)]
        payload = {
            "step": index,
            "observation_id": observation["observation_id"],
            "camera": camera,
            "pixel_rc": [row, col],
            "rgb": [int(value) for value in rgb[row, col]],
            "world_xyz_m": xyz,
            "valid_depth_count": int(valid.size),
            "median_depth_mm": None if not valid.size else round(float(np.median(valid)), 3),
            "patch_radius": patch_radius,
        }
        self.event_sink("inspection_tool_result", {"tool": "back_project", **payload})
        return payload

    def _current_arm(self, arm: str) -> dict[str, Any]:
        if arm not in {"left", "right"}:
            raise ValueError("arm must be left or right")
        return self.current["proprioception"]["end_effectors"][arm]

    @staticmethod
    def _vector(value: list[float], length: int, name: str) -> list[float]:
        if not isinstance(value, list) or len(value) != length:
            raise ValueError(f"{name} must contain {length} numbers")
        output = [float(item) for item in value]
        if not all(math.isfinite(item) for item in output):
            raise ValueError(f"{name} must contain finite numbers")
        return output

    def _execute(
        self,
        *,
        tool: str,
        arm: str,
        xyz: list[float],
        orientation_xyzw: list[float],
        gripper: float,
    ) -> dict[str, Any]:
        if self.finalized:
            raise RuntimeError("episode is already finalized")
        observation_id = self.current["observation_id"]
        action_id = f"rpent-action-{self.action_count:04d}"
        action = {
            "schema": "robot-harness-action.v1",
            "observation_id": observation_id,
            "action_id": action_id,
            "action": "move_to",
            "arguments": {
                "arm": arm,
                "position_m": self._vector(xyz, 3, "xyz"),
                "orientation_xyzw": self._vector(orientation_xyzw, 4, "orientation_xyzw"),
                "gripper": float(gripper),
            },
        }
        self.event_sink(
            "physical_tool_proposed",
            {
                "tool": tool,
                "action_id": action_id,
                "observation_id": observation_id,
                "arguments": action["arguments"],
            },
        )
        receipt = self.runtime.execute(action)
        self.action_count += 1
        self.event_sink(
            "physical_tool_consumed",
            {
                "tool": tool,
                "action_id": action_id,
                "receipt_ref": receipt["path"],
                "receipt_sha256": receipt["sha256"],
            },
        )
        fresh = self._publish_observation(cause=action_id)
        response = self.view_driver_state(len(self.observations) - 1)
        response.update(
            {
                "tool": tool,
                "action_id": action_id,
                "execution_receipt": receipt,
                "fresh_observation_id": fresh["observation_id"],
            }
        )
        return response

    def move_to(self, *, arm: str, xyz: list[float], gripper: float | None = None) -> dict[str, Any]:
        state = self._current_arm(arm)
        return self._execute(
            tool="move_to",
            arm=arm,
            xyz=xyz,
            orientation_xyzw=state["pose_xyz_xyzw"][3:],
            gripper=state["gripper"] if gripper is None else gripper,
        )

    def move_pose(
        self,
        *,
        arm: str,
        xyz: list[float],
        orientation_xyzw: list[float],
        gripper: float | None = None,
    ) -> dict[str, Any]:
        state = self._current_arm(arm)
        return self._execute(
            tool="move_pose",
            arm=arm,
            xyz=xyz,
            orientation_xyzw=orientation_xyzw,
            gripper=state["gripper"] if gripper is None else gripper,
        )

    def set_gripper(self, *, arm: str, gripper: float) -> dict[str, Any]:
        state = self._current_arm(arm)
        return self._execute(
            tool="set_gripper",
            arm=arm,
            xyz=state["pose_xyz_xyzw"][:3],
            orientation_xyzw=state["pose_xyz_xyzw"][3:],
            gripper=gripper,
        )

    def release(self, *, arm: str) -> dict[str, Any]:
        state = self._current_arm(arm)
        return self._execute(
            tool="release",
            arm=arm,
            xyz=state["pose_xyz_xyzw"][:3],
            orientation_xyzw=state["pose_xyz_xyzw"][3:],
            gripper=1.0,
        )

    def finalize(self, *, reason: str) -> dict[str, Any]:
        if self.finalized:
            raise RuntimeError("episode is already finalized")
        if not self.runtime.is_terminal:
            self.runtime.abort(reason)
            self.event_sink("trusted_abort", {"reason": reason})
        verdict = self.runtime.persist_official_verdict()
        self.finalized = True
        self.event_sink(
            "official_verdict",
            {
                "official_success": verdict["verdict"]["official_success"],
                "verdict_ref": verdict["path"],
                "verdict_sha256": verdict["sha256"],
            },
        )
        return verdict

    def close(self) -> None:
        self.runtime.close()


__all__ = ["EventSink", "RPentRoboTwinBridge"]
