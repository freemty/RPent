"""RPent toolkit for an externally owned RoboTwin episode."""

from __future__ import annotations

from typing import Any, Protocol

from rpent.dashboard.events import DashboardEventSink, NullDashboardEventSink
from rpent.tools.toolkit import Toolkit


class RobotTwinBridge(Protocol):
    """Public, privilege-clean operations supplied by a trusted outer runtime."""

    def view_driver_state(self, step: int | None = None) -> dict[str, Any]: ...

    def view_camera_meta(self, camera: str = "head_camera") -> dict[str, Any]: ...

    def back_project(
        self,
        *,
        row: int,
        col: int,
        camera: str = "head_camera",
        step: int | None = None,
        patch_radius: int = 3,
    ) -> dict[str, Any]: ...

    def move_to(
        self,
        *,
        arm: str,
        xyz: list[float],
        gripper: float | None = None,
    ) -> dict[str, Any]: ...

    def move_pose(
        self,
        *,
        arm: str,
        xyz: list[float],
        orientation_xyzw: list[float],
        gripper: float | None = None,
    ) -> dict[str, Any]: ...

    def set_gripper(self, *, arm: str, gripper: float) -> dict[str, Any]: ...

    def release(self, *, arm: str) -> dict[str, Any]: ...


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "view_driver_state",
        "description": (
            "Read a saved policy-visible RoboTwin observation. Omit step for the latest. "
            "Returns RGB paths, proprioception, the prior execution receipt, and up to "
            "three RGB images. This tool never advances the simulator."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"step": {"type": ["integer", "null"]}},
        },
    },
    {
        "name": "view_camera_meta",
        "description": "Read public intrinsic/extrinsic calibration for a current RGB-D camera.",
        "input_schema": {
            "type": "object",
            "properties": {"camera": {"type": "string"}},
        },
    },
    {
        "name": "back_project",
        "description": (
            "Back-project one RGB pixel [row,col] through metric depth into world XYZ. "
            "The pixel must belong to the selected saved observation and camera."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "row": {"type": "integer"},
                "col": {"type": "integer"},
                "camera": {"type": "string"},
                "step": {"type": ["integer", "null"]},
                "patch_radius": {"type": "integer", "minimum": 0, "maximum": 8},
            },
            "required": ["row", "col"],
        },
    },
    {
        "name": "move_to",
        "description": (
            "Move one EEF to an absolute world-frame XYZ target while holding its current "
            "orientation. Optionally set its gripper (1=open, 0=closed). Returns a fresh observation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "gripper": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            },
            "required": ["arm", "xyz"],
        },
    },
    {
        "name": "move_pose",
        "description": (
            "Move one EEF to an absolute world-frame XYZ and normalized xyzw orientation. "
            "Optionally set its gripper (1=open, 0=closed). Returns a fresh observation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "orientation_xyzw": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "gripper": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            },
            "required": ["arm", "xyz", "orientation_xyzw"],
        },
    },
    {
        "name": "set_gripper",
        "description": "Hold the current EEF pose and set one gripper (1=open, 0=closed).",
        "input_schema": {
            "type": "object",
            "properties": {
                "arm": {"type": "string", "enum": ["left", "right"]},
                "gripper": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["arm", "gripper"],
        },
    },
    {
        "name": "release",
        "description": "Open one gripper while holding its current EEF pose; returns a fresh observation.",
        "input_schema": {
            "type": "object",
            "properties": {"arm": {"type": "string", "enum": ["left", "right"]}},
            "required": ["arm"],
        },
    },
]


class RobotTwinToolkit(Toolkit):
    """Common RPent IO tools plus RoboTwin inspection/analytic robot tools.

    No learned VLA tool is registered by this class.
    """

    def __init__(
        self,
        *,
        bridge: RobotTwinBridge,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        super().__init__(
            dashboard_events=dashboard_events or NullDashboardEventSink()
        )
        self._bridge = bridge
        handlers = {
            "view_driver_state": bridge.view_driver_state,
            "view_camera_meta": bridge.view_camera_meta,
            "back_project": bridge.back_project,
            "move_to": bridge.move_to,
            "move_pose": bridge.move_pose,
            "set_gripper": bridge.set_gripper,
            "release": bridge.release,
        }
        for spec in TOOLS_SPEC:
            self.add_tool(spec["name"], spec, handlers[spec["name"]])
