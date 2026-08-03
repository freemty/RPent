from __future__ import annotations

from typing import Any

from robots.robotwin.toolkit import RobotTwinToolkit


class FakeBridge:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _call(self, name: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((name, kwargs))
        return {"name": name, **kwargs}

    def view_driver_state(self, step=None):
        return self._call("view_driver_state", step=step)

    def view_camera_meta(self, camera="head_camera"):
        return self._call("view_camera_meta", camera=camera)

    def back_project(self, **kwargs):
        return self._call("back_project", **kwargs)

    def move_to(self, **kwargs):
        return self._call("move_to", **kwargs)

    def move_pose(self, **kwargs):
        return self._call("move_pose", **kwargs)

    def set_gripper(self, **kwargs):
        return self._call("set_gripper", **kwargs)

    def release(self, **kwargs):
        return self._call("release", **kwargs)


def test_robotwin_toolkit_has_analytic_tools_and_no_vla() -> None:
    toolkit = RobotTwinToolkit(bridge=FakeBridge())
    names = [item["name"] for item in toolkit.get_tools_spec()]

    assert names == [
        "read_text_file",
        "write_text_file",
        "list_dir",
        "finish",
        "view_driver_state",
        "view_camera_meta",
        "back_project",
        "move_to",
        "move_pose",
        "set_gripper",
        "release",
    ]
    assert not {"pi0_pick", "pi0_doubled", "vla_act", "segment"} & set(names)


def test_robotwin_toolkit_routes_physical_calls_to_one_bridge() -> None:
    bridge = FakeBridge()
    toolkit = RobotTwinToolkit(bridge=bridge)

    result = toolkit.execute_tool(
        "move_to", {"arm": "left", "xyz": [0.1, 0.2, 0.9]}
    )

    assert result.result["name"] == "move_to"
    assert bridge.calls == [
        ("move_to", {"arm": "left", "xyz": [0.1, 0.2, 0.9]})
    ]
