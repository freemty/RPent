"""RoboTwin toolkit variant with one frozen LingBot-VLA primitive."""

from __future__ import annotations

from typing import Any, Protocol

from rpent.dashboard.events import DashboardEventSink

from .toolkit import RobotTwinBridge, RobotTwinToolkit


class RobotTwinVLABridge(RobotTwinBridge, Protocol):
    """Trusted bridge that owns VLA inference and native action execution."""

    def vla_act(self, *, prompt: str, max_chunks: int = 4) -> dict[str, Any]: ...


VLA_TOOL_SPEC: dict[str, Any] = {
    "name": "vla_act",
    "description": (
        "Invoke the frozen RoboTwin-trained LingBot-VLA on the latest public RGB views "
        "and joint state. The prompt is the VLA language instruction. Each inference "
        "produces a bounded native dual-arm joint-action chunk; the trusted bridge "
        "executes it, records every action, and returns a fresh observation. Use this "
        "for contact-rich grasp, press, pull, or articulated-object motion. The result "
        "never exposes the benchmark success predicate."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "minLength": 1, "maxLength": 240},
            "max_chunks": {"type": "integer", "minimum": 1, "maximum": 12},
        },
        "required": ["prompt"],
    },
}


class RobotTwinVLAToolkit(RobotTwinToolkit):
    """Analytic RoboTwin tools plus the frozen LingBot-VLA executor."""

    def __init__(
        self,
        *,
        bridge: RobotTwinVLABridge,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        super().__init__(bridge=bridge, dashboard_events=dashboard_events)
        self.add_tool("vla_act", VLA_TOOL_SPEC, bridge.vla_act)


__all__ = ["RobotTwinVLABridge", "RobotTwinVLAToolkit", "VLA_TOOL_SPEC"]
