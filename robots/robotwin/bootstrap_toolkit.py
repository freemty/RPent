"""Harness-VLA bootstrap toolkit for an externally owned RoboTwin runtime."""

from __future__ import annotations

from typing import Any, Protocol

from rpent.dashboard.events import DashboardEventSink

from .vla_toolkit import RobotTwinVLABridge, RobotTwinVLAToolkit


class RobotTwinBootstrapVLABridge(RobotTwinVLABridge, Protocol):
    """Bridge contract for one task bootstrap exploration.

    The trusted caller owns simulator reset, attempt accounting, official
    verdict publication, and trajectory persistence.  RPent only requests a
    reset and receives the next public observation.
    """

    def episode_reset(self, *, reason: str) -> dict[str, Any]: ...


RESET_TOOL_SPEC: dict[str, Any] = {
    "name": "episode_reset",
    "description": (
        "End the current bootstrap attempt, ask the trusted Harness to record its "
        "official boundary verdict, reset the same reference task, and return the "
        "first public observation of a new attempt. This tool is available only "
        "during bootstrap and consumes one reset from the explicit reset budget."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "reason": {"type": "string", "minLength": 1, "maxLength": 500},
        },
        "required": ["reason"],
    },
}


class RobotTwinBootstrapVLAToolkit(RobotTwinVLAToolkit):
    """VLA + analytic toolkit with a bootstrap-only reset primitive."""

    def __init__(
        self,
        *,
        bridge: RobotTwinBootstrapVLABridge,
        dashboard_events: DashboardEventSink | None = None,
    ) -> None:
        super().__init__(bridge=bridge, dashboard_events=dashboard_events)
        self.add_tool("episode_reset", RESET_TOOL_SPEC, bridge.episode_reset)


__all__ = [
    "RESET_TOOL_SPEC",
    "RobotTwinBootstrapVLABridge",
    "RobotTwinBootstrapVLAToolkit",
]
