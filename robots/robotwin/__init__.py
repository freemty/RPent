"""RoboTwin analytic-tool adapter for RPent.

The live simulator remains owned by the caller.  RPent receives one injected
bridge implementing the public RGB-D/action protocol; this package never
imports RoboTwin or an experiment control plane.
"""

from __future__ import annotations

from typing import Any

from rpent.dashboard.events import DashboardEventSink

from .toolkit import RobotTwinBridge, RobotTwinToolkit
from .vla_toolkit import RobotTwinVLABridge, RobotTwinVLAToolkit
from .bootstrap_toolkit import (
    RobotTwinBootstrapVLABridge,
    RobotTwinBootstrapVLAToolkit,
)


def get_toolkit(
    *,
    bridge: RobotTwinBridge,
    dashboard_events: DashboardEventSink | None = None,
    **_: Any,
) -> RobotTwinToolkit:
    return RobotTwinToolkit(bridge=bridge, dashboard_events=dashboard_events)


def get_vla_toolkit(
    *,
    bridge: RobotTwinVLABridge,
    dashboard_events: DashboardEventSink | None = None,
    **_: Any,
) -> RobotTwinVLAToolkit:
    return RobotTwinVLAToolkit(bridge=bridge, dashboard_events=dashboard_events)


def get_bootstrap_vla_toolkit(
    *,
    bridge: RobotTwinBootstrapVLABridge,
    dashboard_events: DashboardEventSink | None = None,
    **_: Any,
) -> RobotTwinBootstrapVLAToolkit:
    return RobotTwinBootstrapVLAToolkit(
        bridge=bridge,
        dashboard_events=dashboard_events,
    )


__all__ = [
    "RobotTwinBridge",
    "RobotTwinToolkit",
    "RobotTwinVLABridge",
    "RobotTwinVLAToolkit",
    "RobotTwinBootstrapVLABridge",
    "RobotTwinBootstrapVLAToolkit",
    "get_toolkit",
    "get_vla_toolkit",
    "get_bootstrap_vla_toolkit",
]
