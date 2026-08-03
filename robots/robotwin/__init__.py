"""RoboTwin analytic-tool adapter for RPent.

The live simulator remains owned by the caller.  RPent receives one injected
bridge implementing the public RGB-D/action protocol; this package never
imports RoboTwin or an experiment control plane.
"""

from __future__ import annotations

from typing import Any

from .toolkit import RobotTwinBridge, RobotTwinToolkit


def get_toolkit(*, bridge: RobotTwinBridge, dashboard: Any = None, **_: Any) -> RobotTwinToolkit:
    return RobotTwinToolkit(bridge=bridge, dashboard=dashboard)


__all__ = ["RobotTwinBridge", "RobotTwinToolkit", "get_toolkit"]
