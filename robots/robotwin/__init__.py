"""RoboTwin analytic-tool adapter for RPent.

The live simulator remains owned by the caller.  RPent receives one injected
bridge implementing the public RGB-D/action protocol; this package never
imports RoboTwin or an experiment control plane.
"""

from __future__ import annotations

from typing import Any

from .toolkit import RobotTwinBridge, RobotTwinToolkit
from .vla_toolkit import RobotTwinVLABridge, RobotTwinVLAToolkit
from .bootstrap_toolkit import (
    RobotTwinBootstrapVLABridge,
    RobotTwinBootstrapVLAToolkit,
)


def get_toolkit(*, bridge: RobotTwinBridge, dashboard: Any = None, **_: Any) -> RobotTwinToolkit:
    return RobotTwinToolkit(bridge=bridge, dashboard=dashboard)


def get_vla_toolkit(
    *, bridge: RobotTwinVLABridge, dashboard: Any = None, **_: Any
) -> RobotTwinVLAToolkit:
    return RobotTwinVLAToolkit(bridge=bridge, dashboard=dashboard)


def get_bootstrap_vla_toolkit(
    *, bridge: RobotTwinBootstrapVLABridge, dashboard: Any = None, **_: Any
) -> RobotTwinBootstrapVLAToolkit:
    return RobotTwinBootstrapVLAToolkit(bridge=bridge, dashboard=dashboard)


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
