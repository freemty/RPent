"""RPent-owned Harness implementation for externally owned RoboTwin episodes."""

from .bridge import RPentRoboTwinBridge
from .contracts import RobotTwinEnvironmentPort
from .controller import RPentBootstrapVLAController
from .vla import LingBotClient, LingBotVLAExecutor, RPentVLARoboTwinBridge
from .memory import compile_harness_vla_memory, verify_harness_vla_memory
from .lingbot_client import connect_lingbot_client

__all__ = [
    "LingBotClient",
    "LingBotVLAExecutor",
    "RPentBootstrapVLAController",
    "RPentRoboTwinBridge",
    "RPentVLARoboTwinBridge",
    "RobotTwinEnvironmentPort",
    "compile_harness_vla_memory",
    "connect_lingbot_client",
    "HarnessVLACampaign",
    "HarnessVLACampaignSpec",
    "verify_harness_vla_memory",
]


def __getattr__(name: str):
    """Load planner-dependent campaign types only when a live run needs them."""

    if name in {"HarnessVLACampaign", "HarnessVLACampaignSpec"}:
        from .campaign import HarnessVLACampaign, HarnessVLACampaignSpec

        return {
            "HarnessVLACampaign": HarnessVLACampaign,
            "HarnessVLACampaignSpec": HarnessVLACampaignSpec,
        }[name]
    raise AttributeError(name)
