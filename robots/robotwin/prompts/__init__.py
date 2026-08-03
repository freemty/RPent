"""RoboTwin prompt bundle."""

from .system import SYSTEM
from .user import USER
from .vla import SYSTEM_VLA
from .bootstrap_vla import SYSTEM_VLA_BOOTSTRAP, USER_VLA_BOOTSTRAP
from .evaluation_vla import SYSTEM_VLA_EVALUATION, USER_VLA_EVALUATION

__all__ = [
    "SYSTEM",
    "SYSTEM_VLA",
    "SYSTEM_VLA_BOOTSTRAP",
    "SYSTEM_VLA_EVALUATION",
    "USER",
    "USER_VLA_BOOTSTRAP",
    "USER_VLA_EVALUATION",
]
