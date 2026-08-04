"""Dependency-inversion contracts for the RPent RoboTwin Harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol


class RobotTwinEnvironmentPort(Protocol):
    """Privilege-clean port implemented by the simulator owner.

    RPent may observe and issue typed controls through this interface, but it
    never receives the live simulator object or its success predicate.
    """

    output_root: Path
    actual_seed: int
    is_terminal: bool

    def start(self) -> Mapping[str, Any]: ...

    def observe(self, observation_root: Path) -> tuple[dict[str, Any], list[Path]]: ...

    def execute(self, payload: Mapping[str, Any]) -> dict[str, Any]: ...

    def capture_native_control_state(self) -> dict[str, Any]: ...

    def execute_native_control(
        self,
        *,
        action_space: str,
        values: Any,
        expected_state_token: str,
    ) -> dict[str, Any]: ...

    def register_external_action_receipt(self, record: Mapping[str, Any]) -> None: ...

    def abort(self, reason: str) -> None: ...

    def persist_official_verdict(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


__all__ = ["RobotTwinEnvironmentPort"]

