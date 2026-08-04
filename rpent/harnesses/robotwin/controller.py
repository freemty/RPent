"""Attempt-aware Harness-VLA bootstrap controller."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from .contracts import RobotTwinEnvironmentPort
from .vla import LingBotVLAExecutor, RPentVLARoboTwinBridge


RuntimeFactory = Callable[[int, Path], RobotTwinEnvironmentPort]
ExecutorFactory = Callable[[RobotTwinEnvironmentPort], LingBotVLAExecutor]
EventSink = Callable[[str, Mapping[str, Any]], None]


class RPentBootstrapVLAController:
    """Keep one planner session while trusted simulator attempts rotate."""

    def __init__(
        self,
        *,
        bootstrap_root: Path,
        runtime_factory: RuntimeFactory,
        executor_factory: ExecutorFactory,
        reset_budget: int,
        task_instruction: str,
        event_sink: EventSink,
    ) -> None:
        if isinstance(reset_budget, bool) or not isinstance(reset_budget, int) or reset_budget < 0:
            raise ValueError("reset_budget must be a non-negative integer")
        self.bootstrap_root = bootstrap_root.resolve()
        self.runtime_factory = runtime_factory
        self.executor_factory = executor_factory
        self.reset_budget = reset_budget
        self.task_instruction = task_instruction
        self.event_sink = event_sink
        self.attempt = -1
        self.active: RPentVLARoboTwinBridge | None = None
        self.attempt_results: list[dict[str, Any]] = []
        self.successful_attempt: int | None = None
        self.total_action_count = 0
        self.total_vla_call_count = 0
        self.total_vla_native_action_count = 0

    def _event(self, name: str, payload: Mapping[str, Any]) -> None:
        self.event_sink(name, {"attempt": self.attempt, **dict(payload)})

    def _start_attempt(self) -> dict[str, Any]:
        self.attempt += 1
        attempt_root = self.bootstrap_root / "attempts" / f"attempt-{self.attempt:03d}"
        attempt_root.mkdir(parents=True, exist_ok=False)
        runtime = self.runtime_factory(self.attempt, attempt_root / "environment")
        bridge = RPentVLARoboTwinBridge(
            runtime=runtime,
            policy_root=attempt_root / "policy-evidence",
            task_instruction=self.task_instruction,
            event_sink=self._event,
            vla_executor=self.executor_factory(runtime),
        )
        self.active = bridge
        self._event(
            "attempt_started",
            {"attempt_root": attempt_root.relative_to(self.bootstrap_root).as_posix()},
        )
        return bridge.start()

    def start(self) -> dict[str, Any]:
        if self.attempt != -1:
            raise RuntimeError("bootstrap controller is already started")
        return self._start_attempt()

    def _require_active(self) -> RPentVLARoboTwinBridge:
        if self.active is None:
            raise RuntimeError("bootstrap has no active simulator attempt")
        return self.active

    def _finalize_active(self, *, reason: str, boundary: str) -> dict[str, Any]:
        bridge = self._require_active()
        verdict = bridge.finalize(reason=reason)
        self.total_action_count += bridge.action_count
        self.total_vla_call_count += bridge.vla_call_count
        self.total_vla_native_action_count += bridge.vla_native_action_count
        attempt_root = Path("attempts") / f"attempt-{self.attempt:03d}"
        result = {
            "attempt": self.attempt,
            "boundary": boundary,
            "boundary_reason": reason,
            "official_success": bool(verdict["verdict"]["official_success"]),
            "verdict_ref": (attempt_root / "environment" / verdict["path"]).as_posix(),
            "verdict_sha256": verdict["sha256"],
            "physical_tool_call_count": bridge.action_count,
            "vla_call_count": bridge.vla_call_count,
            "vla_native_action_count": bridge.vla_native_action_count,
            "saved_observation_count": len(bridge.observations),
        }
        self.attempt_results.append(result)
        if result["official_success"]:
            self.successful_attempt = self.attempt
        self._event("attempt_closed", result)
        bridge.close()
        self.active = None
        return result

    def episode_reset(self, *, reason: str) -> dict[str, Any]:
        if self.attempt >= self.reset_budget:
            raise RuntimeError("bootstrap reset budget exhausted")
        result = self._finalize_active(reason=reason, boundary="agent_reset")
        if result["official_success"]:
            return {
                "attempt": result["attempt"],
                "official_success": True,
                "reset_performed": False,
                "message": "The attempt is officially successful; call finish without another reset.",
            }
        reset = self._start_attempt()
        state = self.view_driver_state(step=0)
        state.update(
            {
                "previous_attempt": result,
                "reset_performed": True,
                "remaining_resets": self.reset_budget - self.attempt,
                "reset": reset,
            }
        )
        return state

    def finalize_active(self, *, reason: str) -> dict[str, Any]:
        if self.active is None:
            if not self.attempt_results:
                raise RuntimeError("bootstrap ended without an attempt")
            return self.attempt_results[-1]
        return self._finalize_active(reason=reason, boundary="planner_finish")

    def close(self) -> None:
        if self.active is not None:
            self.active.close()
            self.active = None

    def view_driver_state(self, step: int | None = None) -> dict[str, Any]:
        return self._require_active().view_driver_state(step)

    def view_camera_meta(self, camera: str = "head_camera") -> dict[str, Any]:
        return self._require_active().view_camera_meta(camera)

    def back_project(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().back_project(**kwargs)

    def move_to(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().move_to(**kwargs)

    def move_pose(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().move_pose(**kwargs)

    def set_gripper(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().set_gripper(**kwargs)

    def release(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().release(**kwargs)

    def vla_act(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_active().vla_act(**kwargs)


__all__ = ["RPentBootstrapVLAController"]

