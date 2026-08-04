"""RPent-owned Bootstrap and frozen-memory evaluation loops for RoboTwin."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from rpent.planner.codex import CodexPlanner
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils.logging import init_output_dir

from robots.robotwin import RobotTwinBootstrapVLAToolkit, RobotTwinVLAToolkit
from robots.robotwin.prompts import (
    SYSTEM_VLA_BOOTSTRAP,
    SYSTEM_VLA_EVALUATION,
    USER_VLA_BOOTSTRAP,
    USER_VLA_EVALUATION,
)

from .contracts import RobotTwinEnvironmentPort
from .controller import RPentBootstrapVLAController
from .memory import compile_harness_vla_memory, verify_harness_vla_memory
from .vla import LingBotClient, LingBotVLAExecutor, RPentVLARoboTwinBridge


BOOTSTRAP_RESULT_SCHEMA = "rpent.robotwin-harness-vla-bootstrap-result.v2"
EVALUATION_RESULT_SCHEMA = "rpent.robotwin-harness-vla-evaluation-result.v2"
EVENT_SCHEMA = "rpent.robotwin-harness-vla-event.v2"
FORBIDDEN_TOOLS = {"pi0_pick", "pi0_doubled", "segment"}
EnvironmentFactory = Callable[[int, int, Path], RobotTwinEnvironmentPort]


@dataclass(frozen=True)
class HarnessVLACampaignSpec:
    """Frozen Harness inputs supplied by an external experiment control plane."""

    campaign_id: str
    plan_hash: str
    job_id: str
    task: str
    task_instruction: str
    build_seed: int
    evaluation_seeds: tuple[int, ...]
    reset_budget: int
    action_chunk_length: int
    max_turns: int
    model_call_timeout_s: int
    model: str
    reasoning_effort: str
    harness_revision: str

    def validate(self) -> None:
        if len(self.plan_hash) != 64 or any(c not in "0123456789abcdef" for c in self.plan_hash):
            raise ValueError("plan_hash must be a lowercase SHA-256")
        if not self.task or not self.task_instruction:
            raise ValueError("task and task_instruction must be non-empty")
        if self.reset_budget < 0:
            raise ValueError("reset_budget must be non-negative")
        if not 1 <= self.action_chunk_length <= 50:
            raise ValueError("action_chunk_length must be in [1,50]")
        if self.max_turns < 1 or self.model_call_timeout_s < 1:
            raise ValueError("planner budgets must be positive")
        if not self.evaluation_seeds:
            raise ValueError("evaluation_seeds must be non-empty")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n")


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _configure_policy_environment(policy_root: Path, codex_bin: Path | None) -> None:
    os.environ["RPENT_REPO_ROOT"] = str(policy_root)
    if codex_bin is not None:
        os.environ["CODEX_BIN"] = str(codex_bin.resolve())


class HarnessVLACampaign:
    """Own the planner session, attempts, Memory derivation, and tool surface."""

    def __init__(
        self,
        *,
        spec: HarnessVLACampaignSpec,
        campaign_root: Path,
        environment_factory: EnvironmentFactory,
        vla_client: LingBotClient,
        codex_bin: Path | None = None,
    ) -> None:
        spec.validate()
        self.spec = spec
        self.campaign_root = campaign_root.resolve()
        self.environment_factory = environment_factory
        self.vla_client = vla_client
        self.codex_bin = codex_bin

    def run_bootstrap(self) -> dict[str, Any]:
        bootstrap_root = self.campaign_root / "bootstrap"
        if bootstrap_root.exists():
            raise RuntimeError(f"refusing to overwrite bootstrap: {bootstrap_root}")
        bootstrap_root.mkdir(parents=True)
        _atomic_json(bootstrap_root / "harness-spec.json", self.spec.__dict__)
        sequence = 0
        trajectory = bootstrap_root / "public-trajectory.jsonl"

        def event(name: str, payload: Mapping[str, Any]) -> None:
            nonlocal sequence
            _append_jsonl(
                trajectory,
                {
                    "schema": EVENT_SCHEMA,
                    "sequence": sequence,
                    "phase": "bootstrap",
                    "event": name,
                    "task": self.spec.task,
                    **dict(payload),
                },
            )
            sequence += 1

        def runtime_factory(attempt: int, output_root: Path) -> RobotTwinEnvironmentPort:
            return self.environment_factory(self.spec.build_seed, attempt, output_root)

        def executor_factory(runtime: RobotTwinEnvironmentPort) -> LingBotVLAExecutor:
            return LingBotVLAExecutor(
                runtime=runtime,
                client=self.vla_client,
                expected_chunk_length=self.spec.action_chunk_length,
            )

        controller = RPentBootstrapVLAController(
            bootstrap_root=bootstrap_root,
            runtime_factory=runtime_factory,
            executor_factory=executor_factory,
            reset_budget=self.spec.reset_budget,
            task_instruction=self.spec.task_instruction,
            event_sink=event,
        )
        planner_result: Any = None
        started = time.time()
        try:
            controller.start()
            toolkit = RobotTwinBootstrapVLAToolkit(bridge=controller)
            tool_specs = toolkit.get_tools_spec()
            tool_names = [str(item["name"]) for item in tool_specs]
            if not {"vla_act", "episode_reset"} <= set(tool_names) or FORBIDDEN_TOOLS & set(tool_names):
                raise RuntimeError("bootstrap toolkit differs from the frozen tool surface")
            _atomic_json(
                bootstrap_root / "tool-manifest.json",
                {
                    "phase": "bootstrap",
                    "tools": tool_specs,
                    "tool_names": tool_names,
                    "vla_server_metadata": dict(self.vla_client.get_server_metadata()),
                },
            )
            policy_root = bootstrap_root / "policy-workspace"
            policy_root.mkdir()
            init_output_dir(policy_root)
            user_prompt = USER_VLA_BOOTSTRAP.replace(
                "{{task_instruction}}", self.spec.task_instruction
            )
            (policy_root / "AGENTS.md").write_text(
                SYSTEM_VLA_BOOTSTRAP + "\n", encoding="utf-8"
            )
            (policy_root / "task.md").write_text(user_prompt + "\n", encoding="utf-8")
            _configure_policy_environment(policy_root, self.codex_bin)
            planner = CodexPlanner(
                output_dir=str(policy_root),
                dashboard_events=NullDashboardEventSink(),
                repo_root=policy_root,
                timeout_s=self.spec.model_call_timeout_s,
                output_path=bootstrap_root / "codex.txt",
                model=self.spec.model,
                reasoning_effort=self.spec.reasoning_effort,
            )
            event("planner_started", {"attempt": 0})
            planner_result = planner.solve(
                system_prompt=SYSTEM_VLA_BOOTSTRAP,
                user_message=user_prompt,
                toolkit=toolkit,
                max_turns=self.spec.max_turns,
            )
            event(
                "planner_finished",
                {
                    "attempt": controller.attempt,
                    "error": planner_result.error,
                    "finish_result": planner_result.finish_result,
                    "stats": planner_result.stats,
                },
            )
            reason = "bootstrap planner completed"
            if planner_result.error:
                reason = f"bootstrap planner error: {planner_result.error}"[:500]
            elif planner_result.finish_result:
                reason = f"bootstrap finish: {planner_result.finish_result.get('status', 'unknown')}"[:500]
            controller.finalize_active(reason=reason)
        except Exception as exc:
            event(
                "bootstrap_error",
                {
                    "attempt": controller.attempt,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
            )
            if controller.active is not None:
                try:
                    controller.finalize_active(
                        reason=f"bootstrap exception: {type(exc).__name__}"
                    )
                except Exception as finalize_exc:
                    event(
                        "verdict_unavailable",
                        {
                            "attempt": controller.attempt,
                            "error_type": type(finalize_exc).__name__,
                            "message": str(finalize_exc),
                        },
                    )
            raise
        finally:
            controller.close()

        result = {
            "schema": BOOTSTRAP_RESULT_SCHEMA,
            "status": (
                "memory_ready"
                if controller.successful_attempt is not None
                else "no_verified_success"
            ),
            "job_id": self.spec.job_id,
            "actual_seed": self.spec.build_seed,
            "attempts": controller.attempt_results,
            "successful_attempt": controller.successful_attempt,
            "model": self.spec.model,
            "reasoning_effort": self.spec.reasoning_effort,
            "harness_revision": self.spec.harness_revision,
            "physical_tool_call_count": controller.total_action_count,
            "vla_call_count": controller.total_vla_call_count,
            "vla_native_action_count": controller.total_vla_native_action_count,
            "planner_finish": planner_result.finish_result if planner_result else None,
            "planner_error": planner_result.error if planner_result else None,
            "planner_stats": planner_result.stats if planner_result else {},
            "elapsed_s": round(time.time() - started, 3),
        }
        _atomic_json(bootstrap_root / "result.json", result)
        if controller.successful_attempt is not None:
            manifest = compile_harness_vla_memory(
                bootstrap_root=bootstrap_root,
                memory_root=self.campaign_root / "memory",
                task=self.spec.task,
                campaign_id=self.spec.campaign_id,
                source_plan_hash=self.spec.plan_hash,
                successful_attempt=controller.successful_attempt,
                attempt_results=controller.attempt_results,
            )
            result["memory_manifest_sha256"] = manifest["manifest_sha256"]
            _atomic_json(bootstrap_root / "result.json", result)
        return result

    def run_evaluation(self, evaluation_index: int) -> dict[str, Any]:
        memory_root = self.campaign_root / "memory"
        memory_check = verify_harness_vla_memory(memory_root)
        if memory_check["status"] != "valid":
            raise RuntimeError(f"evaluation Memory is invalid: {memory_check['errors']}")
        if evaluation_index < 0 or evaluation_index >= len(self.spec.evaluation_seeds):
            raise ValueError("evaluation index is outside the frozen query schedule")
        evaluation_root = (
            self.campaign_root / "evaluations" / f"evaluation-{evaluation_index:03d}"
        )
        if evaluation_root.exists():
            raise RuntimeError(f"refusing to overwrite evaluation: {evaluation_root}")
        evaluation_root.mkdir(parents=True)
        sequence = 0
        trajectory = evaluation_root / "public-trajectory.jsonl"

        def event(name: str, payload: Mapping[str, Any]) -> None:
            nonlocal sequence
            _append_jsonl(
                trajectory,
                {
                    "schema": EVENT_SCHEMA,
                    "sequence": sequence,
                    "phase": "evaluation",
                    "evaluation_index": evaluation_index,
                    "event": name,
                    "task": self.spec.task,
                    **dict(payload),
                },
            )
            sequence += 1

        policy_root = evaluation_root / "policy-workspace"
        policy_root.mkdir()
        policy_memory = policy_root / "memory"
        shutil.copytree(memory_root, policy_memory)
        for path in policy_memory.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        memory_before = {
            path.relative_to(policy_memory).as_posix(): _file_hash(path)
            for path in sorted(policy_memory.rglob("*"))
            if path.is_file()
        }
        seed = int(self.spec.evaluation_seeds[evaluation_index])
        runtime = self.environment_factory(seed, evaluation_index, evaluation_root / "environment")
        bridge = RPentVLARoboTwinBridge(
            runtime=runtime,
            policy_root=policy_root,
            task_instruction=self.spec.task_instruction,
            event_sink=event,
            vla_executor=LingBotVLAExecutor(
                runtime=runtime,
                client=self.vla_client,
                expected_chunk_length=self.spec.action_chunk_length,
            ),
        )
        planner_result: Any = None
        verdict: dict[str, Any] | None = None
        started = time.time()
        try:
            bridge.start()
            toolkit = RobotTwinVLAToolkit(bridge=bridge)
            tool_specs = toolkit.get_tools_spec()
            tool_names = [str(item["name"]) for item in tool_specs]
            if "vla_act" not in tool_names or "episode_reset" in tool_names or FORBIDDEN_TOOLS & set(tool_names):
                raise RuntimeError("evaluation toolkit differs from the frozen no-reset surface")
            _atomic_json(
                evaluation_root / "tool-manifest.json",
                {"phase": "evaluation", "tools": tool_specs, "tool_names": tool_names},
            )
            init_output_dir(policy_root)
            task_trace = policy_memory / f"{self.spec.task}_s0.jsonl"
            user_prompt = (
                USER_VLA_EVALUATION.replace(
                    "{{task_instruction}}", self.spec.task_instruction
                )
                .replace("{{task_memory_path}}", str(task_trace))
                .replace(
                    "{{task_memory_manifest_path}}", str(policy_memory / "manifest.json")
                )
            )
            (policy_root / "AGENTS.md").write_text(
                SYSTEM_VLA_EVALUATION + "\n", encoding="utf-8"
            )
            (policy_root / "task.md").write_text(user_prompt + "\n", encoding="utf-8")
            _configure_policy_environment(policy_root, self.codex_bin)
            planner = CodexPlanner(
                output_dir=str(policy_root),
                dashboard_events=NullDashboardEventSink(),
                repo_root=policy_root,
                timeout_s=self.spec.model_call_timeout_s,
                output_path=evaluation_root / "codex.txt",
                model=self.spec.model,
                reasoning_effort=self.spec.reasoning_effort,
            )
            event(
                "planner_started",
                {
                    "memory_manifest_sha256": memory_check["manifest"][
                        "manifest_sha256"
                    ]
                },
            )
            planner_result = planner.solve(
                system_prompt=SYSTEM_VLA_EVALUATION,
                user_message=user_prompt,
                toolkit=toolkit,
                max_turns=self.spec.max_turns,
            )
            event(
                "planner_finished",
                {
                    "error": planner_result.error,
                    "finish_result": planner_result.finish_result,
                    "stats": planner_result.stats,
                },
            )
            reason = "evaluation planner completed"
            if planner_result.error:
                reason = f"evaluation planner error: {planner_result.error}"[:500]
            elif planner_result.finish_result:
                reason = f"evaluation finish: {planner_result.finish_result.get('status', 'unknown')}"[:500]
            verdict = bridge.finalize(reason=reason)
        except Exception as exc:
            event(
                "evaluation_error",
                {"error_type": type(exc).__name__, "message": str(exc)},
            )
            if bridge.started and not bridge.finalized:
                try:
                    verdict = bridge.finalize(
                        reason=f"evaluation exception: {type(exc).__name__}"
                    )
                except Exception as finalize_exc:
                    event(
                        "verdict_unavailable",
                        {
                            "error_type": type(finalize_exc).__name__,
                            "message": str(finalize_exc),
                        },
                    )
            raise
        finally:
            bridge.close()
        if verdict is None:
            raise RuntimeError("evaluation ended without official verdict")
        memory_after = {
            path.relative_to(policy_memory).as_posix(): _file_hash(path)
            for path in sorted(policy_memory.rglob("*"))
            if path.is_file()
        }
        if memory_after != memory_before:
            raise RuntimeError("policy modified frozen Task Memory")
        result = {
            "schema": EVALUATION_RESULT_SCHEMA,
            "job_id": self.spec.job_id,
            "evaluation_index": evaluation_index,
            "actual_seed": seed,
            "official_success": bool(verdict["verdict"]["official_success"]),
            "verdict_ref": f"environment/{verdict['path']}",
            "verdict_sha256": verdict["sha256"],
            "memory_manifest_sha256": memory_check["manifest"]["manifest_sha256"],
            "memory_read_only_unchanged": True,
            "reset_tool_available": False,
            "physical_tool_call_count": bridge.action_count,
            "vla_call_count": bridge.vla_call_count,
            "vla_native_action_count": bridge.vla_native_action_count,
            "saved_observation_count": len(bridge.observations),
            "planner_finish": planner_result.finish_result if planner_result else None,
            "planner_error": planner_result.error if planner_result else None,
            "planner_stats": planner_result.stats if planner_result else {},
            "elapsed_s": round(time.time() - started, 3),
        }
        _atomic_json(evaluation_root / "result.json", result)
        return result


__all__ = [
    "BOOTSTRAP_RESULT_SCHEMA",
    "EVALUATION_RESULT_SCHEMA",
    "HarnessVLACampaign",
    "HarnessVLACampaignSpec",
]
