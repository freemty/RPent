# Copyright 2026 RPent Contributors

"""Execute the Exp00C bootstrap-memory-evaluation campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from experiments.libero.exp00b import (
    _defaults,
    _runtime_env,
    preflight,
)
from experiments.libero.exp00c import (
    EVALUATION_SEEDS,
    MAX_BOOTSTRAP_ATTEMPTS,
    MAX_EPISODE_STEPS,
    PROTOCOL_SCHEMA,
    REFERENCE_SEED,
    SUITE,
    TASKS,
    protocol_manifest,
)

CAMPAIGN_SCHEMA = "rpent.exp00c-campaign.v1"
BOOTSTRAP_RESULT_SCHEMA = "rpent.exp00c-bootstrap-result.v1"
EVALUATION_RESULT_SCHEMA = "rpent.exp00c-evaluation-result.v1"

RESET_SPEC = {
    "name": "episode_reset",
    "description": (
        "Archive the current failed seed-0 attempt and reset the exact same "
        "reference instance. Use only after a recoverable or unrecoverable "
        "failure. At most four resets are available."
    ),
    "input_schema": {"type": "object", "properties": {}},
}


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _memory_names(task: int) -> tuple[str, str]:
    stem = f"task-{task:02d}_s0"
    return f"{stem}.json", f"{stem}.jsonl"


def _read_states_verdict(output_dir: Path) -> dict[str, Any]:
    states_path = output_dir / "states.json"
    if not states_path.is_file():
        return {
            "verdict": "runtime_error",
            "official_success": False,
            "episode_truncated": False,
            "state_count": 0,
        }
    states = json.loads(states_path.read_text(encoding="utf-8"))
    success = any(bool(row.get("libero_terminated")) for row in states if row)
    truncated = any(bool(row.get("episode_truncated")) for row in states if row)
    return {
        "verdict": (
            "official_success"
            if success
            else "official_failure"
            if truncated
            else "incomplete"
        ),
        "official_success": success,
        "episode_truncated": truncated,
        "state_count": len(states),
    }


class BootstrapLiberoToolkit:
    """Wrap ``LiberoToolkit`` with attempt-aware same-seed reset semantics."""

    def __init__(self, *, primitives_kwargs: dict[str, Any], live_root: Path) -> None:
        from robots.libero.toolkit import LiberoToolkit
        from rpent.dashboard.events import NullDashboardEventSink

        self.live_root = live_root
        self.attempts_root = live_root.parent / "attempts"
        self.attempts_root.mkdir(parents=True, exist_ok=True)
        self.attempt = 1
        self.attempt_results: list[dict[str, Any]] = []
        self._archived = False
        self._inner = LiberoToolkit(
            primitives_kwargs=primitives_kwargs,
            dashboard_events=NullDashboardEventSink(),
            video_path=None,
            save_action_videos=True,
        )
        self._inner.add_tool("episode_reset", RESET_SPEC, self._reset)

    def get_tools_spec(self) -> list[dict[str, Any]]:
        return self._inner.get_tools_spec()

    def execute_tool(self, name: str, input_dict: dict[str, Any]):
        return self._inner.execute_tool(name, input_dict)

    def _archive_attempt(self) -> dict[str, Any]:
        if self._archived:
            return self.attempt_results[-1]
        from robots.libero import tools as libero_tools

        attempt_root = self.attempts_root / f"attempt-{self.attempt:02d}"
        attempt_root.mkdir(parents=True, exist_ok=False)
        video_path = self.live_root / "episode.mp4"
        self._inner._primitives.stop_recording_and_save(str(video_path))
        recipe_name = f"goal_task_t{self.attempt:02d}_s0"
        libero_tools.write_recipe_from_states(str(self.live_root), recipe_name)
        verdict = _read_states_verdict(self.live_root)
        for child in tuple(self.live_root.iterdir()):
            if child.name == "run.log":
                continue
            shutil.move(str(child), attempt_root / child.name)
        result = {
            "attempt": self.attempt,
            "path": str(attempt_root),
            **verdict,
        }
        self.attempt_results.append(result)
        _json_write(attempt_root / "attempt-result.json", result)
        self._archived = True
        return result

    def _reset(self) -> dict[str, Any]:
        from robots.libero import tools as libero_tools

        result = self._archive_attempt()
        if result["official_success"]:
            return {
                "_finish": True,
                "status": "success",
                "error": "reset refused after official success",
                "attempt": self.attempt,
            }
        if self.attempt >= MAX_BOOTSTRAP_ATTEMPTS:
            return {
                "_finish": True,
                "status": "attempt_budget_exhausted",
                "attempts": self.attempt,
            }
        self.attempt += 1
        self._archived = False
        self._inner._next_step = 0
        self._inner._primitives.reset()
        self._inner._primitives.start_recording()
        libero_tools.dump_state(
            self._inner._primitives,
            str(self.live_root),
            step_idx=0,
            log=None,
        )
        state = libero_tools.view_driver_state(0)
        state["bootstrap_attempt"] = self.attempt
        state["remaining_resets"] = MAX_BOOTSTRAP_ATTEMPTS - self.attempt
        return state

    def close(self) -> None:
        if not self._archived:
            self._archive_attempt()


def _planner_prompts(
    *,
    task: int,
    instruction: str,
    seed: int,
    output_dir: Path,
    phase: str,
    policy_memory: Path,
) -> tuple[str, str]:
    from robots.libero.prompts import system as libero_system

    runtime = libero_system.RUNTIME.replace("{{output_dir}}", str(output_dir))
    shared_system = f"""
# ROLE

You are the perception-isolated Harness VLA planner for LIBERO-Pro. The trusted
simulator exposes no object coordinates. Use current RGB-D evidence through
view_driver_state, segment, and back_project; never inspect BDDL, benchmark
source, evaluator files, hidden state, or object-pose oracles. The live
`task_language` is authoritative. Only `libero_terminated=true` is task success.

# EXECUTION RULES

- Inspect the initial high-resolution agentview before motion. Identify every
  target and destination semantically, then localize them from current images.
- Use Pi0.5 for grasp/contact skills and analytic primitives for controlled
  carry, alignment, release, and recovery. `gripper=+1` closes/holds and `-1`
  opens. Always pass `gripper=+1` while carrying.
- Inspect the state and images returned after every primitive. Re-localize after
  objects or fixtures move. Never replay a coordinate from another attempt.
- Split long xy motion into waypoints below 0.30 m. Never teleport or warp.
- For cabinet-front low reaches, prefer move_pose so position and orientation
  change together. If move_to reports `stalled=true`, do not repeat the same
  command; re-localize and switch to move_pose with an explicit target pitch.
- Write required artifacts before calling finish.

# RUNTIME

{runtime}

# LOCALIZATION

{libero_system.LOCALIZATION}

# TWO-CAMERA PERCEPTION

{libero_system.PERCEPTION_ALGORITHM}

# CONTROL PARAMETERS

{libero_system.KEY_HYPERPARAMETERS}

# OUTPUT DISCIPLINE

{libero_system.OUTPUT_DISCIPLINE}
"""
    user_prompt = f"""
# CELL

- suite: {SUITE}
- task: {task}
- seed: {seed}
- task description: {instruction}
- output directory: {output_dir}

Begin with view_driver_state(step=0), inspect its high-resolution images, build
a compact localization table, then execute the task with structured tools.
"""
    audit_name, trace_name = _memory_names(task)
    if phase == "bootstrap":
        contract = f"""

# EXP00C BOOTSTRAP CONTRACT

This is unscored Bootstrap on the fixed seed-0 reference instance for:
{instruction}

You own one continuous session with at most five attempts. After a failed
attempt, call episode_reset; it reloads the exact same seed. Diagnose outcomes
after every primitive. Preserve useful failure evidence in your reasoning.

Only after `libero_terminated=true`, write these portable Memory artifacts:
- {policy_memory / audit_name}: semantic strategy, recovery and failure audit JSON
- {policy_memory / trace_name}: one JSON object per line describing a symbolic
  perception/query/action skeleton
- {policy_memory / "global-memory.json"}: task-independent rules supported by
  Bootstrap evidence

Never put literal pixels, xyz positions, poses, quaternions, or seed-specific
object locations in portable Memory. Evaluation must re-localize everything.
Do not call finish after an ordinary failure while reset budget remains.
"""
    else:
        contract = f"""

# EXP00C FRESH-SESSION EVALUATION CONTRACT

Execute exactly one held-out rollout for: {instruction}
Read frozen Task Memory from {policy_memory / trace_name}, its audit from
{policy_memory / audit_name}, and cross-task rules from
{policy_memory / "global-memory.json"}. Re-ground all geometry from current
RGB-D. Never reuse literal coordinates. Reset is unavailable. Do not modify
Memory. Only `libero_terminated=true` counts as success.
"""
    return shared_system + contract, user_prompt + contract


def _runtime_namespace(args: argparse.Namespace, *, task: int, seed: int):
    return argparse.Namespace(
        suite=SUITE,
        task=task,
        seed=seed,
        max_episode_steps=MAX_EPISODE_STEPS,
        libero_type="pro",
        env_endpoint=None,
        vla_endpoint=args.vla_endpoint,
        sam3_endpoint=args.sam3_endpoint,
        cuda_device=args.gpu,
        service_python=str(args.runtime_python),
    )


def _prepare_policy_root(
    root: Path, *, source_memory: Path | None = None, read_only: bool = False
) -> Path:
    policy_root = root / "policy-workspace"
    policy_memory = policy_root / "resources" / "libero" / "memory"
    policy_memory.mkdir(parents=True, exist_ok=False)
    if source_memory is not None and source_memory.is_dir():
        for source in source_memory.iterdir():
            if source.is_file():
                shutil.copy2(source, policy_memory / source.name)
    if read_only:
        for path in policy_memory.iterdir():
            path.chmod(0o444)
        policy_memory.chmod(0o555)
    return policy_root


def _planner_identity(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "backend": args.planner,
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort,
        "reasoning_extra_body": args.reasoning_extra_body,
        "max_tokens": args.max_tokens,
        "images_enabled": not args.no_images,
    }


def _build_campaign_planner(
    args: argparse.Namespace,
    *,
    live_root: Path,
    policy_root: Path,
    output_path: Path,
    recipe_tag: str,
    dashboard_events: Any,
):
    if args.planner == "codex":
        from rpent.planner.codex import CodexPlanner

        return CodexPlanner(
            output_dir=str(live_root),
            dashboard_events=dashboard_events,
            repo_root=policy_root,
            timeout_s=args.planner_timeout_s,
            output_path=output_path,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )

    from rpent.planner.base import build_planner

    return build_planner(
        "api",
        output_dir=live_root,
        recipe_tag=recipe_tag,
        env_name="libero",
        base_url=args.base_url,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        reasoning_extra_body=args.reasoning_extra_body,
        max_tokens=args.max_tokens,
        planner_timeout_s=args.planner_timeout_s,
        dashboard_events=dashboard_events,
        no_images=args.no_images,
    )


def run_bootstrap_one(args: argparse.Namespace) -> dict[str, Any]:
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.utils.logging import init_output_dir

    task_spec = next(item for item in TASKS if item.task == args.task)
    root = args.run_root
    root.mkdir(parents=True, exist_ok=False)
    live_root = root / "live"
    init_output_dir(live_root)
    policy_root = _prepare_policy_root(root, source_memory=args.memory_root)
    policy_memory = policy_root / "resources" / "libero" / "memory"
    env_spec = __import__("robots.libero", fromlist=["get_env_spec"]).get_env_spec()
    daemons, primitives_kwargs = env_spec.init_runtime(
        _runtime_namespace(args, task=args.task, seed=REFERENCE_SEED),
        live_root,
        NullDashboardEventSink(),
    )
    toolkit = BootstrapLiberoToolkit(
        primitives_kwargs=primitives_kwargs,
        live_root=live_root,
    )
    old_repo_root = os.environ.get("RPENT_REPO_ROOT")
    os.environ["RPENT_REPO_ROOT"] = str(policy_root)
    system_prompt, user_prompt = _planner_prompts(
        task=args.task,
        instruction=task_spec.instruction,
        seed=REFERENCE_SEED,
        output_dir=live_root,
        phase="bootstrap",
        policy_memory=policy_memory,
    )
    (policy_root / "AGENTS.md").write_text(system_prompt + "\n", encoding="utf-8")
    started = time.monotonic()
    planner_result = None
    try:
        planner = _build_campaign_planner(
            args,
            live_root=live_root,
            policy_root=policy_root,
            output_path=root / f"{args.planner}.txt",
            recipe_tag=f"{args.experiment_id}-bootstrap-task-{args.task:02d}",
            dashboard_events=NullDashboardEventSink(),
        )
        planner_result = planner.solve(
            system_prompt=system_prompt,
            user_message=user_prompt,
            toolkit=toolkit,
            max_turns=args.max_turns,
        )
    finally:
        toolkit.close()
        for daemon in reversed(daemons):
            daemon.stop()
        if old_repo_root is None:
            os.environ.pop("RPENT_REPO_ROOT", None)
        else:
            os.environ["RPENT_REPO_ROOT"] = old_repo_root
    successful = next(
        (row for row in toolkit.attempt_results if row["official_success"]), None
    )
    audit_name, trace_name = _memory_names(args.task)
    required = [policy_memory / audit_name, policy_memory / trace_name]
    memory_ready = successful is not None and all(path.is_file() for path in required)
    result = {
        "schema": BOOTSTRAP_RESULT_SCHEMA,
        "experiment_id": args.experiment_id,
        "planner": _planner_identity(args),
        "task": args.task,
        "seed": REFERENCE_SEED,
        "attempts": toolkit.attempt_results,
        "successful_attempt": successful["attempt"] if successful else None,
        "memory_ready": memory_ready,
        "planner_error": planner_result.error
        if planner_result
        else "planner unavailable",
        "planner_finish": planner_result.finish_result if planner_result else None,
        "planner_stats": planner_result.stats if planner_result else {},
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    _json_write(root / "bootstrap-result.json", result)
    return result


def run_evaluation_one(args: argparse.Namespace) -> dict[str, Any]:
    from robots.libero.toolkit import LiberoToolkit
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.utils.logging import init_output_dir

    task_spec = next(item for item in TASKS if item.task == args.task)
    root = args.run_root
    root.mkdir(parents=True, exist_ok=False)
    live_root = root / "live"
    init_output_dir(live_root)
    policy_root = _prepare_policy_root(
        root, source_memory=args.memory_root, read_only=True
    )
    policy_memory = policy_root / "resources" / "libero" / "memory"
    memory_before = {
        path.name: _file_sha256(path)
        for path in policy_memory.iterdir()
        if path.is_file()
    }
    env_spec = __import__("robots.libero", fromlist=["get_env_spec"]).get_env_spec()
    daemons, primitives_kwargs = env_spec.init_runtime(
        _runtime_namespace(args, task=args.task, seed=args.seed),
        live_root,
        NullDashboardEventSink(),
    )
    toolkit = LiberoToolkit(
        primitives_kwargs=primitives_kwargs,
        dashboard_events=NullDashboardEventSink(),
        video_path=str(live_root / "episode.mp4"),
        save_action_videos=True,
    )
    old_repo_root = os.environ.get("RPENT_REPO_ROOT")
    os.environ["RPENT_REPO_ROOT"] = str(policy_root)
    system_prompt, user_prompt = _planner_prompts(
        task=args.task,
        instruction=task_spec.instruction,
        seed=args.seed,
        output_dir=live_root,
        phase="evaluation",
        policy_memory=policy_memory,
    )
    (policy_root / "AGENTS.md").write_text(system_prompt + "\n", encoding="utf-8")
    started = time.monotonic()
    planner_result = None
    try:
        planner = _build_campaign_planner(
            args,
            live_root=live_root,
            policy_root=policy_root,
            output_path=root / f"{args.planner}.txt",
            recipe_tag=(
                f"{args.experiment_id}-evaluation-task-{args.task:02d}-"
                f"seed-{args.seed:02d}"
            ),
            dashboard_events=NullDashboardEventSink(),
        )
        planner_result = planner.solve(
            system_prompt=system_prompt,
            user_message=user_prompt,
            toolkit=toolkit,
            max_turns=args.max_turns,
        )
    finally:
        toolkit.write_recipe(f"goal_task_t{args.task}_s{args.seed}")
        toolkit.close()
        for daemon in reversed(daemons):
            daemon.stop()
        if old_repo_root is None:
            os.environ.pop("RPENT_REPO_ROOT", None)
        else:
            os.environ["RPENT_REPO_ROOT"] = old_repo_root
    memory_after = {
        path.name: _file_sha256(path)
        for path in policy_memory.iterdir()
        if path.is_file()
    }
    if memory_after != memory_before:
        raise RuntimeError("fresh evaluation modified frozen memory")
    result = {
        "schema": EVALUATION_RESULT_SCHEMA,
        "experiment_id": args.experiment_id,
        "planner": _planner_identity(args),
        "task": args.task,
        "seed": args.seed,
        "memory_read_only_unchanged": True,
        **_read_states_verdict(live_root),
        "planner_error": planner_result.error
        if planner_result
        else "planner unavailable",
        "planner_finish": planner_result.finish_result if planner_result else None,
        "planner_stats": planner_result.stats if planner_result else {},
        "elapsed_s": round(time.monotonic() - started, 1),
    }
    _json_write(root / "evaluation-result.json", result)
    return result


def _child_command(
    args: argparse.Namespace,
    command: str,
    *,
    task: int,
    run_root: Path,
    seed: int | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "experiments.libero.exp00c_runtime",
        command,
        "--task",
        str(task),
        "--run-root",
        str(run_root),
        "--memory-root",
        str(args.output_root / "memory"),
        "--runtime-python",
        str(args.runtime_python),
        "--vla-endpoint",
        args.vla_endpoint,
        "--sam3-endpoint",
        args.sam3_endpoint,
        "--gpu",
        str(args.gpu),
        "--experiment-id",
        args.experiment_id,
        "--planner",
        args.planner,
        "--reasoning-effort",
        args.reasoning_effort,
        "--max-tokens",
        str(args.max_tokens),
        "--max-turns",
        str(args.max_turns),
        "--planner-timeout-s",
        str(args.planner_timeout_s),
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])
    if args.model:
        cmd.extend(["--model", args.model])
    if args.base_url:
        cmd.extend(["--base-url", args.base_url])
    if args.reasoning_extra_body:
        cmd.append("--reasoning-extra-body")
    if args.no_images:
        cmd.append("--no-images")
    return cmd


def _copy_bootstrap_memory(task: int, run_root: Path, memory_root: Path) -> None:
    policy_memory = run_root / "policy-workspace" / "resources" / "libero" / "memory"
    audit_name, trace_name = _memory_names(task)
    for name in (audit_name, trace_name, "global-memory.json"):
        source = policy_memory / name
        if source.is_file():
            shutil.copy2(source, memory_root / name)


def _freeze_memory(
    memory_root: Path, bootstrap_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    files = {
        path.name: {"sha256": _file_sha256(path), "bytes": path.stat().st_size}
        for path in sorted(memory_root.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {
        "schema": "rpent.exp00c-memory-manifest.v1",
        "protocol_schema": PROTOCOL_SCHEMA,
        "files": files,
        "bootstrap": bootstrap_rows,
    }
    _json_write(memory_root / "manifest.json", manifest)
    return manifest


def _all_task_memory_ready(memory_root: Path) -> bool:
    if not (memory_root / "global-memory.json").is_file():
        return False
    return all(
        all((memory_root / name).is_file() for name in _memory_names(task.task))
        for task in TASKS
    )


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.http_rpc import HttpRpcClient
    from rpent.utils.rpc import wait_for_ready

    if args.output_root.exists():
        raise FileExistsError(f"refusing to overwrite campaign: {args.output_root}")
    report = preflight(args, hash_checkpoint=args.hash_checkpoint)
    if report["status"] != "passed":
        raise RuntimeError(f"{args.experiment_id} preflight failed")
    args.output_root.mkdir(parents=True)
    _json_write(
        args.output_root / "protocol.json",
        {
            **protocol_manifest(),
            "experiment_id": args.experiment_id,
            "planner": _planner_identity(args),
        },
    )
    memory_root = args.output_root / "memory"
    memory_root.mkdir()
    if args.initial_memory_root is not None:
        if not args.initial_memory_root.is_dir():
            raise FileNotFoundError(
                f"initial memory root not found: {args.initial_memory_root}"
            )
        for source in args.initial_memory_root.iterdir():
            if source.is_file() and source.name != "manifest.json":
                shutil.copy2(source, memory_root / source.name)
    selected_ids = set(args.tasks) if args.tasks else {task.task for task in TASKS}
    selected_tasks = tuple(task for task in TASKS if task.task in selected_ids)
    if not selected_tasks or len(selected_tasks) != len(selected_ids):
        raise ValueError("--tasks must be a non-empty subset of the frozen tasks")
    host = "127.0.0.1"
    vla_port, sam_port = pick_free_port(), pick_free_port()
    args.vla_endpoint = f"http://{host}:{vla_port}"
    args.sam3_endpoint = f"http://{host}:{sam_port}"
    env = _runtime_env(args)
    env.update(
        {
            "HF_ENDPOINT": "https://hf-mirror.com",
            "HF_HUB_OFFLINE": "1",
            "SAM3_CHECKPOINT_PATH": str(args.sam_checkpoint),
            "OPENPI_DATA_HOME": str(args.openpi_data_home),
        }
    )
    repo_root = Path(__file__).resolve().parents[2]
    services = [
        ProcessDaemon(
            name="exp00c_vla_server",
            cmd=[
                str(args.runtime_python),
                str(repo_root / "robots/libero/vla_server.py"),
                "--transport",
                "http",
                "--host",
                host,
                "--port",
                str(vla_port),
                "--cuda-device",
                str(args.gpu),
            ],
            env=env,
            log_path=str(args.output_root / "vla_server.log"),
        ),
        ProcessDaemon(
            name="exp00c_sam3_server",
            cmd=[
                str(args.runtime_python),
                str(repo_root / "robots/libero/sam3_server.py"),
                "--transport",
                "http",
                "--host",
                host,
                "--port",
                str(sam_port),
                "--cuda-device",
                str(args.gpu),
            ],
            env=env,
            log_path=str(args.output_root / "sam3_server.log"),
        ),
    ]
    bootstrap_rows: list[dict[str, Any]] = []
    evaluation_rows: list[dict[str, Any]] = []
    try:
        for service in services:
            service.start()
        wait_for_ready(HttpRpcClient(args.vla_endpoint), daemon=services[0])
        wait_for_ready(HttpRpcClient(args.sam3_endpoint), daemon=services[1])
        for task_spec in selected_tasks:
            run_root = args.output_root / "bootstrap" / f"task-{task_spec.task:02d}"
            command = _child_command(
                args, "_bootstrap-one", task=task_spec.task, run_root=run_root
            )
            result = subprocess.run(
                command,
                env=env,
                check=False,
                timeout=args.bootstrap_timeout_s,
            )
            result_path = run_root / "bootstrap-result.json"
            row = (
                json.loads(result_path.read_text(encoding="utf-8"))
                if result_path.is_file()
                else {"task": task_spec.task, "memory_ready": False}
            )
            row["returncode"] = result.returncode
            bootstrap_rows.append(row)
            if row.get("memory_ready"):
                _copy_bootstrap_memory(task_spec.task, run_root, memory_root)
            _json_write(
                args.output_root / "campaign-progress.json",
                {"bootstrap": bootstrap_rows, "evaluations": evaluation_rows},
            )
        memory_manifest = _freeze_memory(memory_root, bootstrap_rows)
        all_memory_ready = _all_task_memory_ready(memory_root)
        if all_memory_ready and not args.bootstrap_only:
            for task_spec in TASKS:
                for seed in EVALUATION_SEEDS:
                    run_root = (
                        args.output_root
                        / "evaluations"
                        / f"task-{task_spec.task:02d}-seed-{seed:02d}"
                    )
                    command = _child_command(
                        args,
                        "_evaluate-one",
                        task=task_spec.task,
                        seed=seed,
                        run_root=run_root,
                    )
                    result = subprocess.run(
                        command,
                        env=env,
                        check=False,
                        timeout=args.evaluation_timeout_s,
                    )
                    result_path = run_root / "evaluation-result.json"
                    row = (
                        json.loads(result_path.read_text(encoding="utf-8"))
                        if result_path.is_file()
                        else {"task": task_spec.task, "seed": seed}
                    )
                    row["returncode"] = result.returncode
                    evaluation_rows.append(row)
                    _json_write(
                        args.output_root / "campaign-progress.json",
                        {
                            "bootstrap": bootstrap_rows,
                            "evaluations": evaluation_rows,
                        },
                    )
    finally:
        for service in reversed(services):
            service.stop()
    payload = {
        "schema": CAMPAIGN_SCHEMA,
        "experiment_id": args.experiment_id,
        "planner": _planner_identity(args),
        "status": (
            "completed"
            if len(evaluation_rows) == len(TASKS) * len(EVALUATION_SEEDS)
            else "bootstrap_completed"
            if args.bootstrap_only and len(bootstrap_rows) == len(selected_tasks)
            else "bootstrap_incomplete"
        ),
        "selected_tasks": [task.task for task in selected_tasks],
        "all_task_memory_ready": _all_task_memory_ready(memory_root),
        "initial_memory_root": (
            str(args.initial_memory_root) if args.initial_memory_root else None
        ),
        "bootstrap": bootstrap_rows,
        "memory_manifest": memory_manifest,
        "evaluations": evaluation_rows,
    }
    _json_write(args.output_root / "campaign-result.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    defaults = _defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("run-campaign", "_bootstrap-one", "_evaluate-one")
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--initial-memory-root", type=Path)
    parser.add_argument(
        "--tasks", type=int, nargs="+", choices=[task.task for task in TASKS]
    )
    parser.add_argument("--bootstrap-only", action="store_true")
    parser.add_argument("--experiment-id", default="exp00c")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--memory-root", type=Path)
    parser.add_argument("--task", type=int, choices=[task.task for task in TASKS])
    parser.add_argument("--seed", type=int, choices=EVALUATION_SEEDS)
    parser.add_argument(
        "--runtime-python", type=Path, default=defaults["runtime_python"]
    )
    parser.add_argument(
        "--libero-pro-root", type=Path, default=defaults["libero_pro_root"]
    )
    parser.add_argument("--rlinf-root", type=Path, default=defaults["rlinf_root"])
    parser.add_argument("--data-root", type=Path, default=defaults["data_root"])
    parser.add_argument("--checkpoint", type=Path, default=defaults["checkpoint"])
    parser.add_argument("--libero-config", type=Path, default=defaults["libero_config"])
    parser.add_argument(
        "--sam-checkpoint", type=Path, default=defaults["sam_checkpoint"]
    )
    parser.add_argument(
        "--openpi-data-home", type=Path, default=defaults["openpi_data_home"]
    )
    parser.add_argument("--vla-endpoint")
    parser.add_argument("--sam3-endpoint")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--planner", choices=("api", "codex"), default="codex")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument(
        "--reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default="medium",
    )
    parser.add_argument("--reasoning-extra-body", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--planner-timeout-s", type=int, default=1800)
    parser.add_argument("--bootstrap-timeout-s", type=int, default=7200)
    parser.add_argument("--evaluation-timeout-s", type=int, default=2400)
    parser.add_argument("--hash-checkpoint", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "run-campaign":
        if args.output_root is None:
            raise SystemExit("run-campaign requires --output-root")
        payload = run_campaign(args)
    elif args.command == "_bootstrap-one":
        if args.run_root is None or args.memory_root is None or args.task is None:
            raise SystemExit(
                "_bootstrap-one requires --run-root, --memory-root, --task"
            )
        payload = run_bootstrap_one(args)
    else:
        if (
            args.run_root is None
            or args.memory_root is None
            or args.task is None
            or args.seed is None
        ):
            raise SystemExit(
                "_evaluate-one requires --run-root, --memory-root, --task, --seed"
            )
        payload = run_evaluation_one(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
