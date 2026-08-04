# Copyright 2026 RPent Contributors

"""Exp00A: one-task Harness VLA bring-up on the pinned RoboTwin runtime.

This module is the trusted composition root.  RPent remains independent of the
outer experiment control plane; only this entrypoint imports its neutral
RoboTwin live session and grants the frozen LingBot sidecar native qpos access.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rpent.harnesses.robotwin import connect_lingbot_client
from rpent.harnesses.robotwin.campaign import HarnessVLACampaign, HarnessVLACampaignSpec

ROBOTWIN_REVISION = "c3ddfa8b97d5519efa828b075999bd0006778e5e"
LINGBOT_SOURCE_REVISION = "4eb34b7693a0565c67433f8fac9c59a2e67eb60b"
LINGBOT_MODEL_REVISION = "fb71a2c9749ccfedbb7290c2c3f0e5e7c7305c9e"
LINGBOT_MODEL_BYTES = 16_789_932_052
LINGBOT_NORM_SHA256 = "7a14326dee344f30635afa11ff50003dfea665bfded3720dfeb1a025c5d28b1c"
DEFAULT_TASK = "open_microwave"
DEFAULT_INSTRUCTION = "Use one arm to open the microwave."


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _git_revision(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


class NativeQposRoboTwinPort:
    """Add stale-state-safe LingBot qpos control to the neutral live session.

    This adapter intentionally lives in the trusted experiment composition
    root.  Neither the planner nor the reusable RPent Harness receives the
    simulator object exposed by the outer live session.
    """

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime
        self._native_sequence = 0
        self._active_state_token: str | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runtime, name)

    @property
    def output_root(self) -> Path:
        return self._runtime.output_root

    @property
    def actual_seed(self) -> int:
        return self._runtime.actual_seed

    @property
    def is_terminal(self) -> bool:
        return self._runtime.is_terminal

    @staticmethod
    def _joint_vector(raw: Mapping[str, Any]) -> np.ndarray:
        joints = raw.get("joint_action")
        if not isinstance(joints, Mapping):
            raise RuntimeError("RoboTwin native observation lacks joint_action")
        values = np.asarray(joints.get("vector"), dtype=np.float32)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise RuntimeError(
                f"RoboTwin native joint vector must be finite 14D, got {values.shape}"
            )
        return values

    def _mint_token(self, joints: np.ndarray) -> str:
        payload = (
            self._native_sequence.to_bytes(8, "big")
            + joints.astype("<f4", copy=False).tobytes()
        )
        return f"qpos-{self._native_sequence:06d}-{_sha256_bytes(payload)}"

    def capture_native_control_state(self) -> dict[str, Any]:
        environment = self._runtime._require_environment()
        raw = environment.get_obs()
        cameras = raw.get("observation")
        if not isinstance(cameras, Mapping):
            raise RuntimeError("RoboTwin native observation lacks cameras")
        required = ("head_camera", "left_camera", "right_camera")
        rgb = {}
        for name in required:
            camera = cameras.get(name)
            if not isinstance(camera, Mapping) or "rgb" not in camera:
                raise RuntimeError(
                    f"RoboTwin native observation lacks RGB camera {name}"
                )
            rgb[name] = np.asarray(camera["rgb"])
        joints = self._joint_vector(raw)
        token = self._mint_token(joints)
        self._active_state_token = token
        return {
            "cameras": rgb,
            "joint_position_14d": joints,
            "state_token": token,
        }

    def execute_native_control(
        self,
        *,
        action_space: str,
        values: Any,
        expected_state_token: str,
    ) -> dict[str, Any]:
        if action_space != "absolute_dual_arm_qpos_14d":
            raise RuntimeError(f"unsupported native action space: {action_space}")
        if expected_state_token != self._active_state_token:
            raise RuntimeError("stale or unknown RoboTwin native state token")
        action = np.asarray(values, dtype=np.float64)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise RuntimeError(
                f"native qpos action must be finite 14D, got {action.shape}"
            )
        if self.is_terminal:
            raise RuntimeError("RoboTwin episode is terminal")
        environment = self._runtime._require_environment()
        before = self._active_state_token
        environment.take_action(action, action_type="qpos")
        self._native_sequence += 1
        after_raw = environment.get_obs()
        after_joints = self._joint_vector(after_raw)
        after = self._mint_token(after_joints)
        self._active_state_token = after
        return {
            "native_sequence": self._native_sequence,
            "action_space": action_space,
            "state_token_before": before,
            "state_token_after": after,
            "joint_position_14d_after_sha256": _sha256_bytes(
                after_joints.astype("<f4", copy=False).tobytes()
            ),
            "environment_terminal": bool(self.is_terminal),
        }

    def register_external_action_receipt(self, record: Mapping[str, Any]) -> None:
        # The neutral runtime uses this reference in the next public observation.
        self._runtime.last_receipt = dict(record)


def _probe_python(python: Path, modules: tuple[str, ...]) -> dict[str, Any]:
    expression = "; ".join(f"import {name}" for name in modules)
    result = subprocess.run(
        [str(python), "-c", expression],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return {
        "python": str(python),
        "modules": list(modules),
        "ok": result.returncode == 0,
        "error": (result.stderr or result.stdout).strip()[-1000:],
    }


def _probe_lingbot_deploy(python: Path, source: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            str(python),
            "-c",
            "from deploy.lingbot_vla_policy import LingbotVLAServer; "
            "from deploy.websocket_policy_server import WebsocketPolicyServer",
        ],
        cwd=source,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    return {
        "ok": result.returncode == 0,
        "error": (result.stderr or result.stdout).strip()[-2000:],
    }


def preflight(args: argparse.Namespace) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    checks["control_plane"] = {
        "root": str(args.control_plane_root),
        "live_session_present": (
            args.control_plane_root / "runtime/robotwin/live_session.py"
        ).is_file(),
    }
    checks["robotwin_revision"] = {
        "expected": ROBOTWIN_REVISION,
        "actual": _git_revision(args.robotwin_root),
    }
    checks["lingbot_source"] = {
        "expected_revision": LINGBOT_SOURCE_REVISION,
        "deploy_file": str(args.lingbot_source / "deploy/lingbot_vla_policy.py"),
        "present": (args.lingbot_source / "deploy/lingbot_vla_policy.py").is_file(),
    }
    model_file = args.lingbot_model / "model.safetensors"
    checks["lingbot_model"] = {
        "expected_revision": LINGBOT_MODEL_REVISION,
        "path": str(model_file),
        "expected_bytes": LINGBOT_MODEL_BYTES,
        "actual_bytes": model_file.stat().st_size if model_file.is_file() else None,
        "config_present": (args.lingbot_model / "config.json").is_file(),
        "cli_config_present": (args.lingbot_model / "lingbotvla_cli.yaml").is_file(),
    }
    checks["normalization"] = {
        "path": str(args.norm_path),
        "present": args.norm_path.is_file(),
        "expected_sha256": LINGBOT_NORM_SHA256,
        "actual_sha256": (
            hashlib.sha256(args.norm_path.read_bytes()).hexdigest()
            if args.norm_path.is_file()
            else None
        ),
    }
    checks["lingbot_python"] = _probe_python(
        args.lingbot_python,
        ("torch", "transformers", "websockets", "msgpack", "lingbotvla"),
    )
    checks["lingbot_deploy_import"] = _probe_lingbot_deploy(
        args.lingbot_python, args.lingbot_source
    )
    checks["campaign_python"] = {
        "python": sys.executable,
        "modules": ["sapien", "pydantic_ai", "PIL", "yaml"],
    }
    try:
        for module in checks["campaign_python"]["modules"]:
            importlib.import_module(module)
        checks["campaign_python"]["ok"] = True
        checks["campaign_python"]["error"] = ""
    except Exception as exc:
        checks["campaign_python"]["ok"] = False
        checks["campaign_python"]["error"] = f"{type(exc).__name__}: {exc}"
    passed = (
        checks["robotwin_revision"]["actual"] == ROBOTWIN_REVISION
        and checks["control_plane"]["live_session_present"]
        and checks["lingbot_source"]["present"]
        and checks["lingbot_model"]["actual_bytes"] == LINGBOT_MODEL_BYTES
        and checks["lingbot_model"]["config_present"]
        and checks["lingbot_model"]["cli_config_present"]
        and checks["normalization"]["present"]
        and checks["normalization"]["actual_sha256"] == LINGBOT_NORM_SHA256
        and checks["lingbot_python"]["ok"]
        and checks["lingbot_deploy_import"]["ok"]
        and checks["campaign_python"]["ok"]
    )
    return {
        "schema": "rpent.exp00a-preflight.v1",
        "status": "passed" if passed else "failed",
        "checks": checks,
    }


def _wait_for_lingbot(
    source: Path, endpoint: str, process: subprocess.Popen[Any]
) -> Any:
    deadline = time.monotonic() + 300
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"LingBot sidecar exited with code {process.returncode}")
        try:
            return connect_lingbot_client(source_root=source, endpoint=endpoint)
        except Exception as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"LingBot sidecar did not become ready: {last_error}")


def run_bootstrap(args: argparse.Namespace) -> dict[str, Any]:
    report = preflight(args)
    if report["status"] != "passed":
        raise RuntimeError(
            "Exp00A preflight failed; run the preflight command for details"
        )
    control_plane = args.control_plane_root.resolve()
    sys.path.insert(0, str(control_plane))
    from runtime.robotwin.live_session import RoboTwinLiveSession

    repo_root = Path(__file__).resolve().parents[2]
    endpoint = f"ws://127.0.0.1:{args.port}"
    sidecar_env = dict(os.environ)
    sidecar_env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root), str(args.lingbot_source), sidecar_env.get("PYTHONPATH", "")]
    )
    command = [
        str(args.lingbot_python),
        "-m",
        "rpent.harnesses.robotwin.lingbot_sidecar",
        "--source-root",
        str(args.lingbot_source),
        "--model-root",
        str(args.lingbot_model),
        "--norm-path",
        str(args.norm_path),
        "--port",
        str(args.port),
        "--gpu",
        str(args.gpu),
        "--use-length",
        str(args.action_chunk_length),
    ]
    args.output_root.mkdir(parents=True, exist_ok=False)
    log = (args.output_root / "lingbot-sidecar.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command, stdout=log, stderr=subprocess.STDOUT, env=sidecar_env
    )
    try:
        client = _wait_for_lingbot(args.lingbot_source, endpoint, process)

        def environment_factory(
            seed: int, attempt: int, output: Path
        ) -> NativeQposRoboTwinPort:
            runtime = RoboTwinLiveSession(
                robotwin_root=args.robotwin_root,
                output_root=output,
                task=DEFAULT_TASK,
                actual_seed=seed,
                episode=attempt,
                max_sim_steps=args.max_sim_steps,
                operator_world_video=True,
            )
            return NativeQposRoboTwinPort(runtime)

        frozen = {
            "experiment": "00A",
            "task": DEFAULT_TASK,
            "instruction": DEFAULT_INSTRUCTION,
            "seed": args.seed,
            "robotwin_revision": ROBOTWIN_REVISION,
            "lingbot_model_revision": LINGBOT_MODEL_REVISION,
            "lingbot_source_revision": LINGBOT_SOURCE_REVISION,
        }
        plan_hash = hashlib.sha256(
            json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        spec = HarnessVLACampaignSpec(
            campaign_id=args.output_root.name,
            plan_hash=plan_hash,
            job_id=f"00a-{DEFAULT_TASK}-{args.seed}",
            task=DEFAULT_TASK,
            task_instruction=DEFAULT_INSTRUCTION,
            build_seed=args.seed,
            evaluation_seeds=(args.seed + 1,),
            reset_budget=args.reset_budget,
            action_chunk_length=args.action_chunk_length,
            max_turns=args.max_turns,
            model_call_timeout_s=args.model_timeout,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            harness_revision=_git_revision(repo_root) or "dirty",
        )
        campaign = HarnessVLACampaign(
            spec=spec,
            campaign_root=args.output_root,
            environment_factory=environment_factory,
            vla_client=client,
            codex_bin=Path(shutil.which("codex")) if shutil.which("codex") else None,
        )
        return campaign.run_bootstrap()
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "bootstrap"))
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--control-plane-root", type=Path, required=True)
    parser.add_argument("--lingbot-source", type=Path, required=True)
    parser.add_argument("--lingbot-model", type=Path, required=True)
    parser.add_argument("--norm-path", type=Path, required=True)
    parser.add_argument("--lingbot-python", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/00a-open-microwave")
    )
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--action-chunk-length", type=int, default=25)
    parser.add_argument("--reset-budget", type=int, default=1)
    parser.add_argument("--max-sim-steps", type=int, default=300)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--model-timeout", type=int, default=600)
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--reasoning-effort", default="medium")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = preflight(args) if args.command == "preflight" else run_bootstrap(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return (
        0
        if result.get("status") in {"passed", "memory_ready", "no_verified_success"}
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
