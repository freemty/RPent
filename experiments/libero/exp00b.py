# Copyright 2026 RPent Contributors

"""Exp00B: ten-scene LIBERO-Pro Harness VLA diagnostic.

The first phase intentionally consists of the ten task-specific seed-0 support
episodes from one complete Harness VLA paper cell.  Seed 0 is never scored.
Only after support is frozen may a reportable campaign use seeds 1 through 10.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

LIBERO_PRO_REVISION = "eafdb809426b13153aa1e4c42d6601844217dfec"
RLINF_REVISION = "6add8b419ed667eada204ac81c9d5913706cd6cc"
DATA_REVISION = "c86fc3b8293185a6f373677018ff3e37f8391602"
CHECKPOINT_REVISION = "6222623f635769bfc73c9472e29fab9b7fd8e027"
CHECKPOINT_BYTES = 7_473_091_464
CHECKPOINT_SHA256 = "4d9089c941793f170b625c2ed0ac7a3aa09b6f103e52dbbc82e67301529d6683"

SUITE = "libero_goal_task"
SUPPORT_SEED = 0
EVALUATION_SEEDS = tuple(range(1, 11))
TASKS = tuple(range(10))
# RLinf's published Pi0/Pi0.5 LIBERO Goal configurations use 320 actions.
MAX_EPISODE_STEPS = 320


@dataclass(frozen=True)
class Scene:
    """One immutable experiment scene."""

    suite: str
    task: int
    seed: int
    phase: str
    scored: bool
    max_episode_steps: int


def support_matrix() -> tuple[Scene, ...]:
    """Return the ten unscored task-specific-memory scenes."""
    return tuple(
        Scene(
            suite=SUITE,
            task=task,
            seed=SUPPORT_SEED,
            phase="support",
            scored=False,
            max_episode_steps=MAX_EPISODE_STEPS,
        )
        for task in TASKS
    )


def evaluation_matrix() -> tuple[Scene, ...]:
    """Return the 100 held-out scenes used only after support succeeds."""
    return tuple(
        Scene(
            suite=SUITE,
            task=task,
            seed=seed,
            phase="evaluation",
            scored=True,
            max_episode_steps=MAX_EPISODE_STEPS,
        )
        for task in TASKS
        for seed in EVALUATION_SEEDS
    )


def _git_revision(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _count_files(root: Path) -> int:
    return sum(path.is_file() for path in root.rglob("*")) if root.is_dir() else 0


def _agent_runtime_capabilities() -> dict[str, Any]:
    """Check dependencies used by planner-side LIBERO primitives."""
    try:
        import scipy
        from scipy.spatial.transform import Rotation  # noqa: F401
    except Exception as exc:
        return {
            "python": sys.executable,
            "orientation_primitives_ready": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "python": sys.executable,
        "orientation_primitives_ready": True,
        "scipy_version": scipy.__version__,
        "error": None,
    }


def preflight(
    args: argparse.Namespace, *, hash_checkpoint: bool = False
) -> dict[str, Any]:
    """Validate pinned assets without mutating the runtime."""
    model = args.checkpoint / "model.safetensors"
    suite_bddl = args.data_root / "bddl_files" / SUITE
    suite_init = args.data_root / "init_files" / SUITE
    checks: dict[str, Any] = {
        "agent_runtime": _agent_runtime_capabilities(),
        "libero_pro": {
            "path": str(args.libero_pro_root),
            "expected_revision": LIBERO_PRO_REVISION,
            "actual_revision": _git_revision(args.libero_pro_root),
        },
        "rlinf": {
            "path": str(args.rlinf_root),
            "expected_revision": RLINF_REVISION,
            "actual_revision": _git_revision(args.rlinf_root),
            "package_present": (args.rlinf_root / "rlinf/__init__.py").is_file(),
        },
        "data": {
            "path": str(args.data_root),
            "expected_revision": DATA_REVISION,
            "bddl_files": _count_files(suite_bddl),
            "init_files": _count_files(suite_init),
        },
        "checkpoint": {
            "path": str(model),
            "expected_revision": CHECKPOINT_REVISION,
            "expected_bytes": CHECKPOINT_BYTES,
            "actual_bytes": model.stat().st_size if model.is_file() else None,
            "expected_sha256": CHECKPOINT_SHA256,
            "actual_sha256": _sha256(model)
            if hash_checkpoint and model.is_file()
            else None,
        },
        "runtime": {
            "python": str(args.runtime_python),
            "exists": args.runtime_python.is_file(),
            "config": str(args.libero_config),
            "config_present": (args.libero_config / "config.yaml").is_file(),
        },
        "protocol": {
            "suite": SUITE,
            "support_seed": SUPPORT_SEED,
            "evaluation_seeds": list(EVALUATION_SEEDS),
            "max_episode_steps": MAX_EPISODE_STEPS,
            "support_scenes": len(support_matrix()),
            "evaluation_scenes": len(evaluation_matrix()),
        },
    }
    passed = (
        checks["libero_pro"]["actual_revision"] == LIBERO_PRO_REVISION
        and checks["rlinf"]["package_present"]
        and checks["data"]["bddl_files"] >= 10
        and checks["data"]["init_files"] >= 10
        and checks["checkpoint"]["actual_bytes"] == CHECKPOINT_BYTES
        and (
            not hash_checkpoint
            or checks["checkpoint"]["actual_sha256"] == CHECKPOINT_SHA256
        )
        and checks["runtime"]["exists"]
        and checks["runtime"]["config_present"]
        and checks["agent_runtime"]["orientation_primitives_ready"]
    )
    return {
        "schema": "rpent.exp00b-preflight.v1",
        "status": "passed" if passed else "failed",
        "checks": checks,
    }


def _runtime_env(args: argparse.Namespace) -> dict[str, str]:
    env = dict(os.environ)
    python_path = [
        str(Path(__file__).resolve().parents[2]),
        str(args.rlinf_root),
        str(args.libero_pro_root / "libero"),
    ]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(python_path),
            "LIBERO_CONFIG_PATH": str(args.libero_config),
            "LIBERO_TYPE": "pro",
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "MUJOCO_EGL_DEVICE_ID": str(args.gpu),
            "PI05_CHECKPOINT_PATH": str(args.checkpoint),
            "RPENT_RLINF_ROOT": str(args.rlinf_root),
            "HF_ENDPOINT": env.get("HF_ENDPOINT", "https://hf-mirror.com"),
            "PIP_INDEX_URL": env.get(
                "PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple"
            ),
        }
    )
    return env


def reset_smoke(args: argparse.Namespace) -> dict[str, Any]:
    """Reset all ten support scenes in isolated child processes."""
    report = preflight(args)
    if report["status"] != "passed":
        raise RuntimeError("Exp00B preflight failed")
    output: list[dict[str, Any]] = []
    for scene in support_matrix():
        command = [
            str(args.runtime_python),
            str(Path(__file__).resolve()),
            "_reset-one",
            *common_path_args(args),
            "--task",
            str(scene.task),
            "--gpu",
            str(args.gpu),
        ]
        result = subprocess.run(
            command,
            env=_runtime_env(args),
            capture_output=True,
            text=True,
            check=False,
            timeout=args.reset_timeout_s,
        )
        row: dict[str, Any] = {
            **asdict(scene),
            "ok": result.returncode == 0,
            "returncode": result.returncode,
        }
        if result.returncode == 0:
            row.update(json.loads(result.stdout.strip().splitlines()[-1]))
        else:
            row["error"] = (result.stderr or result.stdout)[-4000:]
        output.append(row)
        if result.returncode != 0 and args.fail_fast:
            break
    return {
        "schema": "rpent.exp00b-reset-smoke.v1",
        "status": "passed"
        if len(output) == 10 and all(x["ok"] for x in output)
        else "failed",
        "suite": SUITE,
        "seed": SUPPORT_SEED,
        "scored": False,
        "scenes": output,
    }


def _verdict_from_states(states: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce append-only driver states to the trusted episode verdict."""
    official_success = any(bool(row.get("libero_terminated")) for row in states)
    truncated = any(bool(row.get("episode_truncated")) for row in states)
    if official_success:
        verdict = "official_success"
    elif truncated:
        verdict = "official_failure"
    else:
        verdict = "incomplete"
    return {
        "verdict": verdict,
        "official_success": official_success,
        "episode_truncated": truncated,
        "driver_states": len(states),
        "final_step_idx": states[-1].get("step_idx") if states else None,
    }


def read_episode_verdict(scene_dir: Path) -> dict[str, Any]:
    """Read one episode's trusted state ledger without trusting prose output."""
    states_path = scene_dir / "states.json"
    if not states_path.is_file():
        return {
            "verdict": "runtime_error",
            "official_success": False,
            "episode_truncated": False,
            "driver_states": 0,
            "final_step_idx": None,
            "states_path": str(states_path),
        }
    states = json.loads(states_path.read_text())
    verdict = _verdict_from_states(states)
    verdict["states_path"] = str(states_path)
    return verdict


def summarize_support(scene_dirs: list[Path]) -> dict[str, Any]:
    """Aggregate support verdicts while keeping seed 0 explicitly unscored."""
    rows: list[dict[str, Any]] = []
    for scene_dir in scene_dirs:
        match = re.search(r"-t(\d+)-s0$", scene_dir.name)
        if match is None:
            raise ValueError(f"cannot infer task from scene directory: {scene_dir}")
        rows.append(
            {
                "task": int(match.group(1)),
                "seed": SUPPORT_SEED,
                "scored": False,
                "output_dir": str(scene_dir),
                **read_episode_verdict(scene_dir),
            }
        )
    rows.sort(key=lambda row: row["task"])
    successes = sum(bool(row["official_success"]) for row in rows)
    completed = sum(
        row["verdict"] in {"official_success", "official_failure"} for row in rows
    )
    matrix_complete = (
        len(rows) == len(TASKS)
        and {row["task"] for row in rows} == set(TASKS)
        and completed == len(TASKS)
    )
    return {
        "schema": "rpent.exp00b-support-summary.v1",
        "status": "completed" if matrix_complete else "partial",
        "suite": SUITE,
        "seed": SUPPORT_SEED,
        "scored": False,
        "support_only_not_a_benchmark_score": True,
        "completed_scenes": completed,
        "official_successes": successes,
        "diagnostic_success_fraction": successes / len(rows) if rows else None,
        "runs": rows,
    }


def trajectory_video_source(scene_dir: Path) -> tuple[str, Path]:
    """Select the best available visual source without overstating its fidelity."""
    episode = scene_dir / "episode.mp4"
    if episode.is_file():
        return "continuous_episode", episode
    frames = sorted((scene_dir / "images").glob("image_*.png"))
    if frames:
        return "step_replay", scene_dir / "images/image_%02d.png"
    raise FileNotFoundError(f"no episode video or state frames: {scene_dir}")


def compile_trajectory_video(
    scene_dir: Path,
    *,
    ffmpeg: str = "ffmpeg",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build one browser-ready trajectory video and record its source type."""
    ffmpeg_path = shutil.which(ffmpeg)
    if ffmpeg_path is None:
        raise FileNotFoundError(f"ffmpeg not found: {ffmpeg}")
    source_kind, source = trajectory_video_source(scene_dir)
    target = scene_dir / "trajectory.mp4"
    metadata_path = scene_dir / "trajectory-video.json"
    if target.exists() and not overwrite:
        raise FileExistsError(f"trajectory video already exists: {target}")
    command = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    command.append("-y" if overwrite else "-n")
    if source_kind == "continuous_episode":
        command.extend(["-i", str(source), "-c", "copy", "-movflags", "+faststart"])
    else:
        command.extend(
            [
                "-framerate",
                "1",
                "-i",
                str(source),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
                "-r",
                "20",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
            ]
        )
    command.append(str(target))
    subprocess.run(command, check=True)
    verdict = read_episode_verdict(scene_dir)
    metadata = {
        "schema": "rpent.trajectory-video.v1",
        "source_kind": source_kind,
        "source": str(source.relative_to(scene_dir)),
        "video": target.name,
        "state_count": verdict["driver_states"],
        "verdict": verdict["verdict"],
        "official_success": verdict["official_success"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return {**metadata, "scene_dir": str(scene_dir), "bytes": target.stat().st_size}


def compile_trajectory_videos(
    scene_dirs: list[Path],
    *,
    ffmpeg: str = "ffmpeg",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Compile a set of trajectory videos and keep per-scene failures visible."""
    rows: list[dict[str, Any]] = []
    for scene_dir in scene_dirs:
        try:
            rows.append(
                compile_trajectory_video(
                    scene_dir,
                    ffmpeg=ffmpeg,
                    overwrite=overwrite,
                )
            )
        except (
            FileNotFoundError,
            FileExistsError,
            subprocess.CalledProcessError,
        ) as exc:
            rows.append({"scene_dir": str(scene_dir), "error": str(exc)})
    return {
        "schema": "rpent.exp00b-trajectory-videos.v1",
        "status": "completed"
        if rows and all("error" not in row for row in rows)
        else "failed",
        "videos": rows,
    }


def _scene_dirs_from_summary(summary_path: Path) -> list[Path]:
    payload = json.loads(summary_path.read_text())
    runs = payload.get("runs") if isinstance(payload, dict) else None
    if not isinstance(runs, list):
        raise ValueError(f"summary has no runs: {summary_path}")
    return [Path(row["output_dir"]) for row in runs if isinstance(row, dict)]


def run_support(args: argparse.Namespace) -> dict[str, Any]:
    """Run selected seed-0 Harness episodes with shared VLA and SAM services."""
    from rpent.utils.daemon import ProcessDaemon, pick_free_port
    from rpent.utils.http_rpc import HttpRpcClient
    from rpent.utils.rpc import wait_for_ready

    report = preflight(args, hash_checkpoint=args.hash_checkpoint)
    sam_checkpoint = args.sam_checkpoint.resolve()
    if report["status"] != "passed":
        raise RuntimeError("Exp00B preflight failed")
    if not sam_checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint not found: {sam_checkpoint}")

    chosen = tuple(args.tasks if args.tasks is not None else TASKS)
    if not chosen or any(task not in TASKS for task in chosen):
        raise ValueError(f"--tasks must be a non-empty subset of {TASKS}")
    args.output_root.mkdir(parents=True, exist_ok=False)
    env = _runtime_env(args)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "SAM3_CHECKPOINT_PATH": str(sam_checkpoint),
            "OPENPI_DATA_HOME": str(args.openpi_data_home),
        }
    )
    host = "127.0.0.1"
    vla_port = pick_free_port()
    sam_port = pick_free_port()
    repo_root = Path(__file__).resolve().parents[2]
    vla = ProcessDaemon(
        name="exp00b_vla_server",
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
    )
    sam = ProcessDaemon(
        name="exp00b_sam3_server",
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
    )
    started = [vla, sam]
    rows: list[dict[str, Any]] = []
    try:
        for daemon in started:
            daemon.start()
        wait_for_ready(HttpRpcClient(f"http://{host}:{vla_port}"), daemon=vla)
        wait_for_ready(HttpRpcClient(f"http://{host}:{sam_port}"), daemon=sam)
        for task in chosen:
            scene_dir = args.output_root / f"{SUITE}-t{task:02d}-s{SUPPORT_SEED}"
            command = [
                sys.executable,
                "-m",
                "rpent.cli.main",
                "--env",
                "libero",
                "--libero-type",
                "pro",
                "--suite",
                SUITE,
                "--task",
                str(task),
                "--seed",
                str(SUPPORT_SEED),
                "--max-episode-steps",
                str(MAX_EPISODE_STEPS),
                "--planner",
                "codex",
                "--reasoning-effort",
                args.reasoning_effort,
                "--max-turns",
                str(args.max_turns),
                "--planner-timeout-s",
                str(args.planner_timeout_s),
                "--service-python",
                str(args.runtime_python),
                "--vla-endpoint",
                f"http://{host}:{vla_port}",
                "--sam3-endpoint",
                f"http://{host}:{sam_port}",
                "--cuda-device",
                str(args.gpu),
                "--output-dir",
                str(scene_dir),
            ]
            if args.model:
                command.extend(["--model", args.model])
            started_at = time.monotonic()
            result = subprocess.run(
                command,
                env=env,
                check=False,
                timeout=args.episode_timeout_s,
            )
            rows.append(
                {
                    "task": task,
                    "seed": SUPPORT_SEED,
                    "scored": False,
                    "output_dir": str(scene_dir),
                    "returncode": result.returncode,
                    "elapsed_s": round(time.monotonic() - started_at, 1),
                    **read_episode_verdict(scene_dir),
                }
            )
            if result.returncode and args.fail_fast:
                break
    finally:
        for daemon in reversed(started):
            daemon.stop()
    return {
        "schema": "rpent.exp00b-support-run.v1",
        "status": (
            "completed"
            if len(rows) == len(chosen) and all(not row["returncode"] for row in rows)
            else "failed"
        ),
        "suite": SUITE,
        "seed": SUPPORT_SEED,
        "scored": False,
        "runs": rows,
    }


def common_path_args(args: argparse.Namespace) -> list[str]:
    """Serialize pinned paths for an isolated child."""
    return [
        "--runtime-python",
        str(args.runtime_python),
        "--libero-pro-root",
        str(args.libero_pro_root),
        "--rlinf-root",
        str(args.rlinf_root),
        "--data-root",
        str(args.data_root),
        "--checkpoint",
        str(args.checkpoint),
        "--libero-config",
        str(args.libero_config),
    ]


def _reset_one(args: argparse.Namespace) -> int:
    from robots.libero.env_server import make_env

    env = make_env(
        args.task,
        SUPPORT_SEED,
        suite_name=SUITE,
        max_episode_steps=MAX_EPISODE_STEPS,
    )
    try:
        observation, _reset_info = env.reset()
        if isinstance(observation, dict):
            observation_summary: dict[str, Any] = {
                "container": "dict",
                "keys": sorted(map(str, observation)),
            }
        elif isinstance(observation, (list, tuple)):
            first = observation[0] if observation else None
            observation_summary = {
                "container": type(observation).__name__,
                "batch_size": len(observation),
                "item_keys": (
                    sorted(map(str, first)) if isinstance(first, dict) else None
                ),
            }
        else:
            observation_summary = {"container": type(observation).__name__}
        _, _, terminated, truncated, _step_info = env.step(
            np.asarray([[0, 0, 0, 0, 0, 0, -1]], dtype=np.float32),
            auto_reset=False,
        )
        camera_meta = env.get_camera_meta("agentview", 64, 64)
        rgb, depth = env.render_camera(
            camera_name="agentview", height=64, width=64, depth=True
        )
        payload = {
            "task_language": str(env.task_descriptions[0]),
            "observation": observation_summary,
            "official_terminated_after_noop": bool(np.asarray(terminated).any()),
            "truncated_after_noop": bool(np.asarray(truncated).any()),
            "camera_smoke": {
                "rgb_shape": list(np.asarray(rgb).shape),
                "depth_shape": list(np.asarray(depth).shape),
                "intrinsic_shape": list(np.asarray(camera_meta["intrinsic_K"]).shape),
                "extrinsic_shape": list(
                    np.asarray(camera_meta["extrinsic_cam2world"]).shape
                ),
            },
        }
        print(json.dumps(payload, sort_keys=True))
    finally:
        env.close()
    return 0


def _defaults() -> dict[str, Path]:
    exp_root = Path("/data1/ybyang/harness-vla/exp01a")
    return {
        "runtime_python": exp_root / "runtime/.venv/bin/python",
        "libero_pro_root": exp_root / "source/baseline/vla-harness/external/LIBERO-PRO",
        "rlinf_root": Path(
            "/data1/ybyang/harness-vla/sources/"
            "rlinf-6add8b419ed667eada204ac81c9d5913706cd6cc"
        ),
        "data_root": Path(
            "/data1/ybyang/harness-vla/sources/"
            "libero-pro-data-c86fc3b8293185a6f373677018ff3e37f8391602"
        ),
        "checkpoint": Path(
            "/data1/ybyang/huggingface/harness-vla/rlinf-pi05-libero-130-fullshot-sft"
        ),
        "libero_config": exp_root / "runtime/libero-config",
        "sam_checkpoint": Path("/data1/ybyang/harness-vla/models/sam3/sam3.pt"),
        "openpi_data_home": Path("/data1/ybyang/harness-vla/openpi-cache"),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the trusted experiment CLI."""
    defaults = _defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "manifest",
            "preflight",
            "reset-smoke",
            "run-support",
            "summarize-support",
            "compile-videos",
            "_reset-one",
        ],
    )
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
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--task", type=int, choices=range(10))
    parser.add_argument("--tasks", type=int, nargs="*")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--scene-dirs", type=Path, nargs="*")
    parser.add_argument("--summary-path", type=Path)
    parser.add_argument("--report-path", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=["minimal", "low", "medium", "high", "xhigh"],
        default="medium",
    )
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--planner-timeout-s", type=int, default=1200)
    parser.add_argument("--episode-timeout-s", type=int, default=1800)
    parser.add_argument("--hash-checkpoint", action="store_true")
    parser.add_argument("--reset-timeout-s", type=int, default=180)
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def main() -> int:
    """Run a manifest, preflight, or ten-scene reset smoke."""
    args = build_parser().parse_args()
    if args.command == "manifest":
        payload: Any = {
            "schema": "rpent.exp00b-manifest.v1",
            "support": [asdict(scene) for scene in support_matrix()],
            "evaluation": [asdict(scene) for scene in evaluation_matrix()],
        }
    elif args.command == "preflight":
        payload = preflight(args, hash_checkpoint=args.hash_checkpoint)
    elif args.command == "reset-smoke":
        payload = reset_smoke(args)
    elif args.command == "run-support":
        if args.output_root is None:
            raise SystemExit("run-support requires --output-root")
        payload = run_support(args)
    elif args.command == "summarize-support":
        if not args.scene_dirs:
            raise SystemExit("summarize-support requires --scene-dirs")
        payload = summarize_support(args.scene_dirs)
    elif args.command == "compile-videos":
        scene_dirs = args.scene_dirs
        if args.summary_path is not None:
            scene_dirs = _scene_dirs_from_summary(args.summary_path)
        if not scene_dirs:
            raise SystemExit("compile-videos requires --summary-path or --scene-dirs")
        payload = compile_trajectory_videos(
            scene_dirs,
            ffmpeg=args.ffmpeg,
            overwrite=args.overwrite,
        )
    else:
        if args.task is None:
            raise SystemExit("_reset-one requires --task")
        return _reset_one(args)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.report_path is not None:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(rendered + "\n")
    print(rendered)
    return 0 if payload.get("status", "passed") in {"passed", "completed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
