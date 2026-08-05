# Copyright 2026 RPent Contributors

"""Serve the Exp00B LIBERO-Pro single-pass baseline viewer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

STATIC_ROOT = Path(__file__).resolve().parent / "static"
DEFAULT_SUMMARY = Path(
    os.environ.get(
        "RPENT_EXP00B_SUMMARY",
        "/data1/ybyang/harness-vla/exp00b-runs/"
        "20260805-goal-task-support-summary.json",
    )
)
SUMMARY_SCHEMA = "rpent.exp00b-support-summary.v1"
VIEWER_SCHEMA = "rpent.exp00b-viewer.v1"
ALLOWED_ARTIFACT_SUFFIXES = {
    ".json",
    ".jsonl",
    ".log",
    ".mp4",
    ".png",
    ".txt",
}


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _artifact_url(task: int, relative_path: Path) -> str:
    encoded = quote(relative_path.as_posix(), safe="/")
    return f"/artifacts/{task}/{encoded}"


def _first_existing(run_dir: Path, candidates: list[Path]) -> Path | None:
    for relative_path in candidates:
        if (run_dir / relative_path).is_file():
            return relative_path
    return None


def _step_media(run_dir: Path, task: int, step_idx: int) -> list[dict]:
    suffix = f"{step_idx:02d}"
    candidates = (
        (
            "agentview",
            "Agent RGB",
            [
                Path(f"images_cam_hi/image_cam_hi_{suffix}.png"),
                Path(f"images/image_{suffix}.png"),
                Path(f"images_cam/image_cam_{suffix}.png"),
            ],
        ),
        (
            "wrist",
            "Wrist RGB",
            [
                Path(f"images_wrist_hi/image_wrist_hi_{suffix}.png"),
                Path(f"images_wrist/image_wrist_{suffix}.png"),
            ],
        ),
    )
    media: list[dict] = []
    for media_id, label, paths in candidates:
        relative_path = _first_existing(run_dir, paths)
        if relative_path is None:
            continue
        artifact = run_dir / relative_path
        media.append(
            {
                "id": media_id,
                "label": label,
                "url": _artifact_url(task, relative_path),
                "bytes": artifact.stat().st_size,
            }
        )
    for overlay in sorted(
        (run_dir / "segments").glob(f"segment_overlay_{suffix}_*.png")
    ):
        relative_path = overlay.relative_to(run_dir)
        media.append(
            {
                "id": overlay.stem,
                "label": "SAM3 overlay",
                "url": _artifact_url(task, relative_path),
                "bytes": overlay.stat().st_size,
            }
        )
    return media


def _normalize_run(record: dict) -> dict:
    task = int(record["task"])
    run_dir = Path(record["output_dir"])
    states_payload = _read_json(run_dir / "states.json")
    states = states_payload if isinstance(states_payload, list) else []
    official_success = any(
        isinstance(state, dict) and state.get("libero_terminated") is True
        for state in states
    )
    truncated = any(
        isinstance(state, dict) and state.get("episode_truncated") is True
        for state in states
    )
    verdict = (
        "official_success"
        if official_success
        else "official_failure"
        if truncated
        else "runtime_incomplete"
    )
    steps = []
    for state in states:
        if not isinstance(state, dict):
            continue
        step_idx = int(state.get("step_idx", len(steps)))
        steps.append(
            {
                "step_idx": step_idx,
                "task_language": state.get("task_language"),
                "official_success": state.get("libero_terminated") is True,
                "truncated": state.get("episode_truncated") is True,
                "command": state.get("command"),
                "result": state.get("result"),
                "elapsed_s": state.get("elapsed_s"),
                "robot_state": state.get("state"),
                "media": _step_media(run_dir, task, step_idx),
            }
        )

    audit_path = next(iter(sorted(run_dir.glob("goal_task_t*_s0.json"))), None)
    audit = _read_json(audit_path) if audit_path is not None else None
    compiled_video_path = run_dir / "trajectory.mp4"
    episode_video_path = run_dir / "episode.mp4"
    video_metadata = _read_json(run_dir / "trajectory-video.json")
    video_path = (
        compiled_video_path if compiled_video_path.is_file() else episode_video_path
    )
    task_language = next(
        (
            step.get("task_language")
            for step in states
            if isinstance(step, dict) and step.get("task_language")
        ),
        f"LIBERO Goal Task {task}",
    )
    return {
        "task": task,
        "task_language": task_language,
        "attempt": 1,
        "attempts_allowed": 1,
        "cross_episode_memory": False,
        "episode_retry": False,
        "seed": int(record.get("seed", 0)),
        "scored": False,
        "verdict": verdict,
        "official_success": official_success,
        "episode_truncated": truncated,
        "summary_verdict": record.get("verdict"),
        "verdict_matches_summary": (
            record.get("verdict") is None or record.get("verdict") == verdict
        ),
        "driver_states": len(steps),
        "steps": steps,
        "audit": audit,
        "video_url": (
            _artifact_url(task, video_path.relative_to(run_dir))
            if video_path.is_file()
            else None
        ),
        "video_kind": (
            video_metadata.get("source_kind")
            if isinstance(video_metadata, dict)
            else "continuous_episode"
            if episode_video_path.is_file()
            else None
        ),
        "artifact_dir": str(run_dir),
    }


def load_exp00b(summary_path: Path) -> dict:
    """Normalize one trusted Exp00B single-pass summary for the browser."""
    payload = _read_json(summary_path)
    if not isinstance(payload, dict) or payload.get("schema") != SUMMARY_SCHEMA:
        raise ValueError(f"invalid or missing Exp00B summary: {summary_path}")
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list):
        raise ValueError("Exp00B summary has no run list")
    runs = sorted(
        (_normalize_run(record) for record in raw_runs if isinstance(record, dict)),
        key=lambda run: run["task"],
    )
    successes = sum(run["official_success"] for run in runs)
    complete = sum(
        run["verdict"] in {"official_success", "official_failure"} for run in runs
    )
    return {
        "schema": VIEWER_SCHEMA,
        "experiment": "exp00b",
        "title": "LIBERO-Pro Goal · 10-task single-pass baseline",
        "suite": payload.get("suite"),
        "seed": payload.get("seed"),
        "scored": False,
        "support_only_not_a_benchmark_score": True,
        "protocol": {
            "tasks": len(runs),
            "episodes_per_task": 1,
            "cross_episode_memory": False,
            "episode_retry": False,
            "seed": payload.get("seed"),
        },
        "claim_boundary": (
            "Ten independent seed-0 episodes: one per task, no cross-episode "
            "memory, and no episode retry. In-episode action steps are not retries. "
            "The 3/10 result is a single-pass diagnostic, not a benchmark score."
        ),
        "completed_scenes": complete,
        "official_successes": successes,
        "official_failures": complete - successes,
        "diagnostic_success_fraction": successes / len(runs) if runs else None,
        "runs": runs,
        "source_summary": str(summary_path),
    }


def _run_root(summary_path: Path, task: int) -> Path:
    payload = _read_json(summary_path)
    if not isinstance(payload, dict) or not isinstance(payload.get("runs"), list):
        raise HTTPException(status_code=404, detail="summary unavailable")
    for record in payload["runs"]:
        if isinstance(record, dict) and int(record.get("task", -1)) == task:
            return Path(record["output_dir"]).resolve()
    raise HTTPException(status_code=404, detail="task not found")


def create_app(summary_path: Path = DEFAULT_SUMMARY) -> FastAPI:
    """Create a read-only Viewer app bound to one experiment summary."""
    app = FastAPI(title="RPent Experiment Viewer")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_ROOT / "index.html")

    @app.get("/static/{filename}", include_in_schema=False)
    def static_file(filename: str):
        if filename not in {"rpent-ui.css", "viewer.css", "viewer.js"}:
            raise HTTPException(status_code=404, detail="static file not found")
        return FileResponse(STATIC_ROOT / filename)

    @app.get("/api/exp00b")
    def exp00b():
        try:
            return load_exp00b(summary_path)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/artifacts/{task}/{filename:path}", include_in_schema=False)
    def artifact(task: str, filename: str):
        if not task.isdecimal():
            raise HTTPException(status_code=404, detail="artifact not found")
        run_root = _run_root(summary_path, int(task))
        requested = (run_root / filename).resolve()
        try:
            requested.relative_to(run_root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="artifact not found") from exc
        if (
            requested.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES
            or not requested.is_file()
        ):
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(requested)

    return app


app = create_app()


def main() -> None:
    """Run the local read-only Viewer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()
    uvicorn.run(create_app(args.summary), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
