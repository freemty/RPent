"""Evidence-grounded Task Memory compiler for Harness-VLA bootstrap.

Raw trajectories remain the lossless source of truth.  This module derives a
portable, read-only projection only after a trusted official success verdict.
It deliberately removes scene-specific pixels and poses from the policy-facing
recipe while retaining artifact references back to the raw evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping


MEMORY_MANIFEST_SCHEMA = "rpent.harness-vla-memory-manifest.v1"
TASK_AUDIT_SCHEMA = "rpent.harness-vla-task-memory-audit.v1"
TASK_COMMAND_SCHEMA = "rpent.harness-vla-task-memory-command.v1"
GLOBAL_CANDIDATE_SCHEMA = "rpent.harness-vla-global-memory-candidate.v1"
_HASH = re.compile(r"^[0-9a-f]{64}$")
_PHYSICAL_PROPOSED = {"physical_tool_proposed", "vla_tool_proposed"}
_PHYSICAL_CONSUMED = {"physical_tool_consumed", "vla_tool_consumed"}


class HarnessVLAMemoryError(RuntimeError):
    """Bootstrap evidence cannot produce a valid portable Memory package."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise HarnessVLAMemoryError(
                f"invalid bootstrap event JSON at line {line_number}"
            ) from exc
        if not isinstance(value, dict):
            raise HarnessVLAMemoryError("bootstrap event must be an object")
        events.append(value)
    if [event.get("sequence") for event in events] != list(range(len(events))):
        raise HarnessVLAMemoryError("bootstrap event sequence is not contiguous")
    return events


def _portable_arguments(event: Mapping[str, Any]) -> dict[str, Any]:
    tool = event.get("tool")
    if tool == "vla_act":
        return {
            "prompt_template": str(event.get("prompt", "")).strip(),
            "max_chunks": int(event.get("max_chunks", 4)),
            "must_recheck_fresh_observation": True,
        }
    arguments = event.get("arguments")
    if not isinstance(arguments, Mapping):
        arguments = {}
    portable: dict[str, Any] = {
        "arm": arguments.get("arm"),
        "target": "$REGROUND_FROM_CURRENT_RGBD",
        "must_recheck_fresh_observation": True,
    }
    if tool in {"move_to", "move_pose"}:
        portable["orientation"] = "$RETAIN_OR_REGROUND_FOR_CURRENT_SCENE"
    if tool in {"set_gripper", "release"} or "gripper" in arguments:
        portable["gripper_intent"] = (
            "open" if tool == "release" or float(arguments.get("gripper", 1.0)) >= 0.5 else "close"
        )
    return portable


def compile_harness_vla_memory(
    *,
    bootstrap_root: Path,
    memory_root: Path,
    task: str,
    campaign_id: str,
    source_plan_hash: str,
    successful_attempt: int,
    attempt_results: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compile Task Memory and a non-active Global candidate.

    The successful attempt must already have a persisted official verdict.
    Failed attempts remain cited as negative evidence; they are never removed
    from the bootstrap ledger.
    """

    trajectory = bootstrap_root / "public-trajectory.jsonl"
    if not trajectory.is_file():
        raise HarnessVLAMemoryError("bootstrap trajectory is missing")
    if not _HASH.fullmatch(source_plan_hash):
        raise HarnessVLAMemoryError("source plan hash is malformed")
    results = [dict(item) for item in attempt_results]
    by_attempt = {int(item["attempt"]): item for item in results}
    success = by_attempt.get(successful_attempt)
    if success is None or success.get("official_success") is not True:
        raise HarnessVLAMemoryError("Memory requires a persisted successful attempt")
    verdict_path = bootstrap_root / str(success.get("verdict_ref", ""))
    if not verdict_path.is_file() or file_sha256(verdict_path) != success.get("verdict_sha256"):
        raise HarnessVLAMemoryError("successful attempt verdict evidence is missing or changed")

    events = _read_events(trajectory)
    proposed: dict[str, dict[str, Any]] = {}
    consumed: set[str] = set()
    for event in events:
        if int(event.get("attempt", -1)) != successful_attempt:
            continue
        if event.get("event") in _PHYSICAL_PROPOSED:
            call_id = str(event.get("action_id") or event.get("call_id") or "")
            if call_id:
                proposed[call_id] = event
        elif event.get("event") in _PHYSICAL_CONSUMED:
            call_id = str(event.get("action_id") or event.get("call_id") or "")
            if call_id:
                consumed.add(call_id)
    accepted = [event for call_id, event in proposed.items() if call_id in consumed]
    accepted.sort(key=lambda event: int(event["sequence"]))
    if not accepted:
        raise HarnessVLAMemoryError("successful attempt has no consumed physical primitive")

    memory_root.mkdir(parents=True, exist_ok=False)
    task_stem = f"{task}_s0"
    trace_path = memory_root / f"{task_stem}.jsonl"
    trace_records: list[dict[str, Any]] = []
    with trace_path.open("x", encoding="utf-8") as stream:
        for index, event in enumerate(accepted):
            call_id = str(event.get("action_id") or event.get("call_id"))
            record = {
                "schema": TASK_COMMAND_SCHEMA,
                "index": index,
                "primitive": event["tool"],
                "arguments_template": _portable_arguments(event),
                "source_attempt": successful_attempt,
                "source_event_sequence": int(event["sequence"]),
                "source_call_id": call_id,
                "policy": "re-ground all scene-specific values from the current observation",
            }
            trace_records.append(record)
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    failed = [
        {
            "attempt": int(item["attempt"]),
            "official_success": False,
            "boundary_reason": str(item.get("boundary_reason", "")),
            "verdict_ref": str(item.get("verdict_ref", "")),
            "verdict_sha256": str(item.get("verdict_sha256", "")),
        }
        for item in results
        if item.get("official_success") is False
    ]
    primitive_order = [record["primitive"] for record in trace_records]
    audit = {
        "schema": TASK_AUDIT_SCHEMA,
        "task": task,
        "status": "verified_success",
        "source_campaign_id": campaign_id,
        "source_plan_hash": source_plan_hash,
        "source_attempt": successful_attempt,
        "source_trajectory_ref": "../bootstrap/public-trajectory.jsonl",
        "source_trajectory_sha256": file_sha256(trajectory),
        "source_verdict_ref": f"../bootstrap/{success['verdict_ref']}",
        "source_verdict_sha256": success["verdict_sha256"],
        "strategy": {
            "primitive_order": primitive_order,
            "description": (
                "Inspect current RGB-D, execute the successful primitive structure, "
                "and re-ground after every fresh observation."
            ),
        },
        "success_rules": [
            "Use only current policy-visible RGB-D and proprioception for grounding.",
            "Treat VLA/tool completion as execution evidence, never as official success.",
            "Inspect the fresh observation after every physical primitive before continuing.",
        ],
        "failure_models": failed,
        "recovery_decisions": [
            "If contact or reachability visibly diverges, revise the local VLA instruction or analytic approach.",
            "Evaluation has no reset; stop when recovery would require a new episode.",
        ],
        "non_portable_values_removed": ["pixel", "world_xyz", "orientation", "seed"],
    }
    audit_path = memory_root / f"{task_stem}.json"
    _atomic_json(audit_path, audit)

    global_candidate = {
        "schema": GLOBAL_CANDIDATE_SCHEMA,
        "status": "candidate_not_active",
        "scope": "single_task_bootstrap_only",
        "source_task": task,
        "source_attempt": successful_attempt,
        "rules": audit["success_rules"] + audit["recovery_decisions"],
        "activation_policy": "requires cross-task review and a new frozen profile",
    }
    global_path = memory_root / "global-memory-candidate.json"
    _atomic_json(global_path, global_candidate)

    manifest_basis = {
        "schema": MEMORY_MANIFEST_SCHEMA,
        "task": task,
        "status": "frozen",
        "task_trace": {"path": trace_path.name, "sha256": file_sha256(trace_path)},
        "task_audit": {"path": audit_path.name, "sha256": file_sha256(audit_path)},
        "global_candidate": {
            "path": global_path.name,
            "sha256": file_sha256(global_path),
            "active": False,
        },
        "source_plan_hash": source_plan_hash,
        "source_attempt": successful_attempt,
        "raw_trajectory_retained": True,
        "scene_specific_literals_policy": "raw_only_not_task_memory",
    }
    manifest = {**manifest_basis, "manifest_sha256": json_sha256(manifest_basis)}
    manifest_path = memory_root / "manifest.json"
    _atomic_json(manifest_path, manifest)
    for path in (trace_path, audit_path, global_path, manifest_path):
        path.chmod(0o444)
    return manifest


def verify_harness_vla_memory(memory_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    try:
        manifest = json.loads((memory_root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "errors": [str(exc)]}
    basis = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest.get("schema") != MEMORY_MANIFEST_SCHEMA or json_sha256(basis) != manifest.get("manifest_sha256"):
        errors.append("memory manifest identity mismatch")
    for key in ("task_trace", "task_audit", "global_candidate"):
        record = manifest.get(key, {})
        path = memory_root / str(record.get("path", ""))
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            errors.append(f"memory artifact mismatch: {key}")
    trace = memory_root / str(manifest.get("task_trace", {}).get("path", ""))
    if trace.is_file():
        text = trace.read_text(encoding="utf-8")
        if re.search(r"\b(?:xyz|pixel|seed)\b\s*[:=]\s*[-+\d\[]", text, re.IGNORECASE):
            errors.append("task memory contains a scene-specific literal")
    if manifest.get("global_candidate", {}).get("active") is not False:
        errors.append("single-task Global Memory candidate became active")
    return {"status": "valid" if not errors else "invalid", "errors": errors, "manifest": manifest}


__all__ = [
    "GLOBAL_CANDIDATE_SCHEMA",
    "HarnessVLAMemoryError",
    "MEMORY_MANIFEST_SCHEMA",
    "TASK_AUDIT_SCHEMA",
    "TASK_COMMAND_SCHEMA",
    "compile_harness_vla_memory",
    "verify_harness_vla_memory",
]
