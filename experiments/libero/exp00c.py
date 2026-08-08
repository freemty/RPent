# Copyright 2026 RPent Contributors

"""Exp00C: paper-aligned Harness VLA memory transfer on LIBERO-Pro."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUITE = "libero_goal_task"
REFERENCE_SEED = 0
EVALUATION_SEEDS = tuple(range(1, 6))
MAX_BOOTSTRAP_ATTEMPTS = 5
RESET_BUDGET = MAX_BOOTSTRAP_ATTEMPTS - 1
MAX_EPISODE_STEPS = 320
PROTOCOL_SCHEMA = "rpent.exp00c-protocol.v3"


@dataclass(frozen=True)
class RepresentativeTask:
    """One task selected before bootstrap for mechanism coverage."""

    task: int
    instruction: str
    mechanism: str


TASKS = (
    RepresentativeTask(0, "open the bottom drawer of the cabinet", "fixture_actuation"),
    RepresentativeTask(1, "put the plate on the stove", "pick_and_place"),
    RepresentativeTask(
        3,
        "open the top layer of the drawer and put the cream cheese inside",
        "multi_stage_composition",
    ),
    RepresentativeTask(
        5,
        "push the cream cheese to the front of the stove",
        "contact_rich_pushing",
    ),
    RepresentativeTask(
        8,
        "put the wine bottle on the plate",
        "precision_relational_placement",
    ),
)


def protocol_manifest() -> dict[str, Any]:
    """Return the immutable Exp00C protocol before any bootstrap rollout."""
    return {
        "schema": PROTOCOL_SCHEMA,
        "experiment": "exp00c",
        "suite": SUITE,
        "tasks": [asdict(task) for task in TASKS],
        "selection_policy": "five-task semantic mechanism coverage fixed before bootstrap",
        "bootstrap": {
            "reference_seed": REFERENCE_SEED,
            "max_attempts_per_task": MAX_BOOTSTRAP_ATTEMPTS,
            "reset_budget_per_task": RESET_BUDGET,
            "persistent_planner_session_across_attempts": True,
            "official_success_required_for_task_memory": True,
            "failed_attempts_retained_as_negative_evidence": True,
            "five_attempt_cap_is_experiment_choice_not_paper_claim": True,
        },
        "memory": {
            "task_audit": "semantic strategy, recovery, and failure summary JSON",
            "task_trace": "parameterized successful primitive command JSONL",
            "global_memory": "cross-task success rules and failure models",
            "literal_scene_coordinates_forbidden": True,
            "freeze_before_evaluation": True,
            "content_hash_required": True,
        },
        "evaluation": {
            "seeds": list(EVALUATION_SEEDS),
            "fresh_planner_session_per_rollout": True,
            "reset_primitive_available": False,
            "memory_read_only": True,
            "raw_bootstrap_workspace_visible": False,
            "five_seed_cap_is_experiment_choice_not_paper_claim": True,
            "reported_rollouts_if_all_tasks_ready": len(TASKS) * len(EVALUATION_SEEDS),
        },
        "success": {
            "predicate": "libero_terminated",
            "primitive_completion_is_not_task_success": True,
            "max_episode_steps": MAX_EPISODE_STEPS,
        },
    }


def validate_protocol(payload: dict[str, Any]) -> None:
    """Reject protocol drift before an expensive campaign starts."""
    if payload != protocol_manifest():
        raise ValueError("Exp00C protocol differs from the frozen manifest")
    task_ids = [task["task"] for task in payload["tasks"]]
    if len(task_ids) != 5 or len(set(task_ids)) != 5:
        raise ValueError("Exp00C requires five distinct representative tasks")
    if payload["bootstrap"]["reset_budget_per_task"] != 4:
        raise ValueError("five attempts require four bootstrap resets")
    if payload["evaluation"]["seeds"] != list(range(1, 6)):
        raise ValueError("Exp00C pilot requires held-out seeds 1-5")


def build_parser() -> argparse.ArgumentParser:
    """Build the initial protocol CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("manifest", "validate-manifest"))
    parser.add_argument("--manifest-path", type=Path)
    return parser


def main() -> int:
    """Print or validate the frozen protocol manifest."""
    args = build_parser().parse_args()
    if args.command == "manifest":
        payload = protocol_manifest()
    else:
        if args.manifest_path is None:
            raise SystemExit("validate-manifest requires --manifest-path")
        payload = json.loads(args.manifest_path.read_text())
        validate_protocol(payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
