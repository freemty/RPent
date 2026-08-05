# Copyright 2026 RPent Contributors

from experiments.libero.exp00c import (
    EVALUATION_SEEDS,
    MAX_BOOTSTRAP_ATTEMPTS,
    RESET_BUDGET,
    TASKS,
    protocol_manifest,
    validate_protocol,
)


def test_exp00c_freezes_five_mechanism_stratified_tasks() -> None:
    assert len(TASKS) == 5
    assert len({task.task for task in TASKS}) == 5
    assert len({task.mechanism for task in TASKS}) == 5
    assert {task.task for task in TASKS} == {0, 1, 3, 5, 8}


def test_exp00c_has_five_attempts_but_only_four_resets() -> None:
    payload = protocol_manifest()

    assert MAX_BOOTSTRAP_ATTEMPTS == 5
    assert RESET_BUDGET == 4
    assert payload["bootstrap"]["persistent_planner_session_across_attempts"]
    assert payload["bootstrap"]["five_attempt_cap_is_experiment_choice_not_paper_claim"]


def test_exp00c_evaluation_is_fresh_frozen_and_held_out() -> None:
    evaluation = protocol_manifest()["evaluation"]

    assert EVALUATION_SEEDS == tuple(range(1, 11))
    assert evaluation["reported_rollouts_if_all_tasks_ready"] == 50
    assert evaluation["fresh_planner_session_per_rollout"]
    assert not evaluation["reset_primitive_available"]
    assert evaluation["memory_read_only"]
    assert not evaluation["raw_bootstrap_workspace_visible"]


def test_exp00c_manifest_validates_exactly() -> None:
    validate_protocol(protocol_manifest())
