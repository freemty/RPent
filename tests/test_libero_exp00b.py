# Copyright 2026 RPent Contributors

from experiments.libero.exp00b import (
    EVALUATION_SEEDS,
    MAX_EPISODE_STEPS,
    SUITE,
    _verdict_from_states,
    evaluation_matrix,
    summarize_support,
    support_matrix,
    trajectory_video_source,
)


def test_support_matrix_is_one_complete_unscored_cell() -> None:
    scenes = support_matrix()
    assert len(scenes) == 10
    assert {scene.task for scene in scenes} == set(range(10))
    assert {scene.seed for scene in scenes} == {0}
    assert {scene.suite for scene in scenes} == {SUITE}
    assert not any(scene.scored for scene in scenes)
    assert {scene.max_episode_steps for scene in scenes} == {320}
    assert MAX_EPISODE_STEPS == 320


def test_evaluation_matrix_is_held_out_and_scored() -> None:
    scenes = evaluation_matrix()
    assert len(scenes) == 100
    assert {scene.task for scene in scenes} == set(range(10))
    assert {scene.seed for scene in scenes} == set(EVALUATION_SEEDS)
    assert all(scene.scored for scene in scenes)
    assert not ({scene.seed for scene in support_matrix()} & {scene.seed for scene in scenes})


def test_state_verdict_prefers_official_success_over_later_truncation() -> None:
    verdict = _verdict_from_states(
        [
            {"step_idx": 0, "libero_terminated": False, "episode_truncated": False},
            {"step_idx": 1, "libero_terminated": True, "episode_truncated": True},
        ]
    )
    assert verdict == {
        "verdict": "official_success",
        "official_success": True,
        "episode_truncated": True,
        "driver_states": 2,
        "final_step_idx": 1,
    }


def test_state_verdict_reports_official_failure_at_horizon() -> None:
    verdict = _verdict_from_states(
        [{"step_idx": 3, "libero_terminated": False, "episode_truncated": True}]
    )
    assert verdict["verdict"] == "official_failure"
    assert not verdict["official_success"]


def test_support_summary_rejects_duplicate_task_matrix(tmp_path) -> None:
    scene = tmp_path / "libero_goal_task-t00-s0"
    scene.mkdir()
    (scene / "states.json").write_text(
        '[{"step_idx": 0, "libero_terminated": true, '
        '"episode_truncated": false}]'
    )

    summary = summarize_support([scene] * 10)

    assert summary["status"] == "partial"
    assert summary["completed_scenes"] == 10


def test_trajectory_video_prefers_continuous_episode(tmp_path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images/image_00.png").write_bytes(b"frame")
    episode = tmp_path / "episode.mp4"
    episode.write_bytes(b"video")

    assert trajectory_video_source(tmp_path) == ("continuous_episode", episode)


def test_trajectory_video_labels_state_frame_fallback(tmp_path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images/image_00.png").write_bytes(b"frame")

    kind, source = trajectory_video_source(tmp_path)

    assert kind == "step_replay"
    assert source == tmp_path / "images/image_%02d.png"
