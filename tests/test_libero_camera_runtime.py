# Copyright 2026 RPent Contributors

"""Unit tests for the lightweight LIBERO worker compatibility adapter."""

from robots.libero.camera_runtime import CameraCompatibleEnv


class _FakeEnv:
    def __init__(self):
        self.calls = 0

    def step(self, action):
        self.calls += 1
        return ({"call": self.calls}, 1.0, self.calls == 1, {"action": action})

    def reset(self):
        self.calls = 0
        return {"reset": True}


def test_terminal_transition_is_latched_until_reset():
    raw = _FakeEnv()
    env = CameraCompatibleEnv(raw)

    terminal = env.step("first")
    repeated = env.step("must-not-reach-simulator")

    assert repeated == terminal
    assert raw.calls == 1

    assert env.reset() == {"reset": True}
    env.step("after-reset")
    assert raw.calls == 1


class _FiveTupleEnv(_FakeEnv):
    def step(self, action):
        self.calls += 1
        return ({"call": self.calls}, 0.0, False, True, {"action": action})


def test_truncated_gymnasium_transition_is_latched():
    raw = _FiveTupleEnv()
    env = CameraCompatibleEnv(raw)

    terminal = env.step("first")
    assert env.step("second") == terminal
    assert raw.calls == 1
