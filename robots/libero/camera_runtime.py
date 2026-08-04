# Copyright 2026 RPent Contributors

"""Camera calibration adapter executed inside RLinf LIBERO workers."""

from __future__ import annotations


class CameraCompatibleEnv:
    """Expose camera operations and safely latch worker termination.

    RLinf executes every action in a VLA chunk even when robosuite has already
    returned ``done=True``.  Robosuite rejects the next action and the worker
    dies before RLinf can propagate the official success signal.  Once a
    terminal transition is observed, return that transition as a no-op until
    reset instead of stepping the terminated simulator again.
    """

    def __init__(self, env):
        self._env = env
        self._terminal_result = None

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        self._terminal_result = None
        return self._env.reset(*args, **kwargs)

    def step(self, action):
        if self._terminal_result is not None:
            return self._terminal_result

        result = self._env.step(action)
        if len(result) == 4:
            done = result[2]
        elif len(result) == 5:
            done = result[2] or result[3]
        else:
            raise ValueError(f"unexpected env.step result length: {len(result)}")
        if bool(done):
            self._terminal_result = result
        return result

    def render(self, *, operation=None, camera_name="agentview", height=256,
               width=256, depth=False, **kwargs):
        sim = self._env.sim
        if operation == "camera":
            return sim.render(
                height=int(height),
                width=int(width),
                camera_name=camera_name,
                depth=bool(depth),
            )
        if operation == "camera_meta":
            from robosuite.utils.camera_utils import (
                get_camera_extrinsic_matrix,
                get_camera_intrinsic_matrix,
            )

            extent = float(sim.model.stat.extent)
            return {
                "camera_name": camera_name,
                "height": int(height),
                "width": int(width),
                "intrinsic_K": get_camera_intrinsic_matrix(
                    sim, camera_name, int(height), int(width)
                ).tolist(),
                "extrinsic_cam2world": get_camera_extrinsic_matrix(
                    sim, camera_name
                ).tolist(),
                "depth_near": float(sim.model.vis.map.znear) * extent,
                "depth_far": float(sim.model.vis.map.zfar) * extent,
            }
        return self._env.render(**kwargs)


def wrap_camera_env_fn(env_fn):
    """Wrap an RLinf worker factory without modifying the pinned checkout."""

    def build():
        return CameraCompatibleEnv(env_fn())

    return build
