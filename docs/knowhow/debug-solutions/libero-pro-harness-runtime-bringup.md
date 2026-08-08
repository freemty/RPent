# LIBERO-Pro Harness Runtime Bring-up

> Reproduce a pinned Harness VLA support sweep without mistaking network, runtime, horizon, or process-exit failures for task outcomes.

## Problem

The LIBERO-Pro Harness VLA reproduction initially failed before trustworthy robot
actions were recorded. Downloads were unreliable on the domestic network, the
planner interpreter could not import simulator dependencies, the pinned RLinf
environment lacked RPent camera methods, and later runs ended with broken pipes
instead of an official LIBERO verdict. A zero runner exit code also only meant the
planner finished; it did not mean the task succeeded.

## Cause

- Hugging Face and PyPI routes were slow or unreliable from China.
- Resolving a virtualenv Python symlink selected the bare base interpreter and
  lost the virtualenv's site-packages.
- The pinned RLinf worker exposed neither calibrated camera rendering nor camera
  metadata; NumPy calibration arrays were also not JSON serializable.
- Setting robosuite's raw horizon equal to RLinf's action budget was wrong. RLinf
  executes 15 settling actions during reset before resetting its own counter, so
  robosuite terminated 15 evaluated actions early.
- RLinf continued through a VLA chunk after `done=True`, causing robosuite to
  reject the next action with `ValueError: executing action in terminated episode`.
- Runner return codes did not encode `libero_terminated` or truncation.

## Solution

1. Use `HF_ENDPOINT=https://hf-mirror.com`, the Tsinghua PyPI index, and
   ModelScope as interchangeable domestic sources. Pin every source revision and
   verify large checkpoints by byte size and SHA-256 before running offline.
2. Pass a dedicated `--service-python` for env/VLA/SAM services. Preserve its
   virtualenv path with `abspath(expanduser(...))`; do not call `Path.resolve()`.
3. Wrap each RLinf worker with `CameraCompatibleEnv`. Route RGB-D rendering and
   camera calibration through the existing worker render channel, and convert
   intrinsic/extrinsic matrices to lists before RPC serialization.
4. Use the upstream LIBERO Goal Pi0/Pi0.5 budget of 320 simulator actions. Leave
   robosuite's native horizon independent, and clip the final VLA chunk to the
   exact remaining RLinf action budget.
5. Latch the first terminal worker transition. Remaining actions in the same
   chunk become no-ops, preserving the official success signal instead of
   crashing the worker.
6. Derive verdicts from append-only `states.json`: any `libero_terminated=true`
   is `official_success`; otherwise a trusted truncation is `official_failure`.
   Treat a missing ledger as a runtime error.

## Commands

```bash
export HF_ENDPOINT=https://hf-mirror.com
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b \
  preflight --hash-checkpoint
PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b reset-smoke

PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b run-support \
  --tasks 0 1 2 3 4 5 6 7 8 9 --gpu 1 \
  --output-root /data1/ybyang/harness-vla/exp00b-runs/support

PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b summarize-support \
  --scene-dirs /data1/ybyang/harness-vla/exp00b-runs/support/libero_goal_task-t*-s0 \
  --report-path /data1/ybyang/harness-vla/exp00b-runs/support-summary.json

PYTHONPATH=. .venv/bin/pytest -q
.venv/bin/ruff check .
```

## Notes

- Date: 2026-08-05
- Environment: local Linux workstation, multi-GPU, LIBERO-Pro on GPU 1
- Pinned checkpoint: `RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT`
- Exp00B support result: Tasks 1, 7, and 9 officially succeeded; seven tasks
  officially failed or truncated. This is an unscored seed-0 support diagnostic,
  not a paper result. A reportable evaluation requires frozen task-specific
  memory and fresh seeds 1 through 10.

## Agent-side primitives and bounded stalls (2026-08-05)

### Problem

Exp00C trajectories that needed `move_pose` or `rotate_pitch` could fail with
`No module named 'scipy'`. Low cabinet approaches could also consume most of the
episode while the Cartesian target error stopped improving. Calling the latter
an “IK stall” was imprecise: these primitives drive robosuite OSC with repeated
Cartesian delta actions; they do not run a path-planning IK solver.

### Cause

- SciPy existed in the pinned VLA service environment but not in RPent's planner
  `.venv`. Primitives execute on the planner side, and `scipy` was not declared
  by the LIBERO optional dependency.
- `move_to` and `move_pose` only stopped at tolerance or `max_steps`. A fixed
  orientation, joint limit, cabinet contact, or wrist collision could therefore
  leave the controller making negligible progress until the action budget ended.
- Preflight checked the service/checkpoint path but not planner-side orientation
  dependencies.

### Solution

1. Add `scipy>=1.10` to the LIBERO dependency set and install through the
   configured domestic PyPI mirror.
2. Make preflight import `scipy.spatial.transform.Rotation` from the planner
   interpreter and fail when orientation primitives are unavailable.
3. Give `move_to` and `move_pose` a rolling progress window. Return
   `stalled=true`, accurate `steps_used`, and a recovery hint when the error no
   longer decreases. The detector does not make an unreachable pose reachable;
   it converts budget exhaustion into an observable, recoverable outcome.
4. Tell the bootstrap planner to re-localize and change waypoint/orientation
   after a stall instead of repeating the same command.

### Corrected Exp00C rerun

The affected Task 0/1/5 subset was rerun with seed 0 and the same five-attempt
bootstrap cap. Results must be read from each new bootstrap row, not from copied
memory files:

| Task | New result | Interpretation |
| --- | --- | --- |
| 0 | 0/5; no new memory | Two attempts partially opened the drawer, but contact was not maintained to the official threshold. |
| 1 | success on attempt 2; memory written | Plate rim grasp, center re-localization, stove alignment, and release terminated officially. |
| 5 | 0/5; no new memory | Push direction/contact and goal-region interpretation remained unstable; the final attempt exhausted the horizon. |

There were zero SciPy import failures. Task 0 produced four bounded stall reports
(65, 17, 29, and 12 control steps), and the planner changed its recovery rather
than repeating the same primitive. Task 1 and Task 5 showed no primitive stall.
The remaining failures are therefore policy/contact/horizon failures, not
evidence that the SciPy or stall fixes failed.

The campaign copied an older memory package as input, so old Task 5 memory is
still present in its manifest even though the corrected Task 5 bootstrap row has
`memory_ready=false`. Do not count file presence as corrected-run success, and do
not combine old and corrected runs into a single clean success rate. A rigorous
post-fix baseline requires rerunning all five tasks under one frozen runtime.

### Commands

```bash
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  .venv/bin/pip install 'scipy>=1.10'

PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b \
  preflight --hash-checkpoint

HF_ENDPOINT=https://hf-mirror.com \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00c_runtime run-campaign \
  --tasks 0 1 5 --bootstrap-only \
  --initial-memory-root \
    /data1/ybyang/harness-vla/exp00c-runs/20260805-five-task-bootstrap-supplement-v1/memory \
  --gpu 1 --reasoning-effort medium --max-turns 100 \
  --planner-timeout-s 1800 --bootstrap-timeout-s 7200 \
  --output-root \
    /data1/ybyang/harness-vla/exp00c-runs/20260805-corrected-t00-t01-t05-rerun-v2

PYTHONPATH=. .venv/bin/pytest -q
```

Corrected campaign artifact:
`/data1/ybyang/harness-vla/exp00c-runs/20260805-corrected-t00-t01-t05-rerun-v2/campaign-result.json`.
