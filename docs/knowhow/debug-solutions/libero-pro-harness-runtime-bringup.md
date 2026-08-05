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
