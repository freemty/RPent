# Exp00B: LIBERO-Pro 10-scene diagnostic

This branch runs the original single-pass Harness VLA LIBERO-Pro diagnostic:
`libero_goal_task`, tasks 0–9, seed 0. Every task gets one independent episode.
There is no cross-episode memory and no episode restart or retry. Multiple
actions inside an episode are normal execution steps, not retries.

The resulting ten attempts are diagnostic and are not counted as an evaluation
score. A larger evaluation must be recorded as a separate setting.
Each episode uses the RLinf LIBERO Goal Pi0/Pi0.5 action horizon of 320; the
server clips the final VLA chunk at that exact simulator-action budget.

This distinction matters: the ten-scene run validates the runtime and records a
single-pass baseline, but it is not a LIBERO-Pro benchmark result.

Run the immutable asset checks and simulator resets with:

```bash
python -m experiments.libero.exp00b preflight --hash-checkpoint
python -m experiments.libero.exp00b reset-smoke
```

After `sam3.pt` is present, start the shared frozen Pi0.5/SAM3 services and run
one diagnostic scene with the Codex planner:

```bash
python -m experiments.libero.exp00b run-support \
  --tasks 0 --gpu 1 \
  --output-root /data1/ybyang/harness-vla/exp00b-runs/smoke-t00
```

Omit `--tasks` to run all ten scenes sequentially. A zero process exit
only means the harness completed; the trusted episode artifacts and official
termination signal determine task success.

Aggregate existing episode ledgers (including runs split across roots) with:

```bash
python -m experiments.libero.exp00b summarize-support \
  --scene-dirs /path/to/libero_goal_task-t*-s0 \
  --report-path /path/to/support-summary.json
```

The summary keeps the historical support schema name for compatibility. The
actual setting is one attempt per task, without cross-episode memory or retry.

The defaults point to the already-downloaded, revision-pinned runtime under
`/data1/ybyang/harness-vla/exp01a`. Downloads and package repairs should use
`HF_ENDPOINT=https://hf-mirror.com` and the Tsinghua PyPI index.
