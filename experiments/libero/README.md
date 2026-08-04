# Exp00B: LIBERO-Pro 10-scene diagnostic

This branch uses one complete Harness VLA LIBERO-Pro cell:
`libero_goal_task`, tasks 0–9. The initial ten scenes are seed 0 support
episodes. They may create task-specific memory but are never counted as an
evaluation score. A paper-protocol evaluation is the corresponding 100 held-out
episodes (10 tasks × seeds 1–10), with a fresh episode for each seed.
Each episode uses the RLinf LIBERO Goal Pi0/Pi0.5 action horizon of 320; the
server clips the final VLA chunk at that exact simulator-action budget.

This distinction matters: a successful ten-scene seed-0 pilot validates the
runtime and memory-building path, but is not a LIBERO-Pro success-rate result.

Run the immutable asset checks and simulator resets with:

```bash
python -m experiments.libero.exp00b preflight --hash-checkpoint
python -m experiments.libero.exp00b reset-smoke
```

After `sam3.pt` is present, start the shared frozen Pi0.5/SAM3 services and run
one diagnostic support scene with the Codex planner:

```bash
python -m experiments.libero.exp00b run-support \
  --tasks 0 --gpu 1 \
  --output-root /data1/ybyang/harness-vla/exp00b-runs/smoke-t00
```

Omit `--tasks` to run all ten support scenes sequentially. A zero process exit
only means the harness completed; the trusted episode artifacts and official
termination signal determine task success.

Aggregate existing episode ledgers (including runs split across roots) with:

```bash
python -m experiments.libero.exp00b summarize-support \
  --scene-dirs /path/to/libero_goal_task-t*-s0 \
  --report-path /path/to/support-summary.json
```

The summary labels seed 0 as support-only and never presents its diagnostic
success fraction as a benchmark score.

The defaults point to the already-downloaded, revision-pinned runtime under
`/data1/ybyang/harness-vla/exp01a`. Downloads and package repairs should use
`HF_ENDPOINT=https://hf-mirror.com` and the Tsinghua PyPI index.
