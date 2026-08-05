# Exp00B Viewer

## Overview

The Viewer shows the original ten-task seed-0 baseline. Each task gets exactly
one episode, with no cross-episode memory and no episode restart or retry. An
episode can contain multiple action steps; those steps are not retries.

The Viewer reads `states.json`, images, videos, and run JSON. Environment success
and Agent output remain separate. The displayed 3/10 is the result of these ten
single attempts, not a benchmark score.

## Prerequisites

- Install RPent in the repository virtualenv: `.venv/bin/pip install -e ".[full]"`.
- Generate the Exp00B summary with `summarize-support`.
- Keep the referenced run directories available; the summary stores their paths.

## Start the Viewer

```bash
PYTHONPATH=. .venv/bin/python -m viewer.app \
  --summary /data1/ybyang/harness-vla/exp00b-runs/\
20260805-goal-task-support-summary.json \
  --host 127.0.0.1 --port 5001
```

Open `http://127.0.0.1:5001`. Select a task or use the left/right arrow keys.
Each run shows its video, steps, RGB frames, command, result, state, and run JSON.

Set `RPENT_EXP00B_SUMMARY=/path/to/summary.json` to change the default campaign
without passing `--summary`.

## Compile Videos

```bash
PYTHONPATH=. .venv/bin/python -m experiments.libero.exp00b compile-videos \
  --summary-path /path/to/support-summary.json
```

The command writes `trajectory.mp4` and `trajectory-video.json` into every run
directory. Existing `episode.mp4` files are copied without re-encoding. If a run
has only saved state images, it produces a 1 FPS step replay and labels it as
non-continuous in the Viewer. Pass `--overwrite` to rebuild existing outputs.

## Results

- `official_success`: a state has `libero_terminated=true`.
- `official_failure`: no success state exists and the episode is truncated.
- `runtime_incomplete`: neither signal exists; do not score the run.
- `summary match`: the state-derived result matches the summary file.

This page describes only the single-pass baseline. Any later memory or retry
setting must be reported as a separate experiment.

## UI Template

The Viewer uses the repository default stylesheet, `viewer/static/rpent-ui.css`.
It follows the Agent-as-Policy Viewer layout: black top bar, white canvas, compact
status rows, thin borders, and monospace technical labels. New local viewers
should load this stylesheet before their page-specific CSS. See
`docs/guides/frontend-template.md`.

## Security and Troubleshooting

The server is read-only. It serves allowed files only from each run directory.
For a 404, check the summary path and each `output_dir`. Task 0 has no video; its
steps and images still load.
