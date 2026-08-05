---
name: project-skill
description: "Use when advising on project architecture, experiment history, codebase navigation, or research findings."
---

# rpent-robotwin — Project Knowledge

> RPent experimental workspace for reproducing Harness VLA on LIBERO-Pro and RoboTwin

## Project overview
RPent coordinates an agentic planner, frozen VLA primitives, perception services,
and trusted simulator verdicts. This workspace maintains reproducible LIBERO-Pro
and RoboTwin bring-up campaigns with pinned external runtimes.

## Experiment history
- `exp00a`: LingBot VLA / RoboTwin runtime bring-up, merged into the integration
  branch before the LIBERO control experiment.
- `exp00b`: ten independent, unscored `libero_goal_task` seed-0 episodes: one
  attempt per task, no cross-episode memory, and no episode retry. Tasks 1, 7,
  and 9 officially succeeded; seven officially failed or truncated.
- `exp00c`: paper-style LIBERO-Pro memory-transfer reproduction on tasks
  0/1/3/5/8. Each task gets one persistent seed-0 bootstrap session capped at
  five attempts; portable memory is frozen before fresh sessions on seeds 1–10.

## Key findings
- Exp00B proves the service, RGB-D, primitive, and official-verdict path can
  complete real LIBERO-Pro tasks, but 3/10 single-pass success is not reproduction
  parity and does not isolate RoboTwin as the only source of difficulty.
- Fine placement, recovery behavior, and exact simulator-action budgeting are
  the dominant observed bottlenecks.
