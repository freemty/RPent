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
- `exp00c`: paper-inspired LIBERO-Pro memory-transfer pilot on tasks 0/1/3/5/8.
  Each task gets one persistent seed-0 bootstrap session capped at five attempts;
  portable memory is frozen before fresh sessions on seeds 1–5. The first
  two-task run produced Task 1 Memory on attempt 4; Task 3 exhausted all five
  attempts without official success, so no Task 3 Memory was fabricated. The
  supplemental bootstrap produced Task 5 and Task 8 Memory, but it exposed a
  missing planner-side SciPy dependency and unbounded Cartesian-controller
  stalls. After fixing both runtime paths, the affected Task 0/1/5 subset was
  rerun: Task 1 succeeded on attempt 2; Tasks 0 and 5 exhausted five attempts.
  This corrected subset is 1/3 and must not be combined with inherited old memory
  files as a clean post-fix success rate.

## Key findings
- Exp00B proves the service, RGB-D, primitive, and official-verdict path can
  complete real LIBERO-Pro tasks, but 3/10 single-pass success is not reproduction
  parity and does not isolate RoboTwin as the only source of difficulty.
- Fine placement, recovery behavior, and exact simulator-action budgeting are
  the dominant observed bottlenecks.
- The former “IK stall” is a fixed-orientation OSC reachability/contact stall,
  not evidence of a failing path-planning IK solver. Bounded stall detection now
  exposes the condition early but does not solve the underlying reachability.
- Post-fix Task 0/5 failures are dominated by contact retention, push-direction
  grounding, goal-region interpretation, and horizon use. A clean scientific
  comparison still requires all five bootstrap tasks to run under one frozen
  corrected runtime before fresh-session evaluation.
