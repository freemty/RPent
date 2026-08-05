# Exp00C Harness VLA Memory Protocol

## Overview

Exp00C tests whether paper-style Harness VLA bootstrap memory transfers to fresh
LIBERO-Pro sessions. It uses five preselected `libero_goal_task` tasks covering
fixture actuation, pick-and-place, multi-stage composition, pushing, and precise
relational placement. Selection is frozen before bootstrap.

The paper defines one seed-0 reference instance per task, reset-enabled
exploration, Task Specific Memory, and held-out evaluation on seeds 1–10. It does
not specify five bootstrap rounds. Exp00C therefore records five attempts as our
fixed compute budget: one initial episode plus at most four resets.

## Bootstrap

- Run one persistent planner session per task on seed 0.
- Permit at most five attempts and four resets.
- After every primitive, record the new observation, diagnostic result, and an
  outcome class: progress, recoverable failure, or unrecoverable failure.
- Trust only `libero_terminated` for task success.
- Retain failed attempts as negative evidence.
- Produce Task Specific Memory only after an official success.

## Memory Contract

Each successful task produces two files: an audit JSON describing strategy,
recovery, and failure modes; and a command JSONL containing the successful
primitive structure. Literal pixels, poses, coordinates, and seed-specific
object locations are forbidden. Global Memory may contain only cross-task rules
and failure models supported by bootstrap evidence.

Before evaluation, hash and freeze the complete memory package. The experiment
must report the first successful attempt and whether portable memory was produced
for each task. No success means no fabricated Task Specific Memory.

## Fresh-Session Evaluation

Run seeds 1–10 in a new planner process and workspace for every rollout. Copy in
only the task-matched read-only memory package and frozen Global Memory. Do not
expose bootstrap workspaces, transcripts, literal coordinates, reset tools, or
prior conversation state. Re-ground all geometry from current RGB-D evidence.

Report success only from `libero_terminated`, along with memory hashes, session
IDs, primitive counts, VLA calls, and videos. A complete five-task evaluation is
50 held-out rollouts.

## Source

Protocol details follow the exploratory/deployment lifecycle and appendices in
the [Harness VLA paper](https://arxiv.org/html/2607.08448), especially Sections
2.2, A, C.2, and E.3–E.5.
