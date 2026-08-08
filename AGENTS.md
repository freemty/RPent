# Repository Guidelines

## Project Structure & Module Organization

Core framework code lives in `rpent/`; environment-specific integrations and
primitives live in `robots/libero/` and `robots/robotwin/`. Reproducible campaign
entry points belong in `experiments/<environment>/`. Tests mirror these areas in
`tests/`. Sphinx sources are under `docs/source-en/` and `docs/source-zh/`.
Treat `resources/`, model checkpoints, videos, and run outputs as local artifacts;
they are not source code and should not be committed.

## Build, Test, and Development Commands

```bash
python -m venv .venv
.venv/bin/pip install -e ".[full]"
PYTHONPATH=. .venv/bin/pytest -q
.venv/bin/ruff check .
```

The editable install exposes the `rpent` CLI. Run a focused simulator task with,
for example, `rpent --env libero --suite libero_goal_task --task 1 --seed 0`.
For the pinned LIBERO-Pro diagnostic, start with
`python -m experiments.libero.exp00b preflight --hash-checkpoint`.

## Coding Style & Naming Conventions

Use Python 3.10–3.12, four-space indentation, double quotes, and an 88-column
target. Ruff enforces imports, modernization, performance checks, and Google-style
docstring rules configured in `pyproject.toml`. Use `snake_case` for modules,
functions, and variables; `PascalCase` for classes; and descriptive experiment
IDs such as `exp00b`. Keep heavy simulator and GPU imports lazy where practical.

## Testing Guidelines

Pytest is the test runner. Name files `test_*.py` and tests `test_<behavior>`.
Add regression tests for runtime contracts, action/termination semantics, and
experiment manifests. Run the full suite before opening a PR; use a focused path
while iterating, such as `PYTHONPATH=. .venv/bin/pytest -q tests/test_libero_exp00b.py`.

## Commit & Pull Request Guidelines

History follows Conventional Commit-style subjects: `feat(robotwin): ...`,
`fix: ...`, `test(robotwin): ...`, and `exp: ...`. Keep commits scoped and
imperative. Use `codex/<topic>` branches for Codex work. PRs should explain the
motivation, list verification commands, link relevant issues or experiment
artifacts, and include screenshots or videos for dashboard/robot behavior changes.
Never commit API keys, checkpoints, virtual environments, or generated rollouts.

## Agent-Specific Instructions

Read `.agents/skills/project-skill/SKILL.md` before advising on architecture or
experiment history. Preserve unrelated working-tree changes and use pinned runtime
revisions for scientific comparisons.

## Guides

- `docs/guides/exp00b-viewer.md` — inspect normalized LIBERO-Pro support results,
  trusted verdicts, trajectories, and media artifacts
- `docs/guides/frontend-template.md` — default RPent Viewer layout and CSS rules

## Specs

- `docs/specs/exp00c-harness-vla-memory-protocol.md` — frozen five-task pilot
  bootstrap, memory, and fresh-session evaluation contract

## Knowhow

- `docs/knowhow/infrastructure/` — servers, networking, disks, and GPUs
- `docs/knowhow/toolchain/` — Python, package managers, and framework setup
- `docs/knowhow/debug-solutions/` — investigated failures and verified fixes
- `docs/knowhow/runbooks/` — repeatable operational procedures
