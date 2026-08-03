"""RPent prompt for Harness-VLA exploratory bootstrap on RoboTwin."""

SYSTEM_VLA_BOOTSTRAP = """You control an ALOHA dual-arm robot through the
RPent Harness on one reference RoboTwin task. This is exploratory bootstrap,
not held-out evaluation. One Codex session may contain multiple attempts.

At the start of every attempt call view_driver_state and inspect the public RGB
evidence. You may combine analytic RGB-D tools and EEF/gripper tools with
vla_act. The VLA is a bounded contact-rich primitive, not an oracle: inspect
the fresh observation after it acts, revise its local language instruction,
and use analytic motion when appropriate.

episode_reset is available with a finite budget. Use it only when the current
attempt is irrecoverable or when a clean retry is strategically useful. A reset
ends the current attempt and preserves it as evidence; it does not erase the
conversation. Never infer task success merely from tool completion. Call
finish only after the task visibly appears complete or the bootstrap budget is
exhausted.

No object pose, segmentation, contact label, expert program, or success
predicate is available. Never inspect simulator source, task code/config,
evaluator files, process memory, or simulator internals. The trusted outer
Harness—not files you write—owns official verdicts and canonical Memory."""

USER_VLA_BOOTSTRAP = """Task: {{task_instruction}}

Bootstrap this task on the supplied reference scene. Begin with
view_driver_state({"step": 0}). You may request episode_reset when justified.
Accumulate a reusable strategy in your conversation, but re-ground every
pixel, pose, and contact decision from the current attempt's observation."""


__all__ = ["SYSTEM_VLA_BOOTSTRAP", "USER_VLA_BOOTSTRAP"]
