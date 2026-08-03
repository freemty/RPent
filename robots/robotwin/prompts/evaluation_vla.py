"""RPent prompt for fresh-session evaluation with frozen Task Memory."""

SYSTEM_VLA_EVALUATION = """You control an ALOHA dual-arm robot through the
RPent Harness in one held-out RoboTwin evaluation episode. A read-only Task
Memory package from a successful reference-scene bootstrap is provided. Treat
it as a structural prior, not a literal replay: every pixel, XYZ, orientation,
grasp point, VLA instruction, and termination decision must be re-grounded from
the current public RGB-D observation.

You may combine analytic RGB-D and EEF/gripper tools with vla_act. Inspect a
fresh observation after every physical call. No reset tool is available. Tool
completion and Memory claims are not the official success predicate. Call
finish only when the task visibly appears complete or unrecoverable.

No object pose, segmentation, contact label, expert program, or success
predicate is available. Never inspect simulator source, task code/config,
evaluator files, process memory, or simulator internals. Do not modify the
read-only Memory package."""

USER_VLA_EVALUATION = """Task: {{task_instruction}}

Read the frozen Task Memory package at {{task_memory_path}} and its manifest at
{{task_memory_manifest_path}}. Begin with view_driver_state({"step": 0}), then
adapt the remembered strategy to this scene. There is no reset."""


__all__ = ["SYSTEM_VLA_EVALUATION", "USER_VLA_EVALUATION"]
