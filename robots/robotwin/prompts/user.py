"""Default single-attempt user prompt for RoboTwin."""

USER = """Task: {{task_instruction}}

This is one attempt with no reset. Begin with view_driver_state({"step": 0}),
localize through RGB-D and back_project, then act through analytic robot tools.
Call finish when done or unrecoverable."""
