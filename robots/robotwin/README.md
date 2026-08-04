# RoboTwin analytic adapter

This integration exposes an externally owned, privilege-clean RoboTwin episode
to RPent. The simulator owner implements
`rpent.harnesses.robotwin.RobotTwinEnvironmentPort`; RPent never imports the
simulator, benchmark compiler, evaluator, or live environment object.

RPent owns the agent-facing Harness behavior:

- analytic inspection and physical-tool bridges;
- one persistent planner session across reset-bounded Bootstrap attempts;
- LingBot-VLA preprocessing, chunk orchestration, and lossless receipts;
- successful-attempt Task Memory compilation and read-only evaluation injection;
- Bootstrap and frozen-memory evaluation loops.

The external control plane still owns task/seed selection, the neutral
environment port, the sole official predicate, artifact sealing, replay, and
independent evaluation. Inspection tools do not mutate state. Every physical
tool returns a fresh observation through the bridge.

Registered physical tools are `move_to`, `move_pose`, `set_gripper`, and
`release`. The toolkit intentionally does not register `pi0_pick`,
`pi0_doubled`, `vla_act`, or another learned VLA primitive.

`RobotTwinVLAToolkit` is a separately named matched condition. It retains the
analytic tools and adds only `vla_act`. RPent maps public RGB plus the 14D joint
state to the frozen model contract, while the environment port validates a
state token and executes each native qpos action. The Harness never receives
simulator object state, task predicate, or expert program.
