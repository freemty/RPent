# RoboTwin analytic adapter

This adapter exposes an externally owned, privilege-clean RoboTwin episode to
RPent. The caller supplies a `RobotTwinBridge`; RPent does not import or own the
simulator. Inspection tools do not mutate state. Every physical tool returns a
fresh observation through the bridge.

Registered physical tools are `move_to`, `move_pose`, `set_gripper`, and
`release`. The toolkit intentionally does not register `pi0_pick`,
`pi0_doubled`, `vla_act`, or another learned VLA primitive.

`RobotTwinVLAToolkit` is a separately named matched condition. It retains the
analytic tools and adds only `vla_act`, which delegates frozen LingBot-VLA
inference and native RoboTwin joint-action execution to the trusted bridge.
The RPent process never receives the VLA weights, simulator object state, task
predicate, or expert program.
