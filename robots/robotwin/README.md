# RoboTwin analytic adapter

This adapter exposes an externally owned, privilege-clean RoboTwin episode to
RPent. The caller supplies a `RobotTwinBridge`; RPent does not import or own the
simulator. Inspection tools do not mutate state. Every physical tool returns a
fresh observation through the bridge.

Registered physical tools are `move_to`, `move_pose`, `set_gripper`, and
`release`. The toolkit intentionally does not register `pi0_pick`,
`pi0_doubled`, `vla_act`, or another learned VLA primitive.
