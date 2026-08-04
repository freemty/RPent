# Exp00A result ledger

## R1 — open_microwave, seed 100000

The first real end-to-end bring-up completed on 2026-08-05. It is plumbing
and debugging evidence, not a successful task reproduction or a parity claim.

| Field | Result |
|---|---|
| Harness result | `no_verified_success` |
| Official RoboTwin success | `false` |
| Terminal reason | `max_sim_steps_per_episode exhausted` |
| Native simulation actions | 300 |
| LingBot `vla_act` calls consumed | 3 |
| LingBot native qpos actions | 296 |
| Total physical tool calls | 7 |
| Public observations saved | 8 |
| Planner turns | 17 |
| Planner error | none |
| Task Memory produced | no |

The three consumed VLA calls executed 75, 100, and 121 qpos actions. The first
prompt asked the right arm to grasp and pull the door, but LingBot moved the
left arm toward the appliance. The second prompt continued with the left arm;
the door remained visibly closed. After analytic Cartesian approaches were
rejected near the appliance, the third prompt targeted the lower control-side
button and exhausted the 300-step safety budget without satisfying the
official predicate.

Sealed artifact hashes:

- Harness result: `47532bbda8624aa638fbac5a0ec0c720dd09199354fa83f04bd0c02587bbe050`
- Public trajectory: `ce4a433192801899d2b9b10c3e59bd76b821990adc7f9383dcec2fe7327260f1`
- Official verdict: `afbe34e15461e689c8b856394ff8edfbe1e45f625e9f21f80773e3afb5e732ac`

The next debug iteration should keep the task, seed, checkpoint, and 300-step
budget fixed. Change only the VLA prompting policy: use the benchmark-level
instruction verbatim for the first chunk, cap each call to one chunk, and
re-observe after every 25 actions. This isolates whether the failure came from
over-specific arm/contact instructions or from checkpoint/runtime parity.
