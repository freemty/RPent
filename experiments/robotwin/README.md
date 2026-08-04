# Experiment 00A: one RoboTwin task

This branch keeps the smallest real Harness VLA reproduction: one
`open_microwave` Bootstrap job using the pinned RoboTwin 2.0 runtime and the
public RoboTwin-post-trained LingBot-VLA checkpoint. It is bring-up evidence,
not a paper-parity claim or a benchmark result.

The experiment deliberately composes three separately owned pieces:

- `agent-as-policy` owns the neutral live RoboTwin session and official verdict;
- RPent owns the planner, Harness tools, Bootstrap attempts, and Task Memory;
- a loopback-only sidecar owns frozen LingBot-VLA inference.

Run preflight with the same Python that will own the simulator:

```bash
/data1/ybyang/envs/robotwin-capx/bin/python -m experiments.robotwin.exp00a preflight \
  --robotwin-root /home/ybyang/code/projects/RoboTwin-pinned-c3ddfa8 \
  --control-plane-root /home/ybyang/code/projects/agent-as-policy \
  --lingbot-source /data1/ybyang/harness-vla/sources/lingbot-vla-4eb34b7693a0565c67433f8fac9c59a2e67eb60b \
  --lingbot-model /data1/ybyang/huggingface/harness-vla/lingbot-vla-4b-posttrain-robotwin \
  --norm-path /path/to/robotwin-normalization.json \
  --lingbot-python /home/ybyang/miniconda3/envs/lingbot-vla/bin/python
```

Replace `preflight` with `bootstrap` after every check passes. Use a fresh
`--output-root` for each attempt; the runner refuses to overwrite evidence.

The initial task is fixed intentionally. Its instruction is `Use one arm to
open the microwave.` and its default build seed is `100000`. Expanding the task
set or changing the prompt/action semantics creates a later experiment rather
than silently changing 00A.
