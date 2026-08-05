# Experiment Summary

Cross-experiment flight recorder. One row per experiment.

| Exp ID | Motivation | Status | Key Finding |
|--------|-----------|--------|-------------|
| exp00b | Establish a basic LIBERO-Pro Goal baseline before attributing failures to RoboTwin difficulty | Complete single-pass diagnostic; not scored | One seed-0 episode per task, no cross-episode memory or retry; 3/10 official successes (Tasks 1, 7, 9) |
| exp00c | Test paper-style Harness VLA memory transfer on five representative LIBERO-Pro Goal tasks | Protocol frozen; implementation in progress | Up to five seed-0 bootstrap attempts per task, then fresh-session evaluation on seeds 1–10 with frozen memory |
