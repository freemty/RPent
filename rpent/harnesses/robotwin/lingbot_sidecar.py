"""Launch the pinned LingBot-VLA policy on a loopback WebSocket endpoint."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--norm-path", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--use-length", type=int, default=25)
    parser.add_argument("--num-denoising-steps", type=int, default=10)
    args = parser.parse_args()

    if not 1 <= args.use_length <= 50:
        raise SystemExit("--use-length must be in [1,50]")
    if not 1 <= args.num_denoising_steps <= 50:
        raise SystemExit("--num-denoising-steps must be in [1,50]")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    source_root = args.source_root.expanduser().resolve()
    model_root = args.model_root.expanduser().resolve()
    norm_path = args.norm_path.expanduser().resolve()
    for required in (
        source_root / "deploy" / "lingbot_vla_policy.py",
        model_root / "config.json",
        model_root / "lingbotvla_cli.yaml",
        model_root / "model.safetensors",
        norm_path,
    ):
        if not required.is_file():
            raise SystemExit(f"missing LingBot runtime asset: {required}")

    os.chdir(source_root)
    sys.path.insert(0, str(source_root))
    from deploy.lingbot_vla_policy import LingbotVLAServer
    from deploy.websocket_policy_server import WebsocketPolicyServer

    policy = LingbotVLAServer(
        str(model_root),
        use_length=args.use_length,
        robot_norm_path=str(norm_path),
        num_denoising_step=args.num_denoising_steps,
        use_compile=False,
    )
    metadata = {
        "schema": "agent-as-policy.lingbot-vla-sidecar.v1",
        "model_id": "robbyant/lingbot-vla-4b-posttrain-robotwin",
        "model_revision": "fb71a2c9749ccfedbb7290c2c3f0e5e7c7305c9e",
        "source_revision": "4eb34b7693a0565c67433f8fac9c59a2e67eb60b",
        "robot_config": "robotwin",
        "action_schema": "absolute_dual_arm_qpos_14d",
        "action_chunk_length": args.use_length,
        "num_denoising_steps": args.num_denoising_steps,
        "precision": "bfloat16",
        "normalization": "bounds_99",
        "normalization_sha256": _sha256(norm_path),
        "model_safetensors_sha256": _sha256(model_root / "model.safetensors"),
    }
    WebsocketPolicyServer(
        policy,
        host="127.0.0.1",
        port=args.port,
        metadata=metadata,
    ).serve_forever()


if __name__ == "__main__":
    _main()

