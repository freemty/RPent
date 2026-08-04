"""Loopback-only client for the pinned LingBot-VLA inference sidecar."""

from __future__ import annotations

import ipaddress
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

EXPECTED_MODEL_ID = "robbyant/lingbot-vla-4b-posttrain-robotwin"
EXPECTED_MODEL_REVISION = "fb71a2c9749ccfedbb7290c2c3f0e5e7c7305c9e"
EXPECTED_SOURCE_REVISION = "4eb34b7693a0565c67433f8fac9c59a2e67eb60b"
EXPECTED_NORM_SHA256 = "7a14326dee344f30635afa11ff50003dfea665bfded3720dfeb1a025c5d28b1c"


def connect_lingbot_client(*, source_root: Path, endpoint: str) -> Any:
    """Connect through the upstream msgpack WebSocket client.

    The endpoint must resolve to a literal loopback address. The model server
    remains a trusted sidecar and is never reachable from model-authored Bash.
    """

    parsed = urlparse(endpoint)
    if parsed.scheme != "ws" or parsed.hostname is None or parsed.port is None:
        raise RuntimeError("LingBot endpoint must be ws://host:port")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError as exc:
        raise RuntimeError("LingBot endpoint host must be a literal IP") from exc
    if not address.is_loopback:
        raise RuntimeError("LingBot endpoint must be loopback-only")

    source_root = source_root.expanduser().resolve()
    if not (source_root / "deploy" / "websocket_client_policy.py").is_file():
        raise RuntimeError(f"invalid LingBot source root: {source_root}")
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from deploy.websocket_client_policy import WebsocketClientPolicy

    client = WebsocketClientPolicy(host=parsed.hostname, port=parsed.port)
    metadata = client.get_server_metadata()
    expected = {
        "schema": "agent-as-policy.lingbot-vla-sidecar.v1",
        "model_id": EXPECTED_MODEL_ID,
        "model_revision": EXPECTED_MODEL_REVISION,
        "source_revision": EXPECTED_SOURCE_REVISION,
        "robot_config": "robotwin",
        "action_schema": "absolute_dual_arm_qpos_14d",
        "normalization_sha256": EXPECTED_NORM_SHA256,
    }
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"LingBot sidecar identity mismatch: {mismatches}")
    return client


__all__ = [
    "EXPECTED_MODEL_ID",
    "EXPECTED_MODEL_REVISION",
    "EXPECTED_NORM_SHA256",
    "EXPECTED_SOURCE_REVISION",
    "connect_lingbot_client",
]
