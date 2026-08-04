"""LingBot-VLA adapter and RPent bridge over the neutral RoboTwin port."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Protocol

from .bridge import RPentRoboTwinBridge
from .contracts import RobotTwinEnvironmentPort


VLA_RECEIPT_SCHEMA = "rpent.robotwin-lingbot-vla-receipt.v1"


class LingBotClient(Protocol):
    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def reset(self, robo_name: str) -> None: ...

    def get_server_metadata(self) -> Mapping[str, Any]: ...


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(type(value).__name__)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            _jsonable(value),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class LingBotVLAExecutor:
    """Map neutral public sensor state to bounded native joint chunks."""

    def __init__(
        self,
        *,
        runtime: RobotTwinEnvironmentPort,
        client: LingBotClient,
        expected_chunk_length: int = 25,
    ) -> None:
        if not 1 <= expected_chunk_length <= 50:
            raise ValueError("expected_chunk_length must be in [1,50]")
        self.runtime = runtime
        self.client = client
        self.expected_chunk_length = expected_chunk_length
        self.client.reset("robotwin")

    @staticmethod
    def _validate_prompt(prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("VLA prompt must be non-empty")
        prompt = " ".join(prompt.split())
        if len(prompt) > 240:
            raise ValueError("VLA prompt exceeds 240 characters")
        return prompt

    def _model_observation(
        self, prompt: str
    ) -> tuple[dict[str, Any], dict[str, str], str]:
        import numpy as np

        state = self.runtime.capture_native_control_state()
        cameras = state.get("cameras")
        joints = state.get("joint_position_14d")
        state_token = state.get("state_token")
        if not isinstance(cameras, Mapping) or not isinstance(state_token, str):
            raise RuntimeError("native control state lacks cameras or state token")
        camera_map = {
            "observation.images.cam_high": "head_camera",
            "observation.images.cam_left_wrist": "left_camera",
            "observation.images.cam_right_wrist": "right_camera",
        }
        payload: dict[str, Any] = {"task": prompt}
        hashes: dict[str, str] = {}
        for model_key, camera_name in camera_map.items():
            if camera_name not in cameras:
                raise RuntimeError(f"LingBot input camera missing: {camera_name}")
            rgb = np.asarray(cameras[camera_name])
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise RuntimeError(f"LingBot input RGB shape invalid: {camera_name}")
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            payload[model_key] = rgb
            hashes[model_key] = _sha256_bytes(rgb.tobytes())
        joint_state = np.asarray(joints, dtype=np.float32)
        if joint_state.shape != (14,) or not np.isfinite(joint_state).all():
            raise RuntimeError(
                f"LingBot input state must be finite 14D, got {joint_state.shape}"
            )
        payload["observation.state"] = joint_state
        hashes["observation.state"] = _sha256_bytes(
            joint_state.astype("<f4", copy=False).tobytes()
        )
        return payload, hashes, state_token

    def execute(
        self,
        *,
        prompt: str,
        max_chunks: int,
        observation_id: str,
        receipt_index: int,
    ) -> dict[str, Any]:
        import numpy as np

        prompt = self._validate_prompt(prompt)
        if (
            isinstance(max_chunks, bool)
            or not isinstance(max_chunks, int)
            or not 1 <= max_chunks <= 12
        ):
            raise ValueError("max_chunks must be an integer in [1,12]")
        if self.runtime.is_terminal:
            raise RuntimeError("episode is terminal before vla_act")
        receipt_path = (
            self.runtime.output_root
            / "receipts"
            / f"vla-action-{receipt_index:04d}.json"
        )
        if receipt_path.exists():
            raise RuntimeError(f"refusing to overwrite VLA receipt: {receipt_path}")

        started = time.time()
        chunks: list[dict[str, Any]] = []
        native_action_count = 0
        for chunk_index in range(max_chunks):
            model_observation, input_hashes, state_token = self._model_observation(prompt)
            infer_started = time.time()
            response = self.client.infer(model_observation)
            infer_elapsed = time.time() - infer_started
            if not isinstance(response, Mapping) or "action" not in response:
                raise RuntimeError("LingBot response lacks action chunk")
            actions = np.asarray(response["action"], dtype=np.float64)
            expected_shape = (self.expected_chunk_length, 14)
            if actions.shape != expected_shape or not np.isfinite(actions).all():
                raise RuntimeError(
                    f"LingBot action chunk must be finite {expected_shape}, got {actions.shape}"
                )

            traces: list[dict[str, Any]] = []
            for action_index, action in enumerate(actions):
                native_receipt = self.runtime.execute_native_control(
                    action_space="absolute_dual_arm_qpos_14d",
                    values=action,
                    expected_state_token=state_token,
                )
                state_token = str(native_receipt["state_token_after"])
                native_action_count += 1
                traces.append({"index": action_index, **dict(native_receipt)})
                if self.runtime.is_terminal:
                    break
            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "input_hashes": input_hashes,
                    "inference_elapsed_s": round(infer_elapsed, 6),
                    "server_timing": _jsonable(response.get("server_timing", {})),
                    "predicted_action_count": int(actions.shape[0]),
                    "executed_action_count": len(traces),
                    "predicted_actions_sha256": _sha256_bytes(
                        actions.astype("<f8", copy=False).tobytes()
                    ),
                    "trace": traces,
                }
            )
            if self.runtime.is_terminal:
                break

        receipt = {
            "schema": VLA_RECEIPT_SCHEMA,
            "observation_id": observation_id,
            "prompt": prompt,
            "max_chunks": max_chunks,
            "model_metadata": _jsonable(self.client.get_server_metadata()),
            "chunks": chunks,
            "chunks_executed": len(chunks),
            "native_action_count": native_action_count,
            "environment_terminal": bool(self.runtime.is_terminal),
            "started_unix_s": started,
            "finished_unix_s": time.time(),
        }
        _atomic_json(receipt_path, receipt)
        record = {
            "path": receipt_path.relative_to(self.runtime.output_root).as_posix(),
            "sha256": _file_hash(receipt_path),
            "receipt": receipt,
        }
        self.runtime.register_external_action_receipt(record)
        return record


class RPentVLARoboTwinBridge(RPentRoboTwinBridge):
    """RPent Harness bridge with one bounded VLA primitive."""

    def __init__(self, *, vla_executor: LingBotVLAExecutor, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.vla_executor = vla_executor
        self.vla_native_action_count = 0
        self.vla_call_count = 0

    def vla_act(self, *, prompt: str, max_chunks: int = 4) -> dict[str, Any]:
        if self.finalized:
            raise RuntimeError("episode is already finalized")
        observation_id = self.current["observation_id"]
        call_id = f"rpent-vla-{self.vla_call_count:04d}"
        self.event_sink(
            "vla_tool_proposed",
            {
                "tool": "vla_act",
                "call_id": call_id,
                "observation_id": observation_id,
                "prompt": prompt,
                "max_chunks": max_chunks,
            },
        )
        record = self.vla_executor.execute(
            prompt=prompt,
            max_chunks=max_chunks,
            observation_id=observation_id,
            receipt_index=self.action_count,
        )
        receipt = record["receipt"]
        self.action_count += 1
        self.vla_call_count += 1
        self.vla_native_action_count += int(receipt["native_action_count"])
        self.event_sink(
            "vla_tool_consumed",
            {
                "tool": "vla_act",
                "call_id": call_id,
                "observation_id": observation_id,
                "receipt_ref": record["path"],
                "receipt_sha256": record["sha256"],
                "chunks_executed": receipt["chunks_executed"],
                "native_action_count": receipt["native_action_count"],
                "environment_terminal": receipt["environment_terminal"],
            },
        )
        fresh = self._publish_observation(cause=call_id)
        response = self.view_driver_state(len(self.observations) - 1)
        response.update(
            {
                "tool": "vla_act",
                "call_id": call_id,
                "execution_receipt": {
                    "path": record["path"],
                    "sha256": record["sha256"],
                },
                "chunks_executed": receipt["chunks_executed"],
                "native_action_count": receipt["native_action_count"],
                "environment_terminal": receipt["environment_terminal"],
                "fresh_observation_id": fresh["observation_id"],
                "note": "No benchmark success value is returned by vla_act.",
            }
        )
        return response


__all__ = [
    "LingBotClient",
    "LingBotVLAExecutor",
    "RPentVLARoboTwinBridge",
    "VLA_RECEIPT_SCHEMA",
]

