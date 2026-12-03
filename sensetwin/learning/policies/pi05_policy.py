"""A SenseTwin model policy backed by an external OpenPI pi0.5 server."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch

from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.learning.policies.pi05_config import (
    PI05Config,
    OpenPiServerConfig,
)
from sensetwin.learning.policies.pi05_transport import (
    OpenPiClientPool,
    TransportFactory,
)

__all__ = ["Pi05Policy"]


class Pi05Policy:
    """Maps SenseTwin observations to a remotely served OpenPI pi0.5 model."""

    MODEL_NAME = "pi05"
    DIAGNOSTICS: tuple[str, ...] = ()

    def __init__(
        self,
        config: PI05Config,
        *,
        server: OpenPiServerConfig | None = None,
        transport_factory: TransportFactory | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        if config.control_mode != "abs_joint":
            raise NotImplementedError(
                f"Pi0.5 control_mode {config.control_mode!r} is declared "
                "but not implemented; only 'abs_joint' can be executed"
            )
        self.config = config
        self.device = torch.device(device)
        self.groups = (config.state_group,)
        self.observation_names: tuple[str, ...] = ()
        self.action_names: tuple[str, ...] = ()
        self.sensors = config.sensors
        self.cameras = tuple(config.cameras)
        self.sensor_groups = tuple(config.sensors.sensor_groups())
        self.space = "joint"
        self.representation = "absolute"
        self.strict_state_width = True
        kwargs: dict[str, Any] = {}
        if transport_factory is not None:
            kwargs["factory"] = transport_factory
        self._pool = OpenPiClientPool(
            server or config.server,
            **kwargs,
        )

    @property
    def chunk_size(self) -> int:
        """Returns actions predicted per remote call."""
        return int(self.config.chunk_size)

    def sensor_channels(self, group: str) -> int:
        """Returns channels per sensed input."""
        return int(self.config.sensors.channels(group))

    def act(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Requests one action chunk per environment and stacks them."""
        states, images = self._inputs(observation, sensed)
        requests = [
            self._request(state, image)
            for state, image in zip(states, images, strict=True)
        ]
        responses = self._pool.infer_batch(requests)
        chunks = [
            self._chunk(response, index)
            for index, response in enumerate(responses)
        ]
        return torch.from_numpy(np.stack(chunks, axis=0)).to(self.device)

    def reset(self, env_ids: Any = None) -> None:
        """The remote server has no reset RPC; local chunks own that state."""
        del env_ids

    def close(self) -> None:
        """Closes all websocket workers."""
        self._pool.close()

    @property
    def server_summary(self) -> dict[str, Any]:
        """Returns a safe server record with no API-key value."""
        server = self.config.server
        return {
            "host": server.host,
            "port": server.port,
            "api_key_env": server.api_key_env,
            "max_parallel_requests": server.max_parallel_requests,
        }

    def _inputs(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        states = self._state_array(observation)
        cameras = self._camera_array(sensed, states.shape[0])
        return states, _resize_camera_batch(
            cameras,
            self.config.image_size,
        )

    def _state_array(
        self,
        observation: Mapping[str, torch.Tensor],
    ) -> np.ndarray:
        group = self.groups[0]
        if group not in observation:
            raise ValueError(
                f"Pi0.5 reads observation group {group!r}; got "
                f"{sorted(observation)}"
            )
        states = _tensor_to_numpy(observation[group]).astype(
            np.float32,
            copy=False,
        )
        _validate_state(states, self.config.state_dim)
        return states

    def _camera_array(
        self,
        sensed: Mapping[str, torch.Tensor] | None,
        batch_size: int,
    ) -> np.ndarray:
        if sensed is None or CAMERA_GROUP not in sensed:
            raise ValueError(
                "Pi0.5 vision requires the 'camera' sensed group"
            )
        cameras = _tensor_to_numpy(sensed[CAMERA_GROUP])
        _validate_cameras(
            cameras,
            batch_size=batch_size,
            camera_count=len(self.cameras),
        )
        return cameras

    def _request(
        self, state: np.ndarray, images: np.ndarray
    ) -> dict[str, Any]:
        return {
            "observation/state": state.astype(np.float32, copy=False),
            "observation/image": images[0],
            "observation/wrist_image": images[1],
            "prompt": str(self.config.prompt),
        }

    def _chunk(
        self, response: Mapping[str, Any], index: int
    ) -> np.ndarray:
        actions = _response_actions(response, index)
        _validate_actions(
            actions,
            chunk_size=self.config.chunk_size,
            action_dim=self.config.action_dim,
        )
        chunk = actions[: self.config.chunk_size].copy()
        chunk[:, -1] = np.clip(
            chunk[:, -1],
            0.0,
            float(self.config.gripper_max_m),
        )
        return chunk


def _validate_state(
    states: np.ndarray,
    state_dim: int,
) -> None:
    if states.ndim != 2 or states.shape[1] != state_dim:
        raise ValueError(
            "Pi0.5 state must be (batch, "
            f"{state_dim}); got {states.shape}"
        )
    if not np.isfinite(states).all():
        raise ValueError("Pi0.5 state contains NaN or Inf")


def _validate_cameras(
    cameras: np.ndarray,
    *,
    batch_size: int,
    camera_count: int,
) -> None:
    expected_prefix = (batch_size, camera_count)
    if cameras.ndim != 5 or cameras.shape[:2] != expected_prefix:
        raise ValueError(
            "Pi0.5 cameras must be (batch, 2, H, W, 3); "
            f"got {cameras.shape}"
        )
    if cameras.shape[-1] != 3:
        raise ValueError(
            f"Pi0.5 cameras must have 3 channels; got {cameras.shape}"
        )


def _resize_camera_batch(
    cameras: np.ndarray,
    image_size: int,
) -> np.ndarray:
    return np.stack(
        [
            np.stack(
                [
                    _resize_rgb(frame, image_size)
                    for frame in row
                ],
                axis=0,
            )
            for row in cameras
        ],
        axis=0,
    )


def _response_actions(
    response: Mapping[str, Any],
    index: int,
) -> np.ndarray:
    if "actions" not in response:
        raise ValueError(
            f"OpenPI response {index} has no 'actions'; got "
            f"{sorted(response)}"
        )
    return np.asarray(response["actions"], dtype=np.float32)


def _validate_actions(
    actions: np.ndarray,
    *,
    chunk_size: int,
    action_dim: int,
) -> None:
    _validate_action_shape(actions, action_dim)
    _validate_action_horizon(actions, chunk_size)
    _validate_action_values(actions)


def _validate_action_shape(
    actions: np.ndarray,
    action_dim: int,
) -> None:
    if actions.ndim != 2 or actions.shape[1] != action_dim:
        raise ValueError(
            f"OpenPI actions must be (T, {action_dim}); "
            f"got {actions.shape}"
        )


def _validate_action_horizon(
    actions: np.ndarray,
    chunk_size: int,
) -> None:
    if actions.shape[0] < chunk_size:
        raise ValueError(
            f"OpenPI returned {actions.shape[0]} actions but "
            f"Pi0.5 requires at least {chunk_size}"
        )


def _validate_action_values(actions: np.ndarray) -> None:
    if not np.isfinite(actions).all():
        raise ValueError("OpenPI actions contain NaN or Inf")


def _tensor_to_numpy(value: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    array = np.asarray(image)
    if np.issubdtype(array.dtype, np.floating):
        array = np.clip(array * 255.0, 0, 255)
    array = np.asarray(array, dtype=np.uint8)
    if array.shape == (size, size, 3):
        return np.ascontiguousarray(array)
    resized = Image.fromarray(array).resize(
        (size, size),
        Image.Resampling.BILINEAR,
    )
    return np.asarray(resized, dtype=np.uint8)
