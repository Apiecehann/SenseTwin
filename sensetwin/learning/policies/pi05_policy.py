"""A SenseTwin model policy backed by an external OpenPI pi0.5 server."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from PIL import Image
import torch

from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.learning.policies.pi05_actions import decode_chunk
from sensetwin.learning.policies.pi05_config import (
    PI05Config,
    OpenPiServerConfig,
)
from sensetwin.learning.policies.pi05_transport import (
    OpenPiClientPool,
    TransportFactory,
)
from sensetwin.learning.policies.pi05_validation import (
    action_metadata,
    eef_observation,
    validate_cameras,
    validate_state,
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
        self.config = config
        self.device = torch.device(device)
        self.groups = (config.state_group,)
        self.observation_names: tuple[str, ...] = ()
        self.action_names: tuple[str, ...] = ()
        self.sensors = config.sensors
        self.cameras = tuple(config.cameras)
        self.sensor_groups = tuple(config.sensors.sensor_groups())
        self.space, self.representation = action_metadata(
            config.control_mode
        )
        self.action_dim = int(config.action_dim)
        self.gripper_qpos = True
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
            self._chunk(response, index, states[index])
            for index, response in enumerate(responses)
        ]
        return torch.from_numpy(np.stack(chunks, axis=0)).to(self.device)

    def environment_observation(
        self,
        env: Any,
    ) -> dict[str, torch.Tensor]:
        """Returns the EEF state sourced from a live simulation environment."""
        if self.control_mode != "delta_eef":
            return {}
        provider = getattr(env, "eef_state_observation", None)
        if not callable(provider):
            raise ValueError(
                "Pi0.5 delta_eef needs an environment eef_state_observation"
            )
        state = eef_observation(
            provider(int(self.config.state_dim)),
            num_envs=int(env.num_envs),
            state_dim=int(self.config.state_dim),
            device=env.device,
        )
        return {self.groups[0]: state}

    @property
    def control_mode(self) -> str:
        """Returns the declared OpenPI control mode."""
        return str(self.config.control_mode)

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
        validate_state(states, self.config.state_dim)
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
        validate_cameras(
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
        self,
        response: Mapping[str, Any],
        index: int,
        state: np.ndarray,
    ) -> np.ndarray:
        return decode_chunk(
            response,
            index=index,
            state=state,
            control_mode=self.control_mode,
            chunk_size=self.config.chunk_size,
            action_dim=self.config.action_dim,
            gripper_max_m=float(self.config.gripper_max_m),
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
