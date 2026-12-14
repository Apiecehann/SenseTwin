"""Collection wave adapters for the shared execution engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from scripts.collect_capture import CaptureMixin, _Capture
from scripts.collect_episodes import EpisodeMixin
from scripts.collect_showcase import ShowcaseMixin
from sensetwin.runtime.execution import WaveExecution, WaveHooks


@dataclass(slots=True)
class CollectionSession:
    """State that survives across collection waves."""

    args: Any
    env: Any
    cfg: Any
    specs: dict[str, dict]
    ep_recorder: Any
    controller: Any
    trial_plan: Any
    num_envs: int
    target_eps: int
    started_at: float
    collected_episodes: list[Any] = field(default_factory=list)
    ep_video_records: list[dict[str, np.ndarray]] = field(
        default_factory=list
    )
    ep_sensed_records: list[dict[str, Any]] = field(default_factory=list)
    episode_outcomes: list[dict[str, Any]] = field(default_factory=list)
    attempted_episodes: int = 0
    best_tactile_snap: dict[str, Any] | None = None
    best_3d_snap: tuple[Any, Any, Any, int] | None = None
    ep0_scene_frames: list[np.ndarray] = field(default_factory=list)
    ep0_3d_frames: list[np.ndarray] = field(default_factory=list)
    ep0_force_trace: list[float] = field(default_factory=list)
    ep0_time_trace: list[float] = field(default_factory=list)
    ep0_mel_cols: list[np.ndarray] = field(default_factory=list)
    ep0_driver_saved: bool = False
    ep0_success: bool = False
    audio_capture: Any = None
    ep0_audio_saved: bool = False

    def wave(
        self,
        pairs: tuple[tuple[int, int], ...],
        index: int,
    ) -> "CollectWave":
        """Creates the per-wave driver for one barrier assignment."""
        return CollectWave(self, pairs, index)


@dataclass(slots=True)
class CollectWave(CaptureMixin, ShowcaseMixin, EpisodeMixin):
    """Collects one barrier-aligned wave and records its episodes."""

    session: CollectionSession
    pairs: tuple[tuple[int, int], ...]
    wave_index: int
    trial_by_env: dict[int, int] = field(init=False)
    active: list[bool] = field(init=False)
    cam_buf: list[dict[str, list[np.ndarray]]] = field(init=False)
    frame_timing_buf: list[dict[str, list[np.ndarray]]] = field(
        init=False
    )
    frame_pose_buf: list[dict[str, list[np.ndarray]]] = field(init=False)
    sensed_buf: list[dict[str, dict[str, list[np.ndarray]]]] = field(
        init=False
    )
    fps_pc_buf: list[list[np.ndarray]] = field(init=False)
    fps_pc_t: list[list[np.ndarray]] = field(init=False)
    fps_pc_p: list[list[np.ndarray]] = field(init=False)
    force_buf: list[list[np.ndarray]] = field(init=False)
    force_t: list[list[np.ndarray]] = field(init=False)
    force_p: list[list[np.ndarray]] = field(init=False)
    vox_buf: list[list[np.ndarray]] = field(init=False)
    dense_vox_shape: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        size = self.session.num_envs
        self.trial_by_env = dict(self.pairs)
        self.active = [env in self.trial_by_env for env in range(size)]
        frame_sources = {
            spec["source"]
            for spec in self.session.specs.values()
            if spec["storage"] == "frame"
        }
        self.cam_buf = [
            {source: [] for source in frame_sources}
            for _ in range(size)
        ]
        frame_keys = [
            key
            for key, spec in self.session.specs.items()
            if spec["storage"] == "frame"
        ]
        self.frame_timing_buf = [
            {key: [] for key in frame_keys} for _ in range(size)
        ]
        self.frame_pose_buf = [
            {key: [] for key in frame_keys} for _ in range(size)
        ]
        self.sensed_buf = [
            {
                key: {"values": [], "timing": [], "pose": []}
                for key in self.session.specs
                if self.session.specs[key]["storage"] == "scalar"
            }
            for _ in range(size)
        ]
        self.fps_pc_buf = [[] for _ in range(size)]
        self.fps_pc_t = [[] for _ in range(size)]
        self.fps_pc_p = [[] for _ in range(size)]
        self.force_buf = [[] for _ in range(size)]
        self.force_t = [[] for _ in range(size)]
        self.force_p = [[] for _ in range(size)]
        self.vox_buf = [[] for _ in range(size)]

    def run(self) -> None:
        """Runs one wave through the shared execution engine."""
        WaveExecution(
            self.session.env,
            max_steps=int(self.session.args.max_steps),
            hooks=WaveHooks(
                action=lambda: self.session.controller.act(self.session.env),
                before_step=self.capture,
                after_step=self.commit,
                episode=self.finish_episode,
                done=lambda: not any(self.active),
            ),
        ).run()
        self.finish_open_envs()

    def commit(
        self,
        actions: Any,
        capture: _Capture,
        _result: Any,
        step: int,
    ) -> None:
        """Commits the exporter and prints the established progress line."""
        if self.wave_index == 0 and self.session.audio_capture is not None:
            self.session.audio_capture.capture_step()
        self.session.ep_recorder.after_step(self.session.env, actions)
        if step % 30 and step != int(self.session.args.max_steps) - 1:
            return
        elapsed = time.monotonic() - self.session.started_at
        controller = self.session.controller
        print(
            f"[sensetwin.collect] wave {self.wave_index} "
            f"step {step + 1}/{self.session.args.max_steps} | "
            f"active={sum(self.active)}/{self.session.num_envs} | "
            f"collected={len(self.session.collected_episodes)}"
            f"/{self.session.target_eps} | "
            f"F0={capture.forces_n[0]:.2f}N | "
            f"phase={getattr(controller, 'last_phase', '?')} | "
            f"t={elapsed:.1f}s",
            flush=True,
        )
