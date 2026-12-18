"""Showcase snapshots for collection waves."""

from __future__ import annotations

from typing import Any

from scripts.collect_capture import _Capture


class ShowcaseMixin:
    def _showcase(
        self,
        capture_item: Any,
        capture: _Capture,
        step: int,
        voxelize: Any,
    ) -> None:
        from sensetwin.sensors.geometry.geometry_3d import voxelize_pointcloud

        if capture_item.dense is None:
            raise RuntimeError("env 0 dense point cloud was not retained")
        views = list(capture_item.views)
        dense = capture_item.dense
        self._showcase_common(capture)
        self._showcase_tactile(capture, step)
        best = self._best_3d_step(step)
        video = self._video_step(step)
        if not best and not video:
            return
        voxel = self._showcase_voxel(
            capture_item, dense, voxelize
        )
        self._store_3d_outputs(views, dense, voxel, step, best, video)

    def _showcase_voxel(
        self,
        capture_item: Any,
        dense: Any,
        voxelize: Any,
    ) -> Any:
        if capture_item.voxel is not None:
            return capture_item.voxel
        return voxelize(
            dense,
            voxel_size_m=float(self.session.args.voxel_size_mm) * 1e-3,
        )

    def _showcase_common(self, capture: _Capture) -> None:
        self.session.ep0_scene_frames.append(
            capture.sensed["camera:scene"]["values"][0].copy()
        )
        self.session.ep0_time_trace.append(capture.now)
        self.session.ep0_force_trace.append(float(capture.forces_n[0]))
        self._showcase_audio(capture)

    def _showcase_audio(self, capture: _Capture) -> None:
        if self.session.args.no_audio:
            return
        if "audio:mic" in capture.sensed:
            mel = capture.sensed["audio:mic"]["values"][0, :, -1, 0]
            self.session.ep0_mel_cols.append(mel.copy())
            return
        self._require_declared_microphone()

    def _require_declared_microphone(self) -> None:
        if self._declares_microphone():
            raise RuntimeError(
                "showcase capture is missing declared sensed key "
                "'audio:mic' while audio is enabled"
            )

    def _declares_microphone(self) -> bool:
        sensors = self.session.cfg.sensors
        return "mic" in getattr(sensors, "audio_observe", ())

    def _best_3d_step(self, step: int) -> bool:
        target = min(
            max(120, int(self.session.args.max_steps) // 2),
            int(self.session.args.max_steps) - 1,
        )
        tactile = self.session.best_tactile_snap
        return (
            self.session.best_3d_snap is None
            or (tactile is not None and tactile["step"] == step)
            or step == target
        )

    def _video_step(self, step: int) -> bool:
        stride = max(1, int(self.session.args.video_3d_stride))
        return self.session.args.save_3d_video and step % stride == 0

    def _store_3d_outputs(
        self,
        views: list[Any],
        dense: Any,
        voxel: Any,
        step: int,
        best: bool,
        video: bool,
    ) -> None:
        from sensetwin.sensors.geometry.geometry_3d import (
            render_realsense_3d_showcase,
        )

        if best:
            self.session.best_3d_snap = (views, dense, voxel, step)
        if video:
            frame = render_realsense_3d_showcase(
                views, dense, voxel,
                tile_w=360, tile_h=270,
                step_label=f"step {step:03d}",
            )
            self.session.ep0_3d_frames.append(frame)

    def _showcase_tactile(self, capture: _Capture, step: int) -> None:
        from sensetwin.sensors.tactile.tactile import tactile_entity_name

        sensors = self.session.cfg.sensors
        pads = sensors.tactile_observe
        if (
            self.session.args.no_tactile
            or "pad_left" not in pads
            or "pad_right" not in pads
        ):
            return
        left = self.session.env.scene[tactile_entity_name("pad_left")]
        right = self.session.env.scene[tactile_entity_name("pad_right")]
        left_metrics = left.metrics(0)
        right_metrics = right.metrics(0)
        peak_left = float(left_metrics["peak_mm"])
        peak_right = float(right_metrics["peak_mm"])
        score = peak_left + peak_right + 0.05 * float(capture.forces_n[0])
        current = self.session.best_tactile_snap
        if current is not None and score <= current["score"]:
            return
