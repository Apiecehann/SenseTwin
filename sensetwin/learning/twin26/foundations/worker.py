"""Transport between the evaluator and persistent model workers."""

from __future__ import annotations

import inspect
import json
import socket
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from sensetwin.learning.twin26.contracts import (
    ActionContract,
    ImageContract,
)


def _send_packet(sock: socket.socket, header: Mapping[str, Any], blobs: Sequence[bytes] = ()) -> None:
    hdr_bytes = json.dumps(dict(header), ensure_ascii=False).encode("utf-8")
    parts = [struct.pack("<II", len(hdr_bytes), len(blobs)), hdr_bytes]
    for b in blobs:
        parts.append(struct.pack("<Q", len(b)))
        parts.append(b)
    sock.sendall(b"".join(parts))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Foundation worker socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_packet(sock: socket.socket) -> tuple[dict[str, Any], list[bytes]]:
    hdr_len, num_blobs = struct.unpack("<II", _recv_exact(sock, 8))
    header = json.loads(_recv_exact(sock, hdr_len).decode("utf-8"))
    blobs: list[bytes] = []
    for _ in range(num_blobs):
        (blen,) = struct.unpack("<Q", _recv_exact(sock, 8))
        blobs.append(_recv_exact(sock, blen))
    return header, blobs


class FoundationWorkerClient:
    """Persistent TCP client connecting `Twin26ClosedLoopEvaluator` to an isolated foundation VLA/WAM worker."""

    def __init__(self, host: str = "127.0.0.1", port: int = 29526, *, action_dim: int = 8, timeout_s: float = 30.0) -> None:
        self.host = host
        self.port = int(port)
        self.contract = ActionContract(action_dim=action_dim)
        self.img_contract = ImageContract()
        self._sock = socket.create_connection((self.host, self.port), timeout=timeout_s)

    def reset(self, *, expected_weights_sha256: str | None = None, seed: int = 0) -> dict[str, Any]:
        _send_packet(
            self._sock,
            {"op": "reset", "seed": int(seed), "expected_weights_sha256": expected_weights_sha256},
        )
        reply, _ = _recv_packet(self._sock)
        if reply.get("status") != "ok":
            raise RuntimeError(f"Foundation worker reset failed: {reply.get('error')}")
        if expected_weights_sha256 is not None:
            actual_sha = reply.get("loaded_weights_sha256")
            if actual_sha != expected_weights_sha256:
                raise RuntimeError(
                    f"Foundation worker checkpoint digest mismatch: worker loaded {actual_sha!r}, "
                    f"expected {expected_weights_sha256!r}"
                )
        return reply

    def observe_and_predict(
        self,
        *,
        state: np.ndarray,
        primary_rgb: np.ndarray | None = None,
        images: Mapping[str, np.ndarray] | None = None,
        tactile: np.ndarray | None = None,
        pointcloud: np.ndarray | None = None,
        audio_mel: np.ndarray | None = None,
        extra_tensors: Mapping[str, np.ndarray] | None = None,
        predict: bool = True,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        cam_map = dict(images or {})
        if primary_rgb is not None and "scene" not in cam_map:
            cam_map["scene"] = primary_rgb
        if not cam_map:
            raise ValueError("WorkerClient requires at least one >=224x224 camera view")

        st_f32 = np.ascontiguousarray(state, dtype=np.float32)
        blob_specs: list[dict[str, Any]] = [{"name": "state", "dtype": "float32", "shape": list(st_f32.shape)}]
        blobs: list[bytes] = [st_f32.tobytes()]

        for cam_name in sorted(cam_map):
            rgb_u8 = np.ascontiguousarray(cam_map[cam_name], dtype=np.uint8)
            self.img_contract.validate_array(rgb_u8, source=f"WorkerClient.images.{cam_name}")
            blob_specs.append({"name": f"image:{cam_name}", "dtype": "uint8", "shape": list(rgb_u8.shape)})
            blobs.append(rgb_u8.tobytes())

        if tactile is not None:
            tac_u8 = np.ascontiguousarray(tactile, dtype=np.uint8)
            self.img_contract.validate_hw(tac_u8.shape[1], tac_u8.shape[2], source="WorkerClient.tactile")
            blob_specs.append({"name": "tactile", "dtype": "uint8", "shape": list(tac_u8.shape)})
            blobs.append(tac_u8.tobytes())
        if pointcloud is not None:
            pc_f32 = np.ascontiguousarray(pointcloud, dtype=np.float32)
            blob_specs.append({"name": "pointcloud", "dtype": "float32", "shape": list(pc_f32.shape)})
            blobs.append(pc_f32.tobytes())
        if audio_mel is not None:
            mel_f32 = np.ascontiguousarray(audio_mel, dtype=np.float32)
            blob_specs.append({"name": "audio_mel", "dtype": "float32", "shape": list(mel_f32.shape)})
            blobs.append(mel_f32.tobytes())
        if extra_tensors:
            for t_name in sorted(extra_tensors):
                raw_arr = np.asarray(extra_tensors[t_name])
                dt_str = "uint8" if raw_arr.dtype == np.uint8 else "float32"
                c_arr = np.ascontiguousarray(raw_arr, dtype=np.uint8 if dt_str == "uint8" else np.float32)
                blob_specs.append({"name": str(t_name), "dtype": dt_str, "shape": list(c_arr.shape)})
                blobs.append(c_arr.tobytes())

        hdr = {
            "op": "predict" if predict else "observe",
            "blobs": blob_specs,
            "meta": dict(extra_meta or {}),
        }
        _send_packet(self._sock, hdr, blobs)
        reply, out_blobs = _recv_packet(self._sock)
        if reply.get("status") != "ok":
            raise RuntimeError(f"Foundation worker error: {reply.get('error')}")
        if not predict:
            return None
        act = np.frombuffer(out_blobs[0], dtype=np.float32).reshape(tuple(reply["action_shape"])).copy()
        self.contract.validate_chunk(act)
        return act

    def close(self) -> None:
        """Closes this client's TCP socket without terminating the persistent shared worker server."""
        try:
            self._sock.close()
        except Exception:
            pass

    def shutdown_server(self) -> None:
        """Explicitly instructs the remote worker server to terminate and closes the client socket."""
        try:
            _send_packet(self._sock, {"op": "shutdown"})
            _recv_packet(self._sock)
        except Exception:
            pass
        finally:
            self.close()


def _official_worker_lock(policy_id: str, handler: Any, action_dim: int) -> str:
    from sensetwin.learning.twin26.official import blockers, check_source, lock_digest, policy_lock
    from sensetwin.learning.twin26.foundations.registry import resolve_third_party_root

    if blockers(policy_id):
        raise RuntimeError("No approved inference implementation for this policy")
    lock = policy_lock(policy_id)
    recipe = lock["recipe"]
    repo = resolve_third_party_root() / lock["source"]["name"]
    model = getattr(handler, "__self__", handler)
    model = getattr(model, "official_model", model)
    if (not check_source(lock["source"], repo)
            or type(model).__qualname__ != recipe["model_class"]
            or Path(inspect.getfile(type(model))).resolve() != (repo / recipe["model_file"]).resolve()
            or sum(p.numel() for p in model.parameters()) != recipe["inference_params"].get(str(action_dim))):
        raise RuntimeError("Worker model differs from the locked official implementation")
    return lock_digest(policy_id)


def serve_foundation_worker_once_or_loop(
    handler_fn,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    ready_queue: Any | None = None,
    loaded_weights_sha256: str | None = None,
    max_sessions: int | None = None,
    official_policy_id: str | None = None,
    action_dim: int = 8,
) -> None:
    """Runs a persistent multi-session multimodal binary-framed TCP server wrapping any foundation model callable."""
    worker_lock = _official_worker_lock(official_policy_id, handler_fn, action_dim) if official_policy_id else None
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(8)
        bound_port = srv.getsockname()[1]
        if ready_queue is not None:
            ready_queue.put(bound_port)
        sessions = 0
        while max_sessions is None or sessions < int(max_sessions):
            conn, _ = srv.accept()
            sessions += 1
            with conn:
                while True:
                    try:
                        hdr, blobs = _recv_packet(conn)
                    except (ConnectionError, OSError):
                        break  # Client disconnected; stay alive to accept next evaluation session!
                    op = hdr.get("op")
                    if op == "shutdown":
                        _send_packet(conn, {"status": "ok"})
                        return
                    if op == "reset":
                        exp_sha = hdr.get("expected_weights_sha256")
                        if exp_sha is not None and loaded_weights_sha256 != exp_sha:
                            _send_packet(
                                conn,
                                {
                                    "status": "error",
                                    "error": f"Worker loaded_weights_sha256={loaded_weights_sha256!r} != expected {exp_sha!r}",
                                },
                            )
                            continue
                        handler_fn("reset", {}, hdr)
                        _send_packet(conn, {
                            "status": "ok", "loaded_weights_sha256": loaded_weights_sha256,
                            "official_lock_sha256": worker_lock,
                        })
                        continue
                    try:
                        packet: dict[str, Any] = {"images": {}}
                        for spec, raw in zip(hdr.get("blobs", []), blobs):
                            dt = np.uint8 if spec["dtype"] == "uint8" else np.float32
                            arr = np.frombuffer(raw, dtype=dt).reshape(tuple(spec["shape"]))
                            bname = str(spec["name"])
                            if bname.startswith("image:"):
                                ImageContract().validate_array(arr, source=f"WorkerServer.{bname}")
                                packet["images"][bname.removeprefix("image:")] = arr
                            elif bname == "tactile":
                                ImageContract().validate_hw(arr.shape[1], arr.shape[2], source="WorkerServer.tactile")
                                packet["tactile"] = arr
                            else:
                                packet[bname] = arr
                        chunk = handler_fn(op, packet, hdr)
                        if op == "observe":
                            _send_packet(conn, {"status": "ok"})
                        else:
                            arr_out = np.ascontiguousarray(chunk, dtype=np.float32)
                            _send_packet(conn, {"status": "ok", "action_shape": list(arr_out.shape)}, [arr_out.tobytes()])
                    except Exception as exc:
                        _send_packet(conn, {"status": "error", "error": str(exc)})


class RemoteWorkerPolicyModule(nn.Module):
    """Bridges an `external_real` checkpoint to a live persistent `FoundationWorkerClient` TCP process.

    Verifies exact `expected_weights_sha256` handshake on startup and every episode reset, streams every
    30 Hz intervened observation tick (`observe_worker_tick`), and transmits full 72-step `EventMemory` tensors.
    """

    def __init__(
        self,
        client: FoundationWorkerClient,
        *,
        uses_raw_tactile: bool = False,
        expected_weights_sha256: str | None = None,
        expected_lock: str | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self.uses_raw_tactile = bool(uses_raw_tactile)
        self.expected_weights_sha256 = expected_weights_sha256
        self.expected_lock = expected_lock
        self.reset_worker(seed=0)

    def reset_worker(self, *, seed: int = 0) -> None:
        reply = self.client.reset(expected_weights_sha256=self.expected_weights_sha256, seed=int(seed))
        if self.expected_lock and reply.get("official_lock_sha256") != self.expected_lock:
            raise RuntimeError("Worker has no matching official implementation proof")

    def _pack_batch_for_worker(self, batch: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, np.ndarray]]:
        st_np = batch["state"][0].detach().cpu().numpy().astype(np.float32)
        imgs_np: dict[str, np.ndarray] = {}
        for cam_name, cam_t in (batch.get("images") or {}).items():
            imgs_np[str(cam_name)] = np.clip(
                np.rint(cam_t[0].permute(1, 2, 0).detach().cpu().numpy() * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8)

        tac_key = "tactile_raw" if (self.uses_raw_tactile and "tactile_raw" in batch) else "tactile"
        tac_np = None
        if tac_key in batch:
            tac_np = np.clip(
                np.rint(batch[tac_key][0].permute(0, 2, 3, 1).detach().cpu().numpy() * 255.0),
                0.0,
                255.0,
            ).astype(np.uint8)

        pc_np = batch["pointcloud"][0].detach().cpu().numpy().astype(np.float32) if "pointcloud" in batch else None
        mel_np = None
        if "audio_mel" in batch:
            mel_np = batch["audio_mel"][0].detach().cpu().numpy().astype(np.float32).reshape(64, 16, 1)

        extra: dict[str, np.ndarray] = {}
        for hist_key in (
            "event_audio_seq",
            "event_tactile_seq",
            "event_valid_mask",
            "audio_mel_pibe57",
            "audio_mel_ast200",
            "tactile_hist4",
        ):
            if hist_key in batch:
                extra[hist_key] = batch[hist_key][0].detach().cpu().numpy().astype(np.float32)
        return st_np, imgs_np, tac_np, pc_np, mel_np, extra

    @torch.no_grad()
    def observe_worker_tick(self, batch: Mapping[str, Any]) -> None:
        st_np, imgs_np, tac_np, pc_np, mel_np, extra = self._pack_batch_for_worker(batch)
        self.client.observe_and_predict(
            state=st_np,
            images=imgs_np,
            tactile=tac_np,
            pointcloud=pc_np,
            audio_mel=mel_np,
            extra_tensors=extra,
            predict=False,
        )

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, Any], *, sample_seed: int = 0) -> torch.Tensor:
        dev = batch["state"].device
        st_np, imgs_np, tac_np, pc_np, mel_np, extra = self._pack_batch_for_worker(batch)
        pred = self.client.observe_and_predict(
            state=st_np,
            images=imgs_np,
            tactile=tac_np,
            pointcloud=pc_np,
            audio_mel=mel_np,
            extra_tensors=extra,
            predict=True,
            extra_meta={"sample_seed": int(sample_seed)},
        )
        if pred is None:
            raise RuntimeError("FoundationWorkerClient returned None for predict=True")
        return torch.as_tensor(pred, dtype=torch.float32, device=dev).unsqueeze(0)
