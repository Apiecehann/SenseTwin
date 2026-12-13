"""Torch state interop for Warp 1.17 API Capture (APIC) graphs.

``wrap`` gives Warp allocation-wide bounds for a Torch view without copying.
``LiveGraph`` captures Warp-only work on a Warp-owned stream and replays it
against Torch-owned pointers. ``LoadedGraph`` exposes loaded APIC regions as
Torch views; ``push`` and ``pull`` use Torch D2D copies on that graph's stream.

Warp 1.17's native ``set_param`` and ``get_param`` are deliberately not used:
they issue host/device copies, and ``get_param`` synchronizes. Capture targets
must contain Warp operations only so APIC serialization retains every
operation.
The caller preloads kernel modules before capture and keeps source tensors
alive. Torch mutations use the exposed ``torch_stream``; loaded-graph pushes
and pulls enter that stream themselves.
A live graph retains every region base, including capture-time scratch, until
close; native replay persists that scratch across launches. Loaded graphs
require explicit capture-side ``TensorLayout`` metadata because Warp 1.17
retains only region byte size, and relies on recorded operations to reconstruct
graph-scoped scratch rather than inheriting live scratch history. Outstanding
Torch aliases retain their loaded graph through their Warp owner. ``close``
synchronizes only at teardown.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import warp as wp

from sensetwin.sim.backends.apic_layout import TensorLayout
from sensetwin.sim.backends.apic_layout import validate_layout, validate_names

__all__ = ["GraphTensor", "LoadedGraph", "LiveGraph", "TensorLayout", "wrap"]


def _check_version() -> None:
    if wp.__version__ != "1.17.0":
        raise RuntimeError(f"Warp 1.17.0 required, got {wp.__version__}")


def _validate_tensor(tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
        raise TypeError("A CUDA Torch tensor is required")
    if tensor.numel() == 0:
        raise ValueError("Empty tensors cannot be APIC parameters")


def _scalar(dtype: Any) -> Any:
    return getattr(dtype, "_wp_scalar_type_", dtype)


def _item_size(dtype: Any) -> int:
    return wp._src.types.type_size_in_bytes(_scalar(dtype))


def _base_array(
    ptr: int, dtype: Any, size: int, device: wp.Device, owner: Any = None
) -> wp.array:
    item_size = _item_size(dtype)
    base = wp.array(
        ptr=ptr,
        dtype=_scalar(dtype),
        shape=(size // item_size,),
        strides=(item_size,),
        capacity=size,
        device=device,
        copy=False,
    )
    base._owner = owner
    return base


def _view_array(
    ptr: int,
    dtype: Any,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    capacity: int,
    device: wp.Device,
    base: wp.array,
    owner: Any = None,
) -> wp.array:
    view = wp.array(
        ptr=ptr,
        dtype=dtype,
        shape=shape,
        strides=strides,
        capacity=capacity,
        device=device,
        copy=False,
    )
    view._ref = base
    view._owner = owner
    return view


def wrap(tensor: torch.Tensor, dtype: Any = wp.float64) -> wp.array:
    """Alias a Torch view with APIC bounds covering its whole allocation.

    The default dtype is FP64 and never converts data. Shape and strides come
    from Warp's Torch adapter, including its vector-layout validation. The
    returned view points at Torch storage; its base retains that storage and
    reports the allocation-wide capacity APIC needs for shared-view regions.
    """
    _check_version()
    wp.init()
    _validate_tensor(tensor)
    standard = wp.from_torch(tensor, dtype=dtype, requires_grad=False)
    storage = tensor.untyped_storage()
    size = storage.nbytes()
    item_size = _item_size(dtype)
    if size % item_size:
        raise ValueError("Storage size is not aligned to the Warp scalar type")
    base_ptr = storage.data_ptr()
    offset = tensor.data_ptr() - base_ptr
    base = _base_array(base_ptr, dtype, size, standard.device)
    base._tensor = tensor
    base._storage_base_ptr = base_ptr
    base._storage_nbytes = size
    view = _view_array(
        tensor.data_ptr(), dtype, standard.shape, standard.strides,
        size - offset, standard.device, base,
    )
    view._tensor = tensor
    view._storage_base_ptr = base_ptr
    view._storage_nbytes = size
    return view


class LiveGraph:
    """A live CUDA graph whose external state pointers belong to Torch."""

    def __init__(
        self, target: Callable[[], None], device: str = "cuda:0"
    ) -> None:
        _check_version()
        wp.init()
        self.device = wp.get_device(device)
        self.warp_stream = wp.Stream(self.device)
        self.torch_stream = wp.stream_to_torch(self.warp_stream)
        with torch.cuda.stream(self.torch_stream):
            with wp.ScopedStream(
                self.warp_stream, sync_enter=False, sync_exit=False
            ):
                with wp.ScopedCapture(
                    device=self.device,
                    stream=self.warp_stream,
                    apic=True,
                    force_module_load=False,
                ) as capture:
                    target()
            self.graph = capture.graph
        regions = self.graph._apic_capture._regions.values()
        self._retained = tuple(region[3] for region in regions)

    def replay(self) -> None:
        """Launch on the same stream used for Torch state mutation."""
        with torch.cuda.stream(self.torch_stream):
            wp.capture_launch(self.graph, stream=self.warp_stream)

    def close(self) -> None:
        """Synchronize teardown and release retained capture regions."""
        self.torch_stream.synchronize()
        self._retained = ()
        self.graph = None


class GraphTensor:
    """A Torch state view and its D2D alias in a loaded APIC graph."""

    def __init__(
        self,
        source: torch.Tensor,
        alias: torch.Tensor,
        torch_stream: torch.cuda.Stream,
    ) -> None:
        self.source = source
        self.alias = alias
        self._torch_stream = torch_stream

    def push(self) -> None:
        """Copy Torch state into the graph region without a host copy."""
        with torch.cuda.stream(self._torch_stream):
            self.alias.copy_(self.source)

    def pull(self) -> None:
        """Copy a graph result into Torch state without a host copy."""
        with torch.cuda.stream(self._torch_stream):
            self.source.copy_(self.alias)


class LoadedGraph:
    """A loaded APIC graph with explicit layouts and Torch D2D transfer."""

    def __init__(
        self,
        path: str,
        templates: dict[str, torch.Tensor],
        layouts: dict[str, TensorLayout],
        device: str = "cuda:0",
    ) -> None:
        _check_version()
        wp.init()
        self.device = wp.get_device(device)
        self.warp_stream = wp.Stream(self.device)
        self.torch_stream = wp.stream_to_torch(self.warp_stream)
        self.graph = wp.capture_load(path, device=self.device)
        self._views: list[wp.array] = []
        validate_names(self.graph.params, templates, layouts)
        self.tensors = {
            name: self._bind(name, tensor, layouts[name])
            for name, tensor in templates.items()
        }

    def _bind(
        self, name: str, source: torch.Tensor, layout: TensorLayout
    ) -> GraphTensor:
        wrapped = wrap(source, dtype=layout.dtype)
        validate_layout(name, wrapped, layout)
        size = self.graph.params[name]["size"]
        if wrapped._storage_nbytes != size:
            raise ValueError(
                f"Parameter {name!r} storage size differs from graph"
            )
        return GraphTensor(
            source, self._alias(name, wrapped), self.torch_stream
        )

    def _alias(self, name: str, template: wp.array) -> torch.Tensor:
        base_ptr = self.graph.get_param_ptr(name)
        if not base_ptr:
            raise RuntimeError(f"Parameter {name!r} has no device pointer")
        size = self.graph.params[name]["size"]
        offset = template.ptr - template._storage_base_ptr
        base = _base_array(base_ptr, template.dtype, size, self.device,
                           self.graph)
        view = _view_array(
            base_ptr + offset, template.dtype, template.shape,
            template.strides, size - offset, self.device, base, self.graph,
        )
        self._views.append(view)
        alias = wp.to_torch(view, requires_grad=False)
        alias._warp_array = view
        return alias

    def replay(self) -> None:
        """Launch on the stream used by every Torch push and pull."""
        with torch.cuda.stream(self.torch_stream):
            wp.capture_launch(self.graph, stream=self.warp_stream)

    def close(self) -> None:
        """Synchronize teardown; outstanding aliases retain their graph."""
        self.torch_stream.synchronize()
        self._views.clear()
        self.tensors.clear()
        self.graph = None
