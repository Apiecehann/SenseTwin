"""Native Torch operations whose platform loading belongs to the dependency seam."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


def solve_linear_system(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve on the input device, resolving Torch's own Linux linalg library if needed.

    Some Linux environments cannot resolve the CUDA linalg library by its basename,
    even though it is shipped beside Torch. Load that exact installed library by path
    and retry only this loader failure; singular matrices and other errors keep their
    original meaning. No environment variables or package files are changed.
    """
    try:
        return torch.linalg.solve(matrix, rhs)
    except RuntimeError as error:
        if (
            sys.platform != "linux"
            or matrix.device.type != "cuda"
            or "libtorch_cuda_linalg.so: cannot open shared object file" not in str(error)
        ):
            raise
        library = Path(torch.__file__).parent / "lib" / "libtorch_cuda_linalg.so"
        torch.ops.load_library(str(library))
        return torch.linalg.solve(matrix, rhs)
