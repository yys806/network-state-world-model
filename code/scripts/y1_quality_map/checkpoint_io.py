"""Read tensor checkpoints that include legacy NumPy metadata."""

import numpy as np
import torch


def load_weights(path):
    numpy_core = np._core if hasattr(np, "_core") else np.core
    reconstruct = numpy_core.multiarray._reconstruct
    globals_ = [np.ndarray, np.dtype, *(type(np.dtype(t)) for t in ("float32", "float64", "uint32")),
                (reconstruct, "numpy.core.multiarray._reconstruct"),
                (reconstruct, "numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(globals_):
        return torch.load(path, map_location="cpu", weights_only=True)
