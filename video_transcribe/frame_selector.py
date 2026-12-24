"""Per-recording frame sampling and thumbnail selection."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import math
import os
import sys
import warnings

from PIL import Image, ImageChops

_SIZE = 160 * 90
_LABELS = ((1, "first"), (2, "checkpoint"), (4, "change"))


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return value


def _timestamp(value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("timestamp must be finite")
    return value


class PythonSelector:
    backend = "python"

    def __init__(self, sample_seconds: float, checkpoint_seconds: float):
        self.sample_seconds = _positive(sample_seconds, "sample_seconds")
        self.checkpoint_seconds = _positive(checkpoint_seconds, "checkpoint_seconds")
        self.next_sample = 0.0
        self.next_checkpoint = 0.0
        self.previous: Image.Image | None = None
        self.selected = False
        self.last = 0.0
        self.finished = False

    def sample(self, timestamp: float) -> bool:
        t = _timestamp(timestamp)
        if t + 1e-6 < self.next_sample:
            return False
        self.next_sample = t + self.sample_seconds
        return True

    def select(self, timestamp: float, thumb: bytes) -> str:
        t = _timestamp(timestamp)
        thumb = bytes(thumb)
        if len(thumb) != _SIZE:
            raise ValueError("thumb must contain exactly 160*90 grayscale bytes")
        if self.finished:
            return ""

        reasons = []
        if not self.selected:
            reasons.append("first")
        if self.next_checkpoint <= t + 1e-6:
            reasons.append("checkpoint")
            self.next_checkpoint = (
                math.floor(t / self.checkpoint_seconds) + 1
            ) * self.checkpoint_seconds
        image = Image.frombytes("L", (160, 90), thumb)
        if self.previous is not None:
            difference = ImageChops.difference(image, self.previous)
            # Keep the original operation order to match the media selector.
            histogram = difference.histogram()
            mean_change = sum(
                value * count for value, count in enumerate(histogram)
            ) / _SIZE / 255.0
            changed_fraction = sum(histogram[24:]) / _SIZE
            if mean_change >= 0.035 or changed_fraction >= 0.06:
                reasons.append("change")
        self.previous = image
        if reasons:
            self.selected = True
            self.last = t
        return "+".join(reasons)

    def finish(self, timestamp: float) -> str:
        t = _timestamp(timestamp)
        if self.finished:
            return ""
        self.finished = True
        if not self.selected or abs(self.last - t) > 0.001:
            self.selected = True
            self.last = t
            return "last"
        return "append"


class RustSelector:
    backend = "rust"

    def __init__(self, sample_seconds: float, checkpoint_seconds: float, library):
        self.sample_seconds = sample_seconds
        self.checkpoint_seconds = checkpoint_seconds
        self._lib = library
        self._ptr = library.fs_create(sample_seconds, checkpoint_seconds)
        if not self._ptr:
            raise ValueError("native selector rejected parameters")

    def sample(self, timestamp: float) -> bool:
        result = self._lib.fs_sample(self._ptr, _timestamp(timestamp))
        if result < 0:
            raise ValueError("native selector rejected timestamp")
        return bool(result)

    def select(self, timestamp: float, thumb: bytes) -> str:
        t = _timestamp(timestamp)
        thumb = bytes(thumb)
        if len(thumb) != _SIZE:
            raise ValueError("thumb must contain exactly 160*90 grayscale bytes")
        bits = self._lib.fs_select(self._ptr, t, thumb, _SIZE)
        return "+".join(label for bit, label in _LABELS if bits & bit)

    def finish(self, timestamp: float) -> str:
        result = self._lib.fs_finish(self._ptr, _timestamp(timestamp))
        return {0: "", 1: "last", 2: "append"}.get(result, "")

    def __copy__(self):
        raise TypeError("RustSelector owns native state and cannot be copied")

    def __deepcopy__(self, memo):
        raise TypeError("RustSelector owns native state and cannot be copied")

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.fs_free(ptr)
            self._ptr = None


@lru_cache(maxsize=1)
def _load_native_library(path: str):
    """Load and validate one native library at an absolute path."""
    if not os.path.isabs(path):
        raise ValueError("native selector library path must be absolute")
    # PyDLL keeps the GIL during calls, serializing access to each Rust
    # context while its functions mutate state through raw pointers.
    lib = ctypes.PyDLL(path)
    lib.fs_abi_version.restype = ctypes.c_uint32
    if lib.fs_abi_version() != 1:
        raise ValueError("incompatible ABI version")
    lib.fs_create.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.fs_create.restype = ctypes.c_void_p
    lib.fs_free.argtypes = [ctypes.c_void_p]
    lib.fs_free.restype = None
    lib.fs_sample.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.fs_sample.restype = ctypes.c_int32
    lib.fs_select.argtypes = [
        ctypes.c_void_p,
        ctypes.c_double,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.fs_select.restype = ctypes.c_uint32
    lib.fs_finish.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.fs_finish.restype = ctypes.c_uint32
    return lib


def make_selector(sample_seconds: float, checkpoint_seconds: float):
    sample_seconds = _positive(sample_seconds, "sample_seconds")
    checkpoint_seconds = _positive(checkpoint_seconds, "checkpoint_seconds")
    path = os.environ.get("VIDEARCH_FRAME_SELECTOR_LIB")
    if not path:
        return PythonSelector(sample_seconds, checkpoint_seconds)
    if not os.path.isabs(path):
        warnings.warn(
            "VIDEARCH_FRAME_SELECTOR_LIB must be an absolute library path; "
            "using Python selector",
            RuntimeWarning,
        )
        return PythonSelector(sample_seconds, checkpoint_seconds)
    gil_enabled = getattr(sys, "_is_gil_enabled", None)
    if gil_enabled is not None and not gil_enabled():
        warnings.warn(
            "Native frame selector requires the GIL for exclusive access; "
            "using Python selector",
            RuntimeWarning,
        )
        return PythonSelector(sample_seconds, checkpoint_seconds)
    try:
        return RustSelector(sample_seconds, checkpoint_seconds, _load_native_library(path))
    except (OSError, AttributeError, ValueError) as exc:
        warnings.warn(
            f"Could not load compatible Rust frame selector ({exc}); "
            "using Python selector",
            RuntimeWarning,
        )
        return PythonSelector(sample_seconds, checkpoint_seconds)
