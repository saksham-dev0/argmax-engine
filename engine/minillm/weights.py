"""Reads the safetensors weight format.

A file is an 8-byte little-endian header length, a JSON header, then raw
tensor bytes. Nothing in it is executed, unlike a pickled checkpoint.
"""

import json
import math
import mmap
import struct

import torch

MAX_HEADER = 100_000_000
DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class WeightsError(ValueError):
    """The weights file is malformed or does not fit the model."""


def load_safetensors(path):
    """Return {name: tensor}. Tensors are read from disk only when touched."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise WeightsError(f"{path}: file is too short")
        (length,) = struct.unpack("<Q", prefix)
        if length > MAX_HEADER:
            raise WeightsError(f"{path}: header length {length} is too large")
        try:
            header = json.loads(f.read(length))
        except ValueError as e:
            raise WeightsError(f"{path}: header is not JSON") from e
        if not isinstance(header, dict):
            raise WeightsError(f"{path}: header is not an object")
        # Copy-on-write: PyTorch wants a writable buffer, the file never changes.
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)

    header.pop("__metadata__", None)
    start = 8 + length
    entries = sorted((_parse(path, name, e) for name, e in header.items()), key=lambda e: e[3:])

    # Tensors must cover the data exactly, with no overlaps, gaps or leftovers.
    end = 0
    for name, _, _, lo, hi in entries:
        if lo != end:
            raise WeightsError(f"{path}: {name} overlaps another tensor or leaves a gap")
        end = hi
    if start + end != len(data):
        raise WeightsError(f"{path}: expected {end} bytes of tensors, found {len(data) - start}")

    return {name: _tensor(data, dtype, shape, start + lo) for name, dtype, shape, lo, _ in entries}


def _parse(path, name, entry):
    try:
        dtype = DTYPES[entry["dtype"]]
        shape = [int(d) for d in entry["shape"]]
        lo, hi = (int(o) for o in entry["data_offsets"])
    except (KeyError, TypeError, ValueError) as e:
        raise WeightsError(f"{path}: bad entry for {name}") from e
    if any(d < 0 for d in shape) or hi - lo != math.prod(shape) * dtype.itemsize:
        raise WeightsError(f"{path}: size of {name} does not match its shape")
    return name, dtype, shape, lo, hi


def _tensor(data, dtype, shape, offset):
    count = math.prod(shape)
    if count == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)
