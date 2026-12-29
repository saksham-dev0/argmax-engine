import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from minillm.weights import WeightsError, load_safetensors


def write(path, header, data=b"", length=None):
    raw = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw) if length is None else length) + raw + data)
    return path


def entry(dtype="F32", shape=(2,), offsets=(0, 8)):
    return {"dtype": dtype, "shape": list(shape), "data_offsets": list(offsets)}


def test_reads_what_the_reference_library_writes(tmp_path):
    want = {
        "a": torch.randn(3, 5),
        "b": torch.randn(7).to(torch.bfloat16),
        "c": torch.randn(2, 2, 2).to(torch.float16),
        "scalar": torch.tensor(4.0),
    }
    save_file(want, tmp_path / "w.safetensors", metadata={"format": "pt"})
    got = load_safetensors(tmp_path / "w.safetensors")
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].dtype == want[name].dtype
        assert torch.equal(got[name], want[name])


@pytest.mark.parametrize(
    "header, data, length",
    [
        ({"a": entry()}, b"\0" * 4, None),  # data shorter than declared
        ({"a": entry()}, b"\0" * 12, None),  # data longer than declared
        ({"a": entry(shape=(3,))}, b"\0" * 8, None),  # shape disagrees with size
        ({"a": entry(shape=(-1, -2))}, b"\0" * 8, None),  # negative dimensions
        ({"a": entry(), "b": entry()}, b"\0" * 8, None),  # overlapping tensors
        ({"a": entry(offsets=(8, 16))}, b"\0" * 16, None),  # unexplained gap
        ({"a": entry(dtype="X9")}, b"\0" * 8, None),  # unknown dtype
        ({"a": {"dtype": "F32"}}, b"", None),  # missing fields
        ({"a": entry()}, b"\0" * 8, 1 << 60),  # absurd header length
        (b"not json", b"", None),
        (b"[]", b"", None),
    ],
)
def test_refuses_malformed_files(tmp_path, header, data, length):
    with pytest.raises(WeightsError):
        load_safetensors(write(tmp_path / "bad", header, data, length))


def test_refuses_truncated_length_field(tmp_path):
    (tmp_path / "bad").write_bytes(b"\1\2")
    with pytest.raises(WeightsError):
        load_safetensors(tmp_path / "bad")
