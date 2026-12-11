"""
Batched Zarr writes in windsock.build (BlockWriter); local temp store, no downloads.

Run with:
  uv run --with zarr --with numcodecs --with pandas --with pyproj --with numpy --with pytest \
    pytest -q tests/test_build_writes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
zarr = pytest.importorskip("zarr")
from windsock import build as B  # noqa: E402

NT, NP, NY, NX = 50, 3, 4, 5  # 50 steps: not a multiple of the block or the chunk


def make(tmp_path, name):
    root = zarr.open_group(str(tmp_path / name), mode="w", zarr_format=2)
    return root.create_array("a", shape=(NT, NP, NY, NX), chunks=(B.TIME_CHUNK, NP, NY, NX),
                             dtype="float16", fill_value=np.nan)


def steps(seed):
    rng = np.random.default_rng(seed)
    have = rng.random(NT) > 0.3  # some steps missing (None from workers)
    have[12:24] = False  # two whole chunks with no data
    vals = rng.normal(size=(NT, NP, NY, NX)).astype("float16")
    return have, vals


@pytest.mark.parametrize("block", [6, 12, 144])
def test_whole_step_writes_match_one_at_a_time(tmp_path, block):
    have, vals = steps(0)
    ref, out = make(tmp_path, "ref"), make(tmp_path, "out")
    for k in range(NT):
        if have[k]:
            ref[k] = vals[k]
    w = B.BlockWriter(out, NT, out.shape[1:], np.float16, block=block)
    for k in range(NT):
        if have[k]:
            w.put(k, vals[k])
    w.close()
    np.testing.assert_array_equal(np.asarray(out[...]), np.asarray(ref[...]))


def test_per_product_passes_match(tmp_path):
    # MRMS: one pass per product writes [block, p] slices into shared chunks.
    ref, out = make(tmp_path, "ref"), make(tmp_path, "out")
    for p in range(NP):
        have, vals = steps(p + 1)
        for k in range(NT):
            if have[k]:
                ref[k, p] = vals[k, p]
        w = B.BlockWriter(out, NT, out.shape[2:], np.float16, index=(p,), block=12)
        for k in range(NT):
            if have[k]:
                w.put(k, vals[k, p])
        w.close()
    np.testing.assert_array_equal(np.asarray(out[...]), np.asarray(ref[...]))


def test_nothing_written_stays_fill(tmp_path):
    out = make(tmp_path, "out")
    B.BlockWriter(out, NT, out.shape[1:], np.float16).close()
    assert np.isnan(np.asarray(out[...], dtype=np.float32)).all()


class Broken:
    """An array whose writes fail, like an S3 error on a background thread."""
    chunks = (B.TIME_CHUNK, NP, NY, NX)

    def __setitem__(self, sel, value):
        raise OSError("simulated S3 failure")


def test_write_errors_surface():
    w = B.BlockWriter(Broken(), NT, (NP, NY, NX), np.float16, block=6)
    with pytest.raises(OSError, match="simulated"):
        for k in range(NT):
            w.put(k, np.zeros((NP, NY, NX), np.float16))
        w.close()


def test_block_must_align_to_chunks(tmp_path):
    out = make(tmp_path, "out")
    with pytest.raises(AssertionError):
        B.BlockWriter(out, NT, out.shape[1:], np.float16, block=10)
