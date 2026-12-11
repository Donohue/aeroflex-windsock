"""An empty S3 listing (e.g. a transient blip at a day boundary) must leave gaps, not crash."""
import pandas as pd

from windsock import build as B


def test_empty_listings_give_gaps(monkeypatch):
    monkeypatch.setattr(B, "_list", lambda bucket, prefix: [])
    t = pd.DatetimeIndex(["2026-11-30 23:50", "2026-12-01 00:00"], tz="UTC")
    assert B.mrms_files(t, "rate") == [None, None]
    assert B.goes_files(t) == [None, None]
