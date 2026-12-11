#!/usr/bin/env python3
"""
Extract NBM hourly station guidance (the NBH text bulletin) for our output-box
stations, one gzipped CSV per month.

Source: s3://noaa-nbm-grib2-pds/blend.YYYYMMDD/HH/text/blend_nbhtx.tHHz (public,
about 29 MB per hourly run, about 9,600 stations, 25 hourly columns from 1 h
ahead). Each station block is fixed width: a 5-character element label, then
3-character columns.

Output rows: runtime, station (our sid, e.g. 12N), ftime, lead_h, available
(the bulletin's S3 LastModified, to check how late runs land) and the elements
below in the bulletin's own units: TMP/DPT in deg F, WDR in tens of degrees,
WSP/GST/GSD in kt, SKY %, P01 %, CIG in hundreds of ft (-88 = no ceiling),
VIS in tenths of a mile, LCB in hundreds of ft.

Runs that are missing or fail to parse are logged and skipped.

Usage:
  uv run --with boto3 --with pandas scripts/extract_nbm.py 2024-09-30 2025-10-01 data/baselines/nbm
  (start inclusive, end exclusive; run on EC2 in us-east-1, since the year is ~250 GB)
"""

from __future__ import annotations

import csv
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "noaa-nbm-grib2-pds"
ELEMENTS = ["TMP", "DPT", "SKY", "WDR", "WSP", "GST", "GSD", "P01", "CIG", "VIS", "LCB"]
log = logging.getLogger("extract_nbm")


def nbm_ids(table: pd.DataFrame) -> dict[str, str]:
    """NBM station id -> our sid, for the output-box stations (3-letter US ids get a K prefix)."""
    sids = table.loc[table["role"].isin(["target", "holdout", "excluded"]), "sid"]
    return {(f"K{s}" if len(s) == 3 else s): s for s in sids}


def parse_block(lines: list[str]) -> dict[str, list[float | None]]:
    """Fixed-width element rows of one station block -> {element: 25 values}."""
    out = {}
    for ln in lines:
        name = ln[:5].strip()
        if name not in ELEMENTS:
            continue
        vals = []
        for i in range(5, len(ln.rstrip()), 3):
            cell = ln[i:i + 3].strip()
            vals.append(float(cell) if cell else None)
        out[name] = vals
    return out


def parse_bulletin(text: str, ids: dict[str, str], runtime: pd.Timestamp) -> list[dict]:
    rows = []
    lines = text.splitlines()
    for k, ln in enumerate(lines):
        parts = ln.split(None, 2)
        if len(parts) < 3 or parts[0] not in ids or not parts[1] == "NBM":
            continue
        # Block: header, UTC row, then elements until the next blank line or header.
        j = k + 2
        while j < len(lines) and lines[j].strip() and " NBM V" not in lines[j]:
            j += 1
        el = parse_block(lines[k + 2:j])
        n = len(el.get("TMP", []))
        for c in range(n):
            r = {"runtime": runtime, "station": ids[parts[0]], "lead_h": c + 1,
                 "ftime": runtime + pd.Timedelta(hours=c + 1)}
            for e in ELEMENTS:
                v = el.get(e, [])
                r[e.lower()] = v[c] if c < len(v) else None
            rows.append(r)
    return rows


def fetch(s3, runtime: pd.Timestamp, ids):
    key = f"blend.{runtime:%Y%m%d}/{runtime:%H}/text/blend_nbhtx.t{runtime:%H}z"
    for attempt in range(3):
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=key)
            text = obj["Body"].read().decode("ascii", errors="replace")
            rows = parse_bulletin(text, ids, runtime)
            for r in rows:
                r["available"] = obj["LastModified"]
            return runtime, rows, None
        except s3.exceptions.NoSuchKey:
            return runtime, [], "missing"
        except Exception as e:  # noqa: BLE001 - retried, then logged
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    return runtime, [], err


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start, end, out_dir = pd.Timestamp(sys.argv[1], tz="UTC"), pd.Timestamp(sys.argv[2], tz="UTC"), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 48
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / "config/stations.csv", keep_default_na=False)
    ids = nbm_ids(table)
    s3 = boto3.client("s3", region_name="us-east-1",
                      config=Config(signature_version=UNSIGNED, max_pool_connections=workers + 4))

    t0 = time.time()
    fields = ["runtime", "station", "ftime", "lead_h", "available"] + [e.lower() for e in ELEMENTS]
    bad = []
    for month_start in pd.date_range(start.normalize().replace(day=1), end, freq="MS", tz="UTC"):
        lo, hi = max(start, month_start), min(end, month_start + pd.offsets.MonthBegin(1))
        runs = pd.date_range(lo, hi, freq="h", inclusive="left")
        if not len(runs):
            continue
        rows = []
        with ThreadPoolExecutor(workers) as ex:
            for runtime, r, err in ex.map(lambda t: fetch(s3, t, ids), runs):
                if err:
                    bad.append((runtime, err))
                rows.extend(r)
        path = out_dir / f"nbm_{month_start:%Y-%m}.csv.gz"
        df = pd.DataFrame(rows, columns=fields).sort_values(["runtime", "station", "lead_h"])
        df.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
        late = (pd.to_datetime(df["available"], utc=True) - pd.to_datetime(df["runtime"], utc=True)
                > pd.Timedelta(hours=2)).groupby(df["runtime"]).any().sum() if len(df) else 0
        log.info("%s: %d runs, %d rows, %d stations, %d runs later than runtime+2h, %d missing/failed so far (%.0f s)",
                 path.name, df["runtime"].nunique(), len(df), df["station"].nunique(), late, len(bad), time.time() - t0)
    for runtime, err in bad:
        log.warning("no bulletin for %s: %s", runtime, err)
    log.info("done: %d missing/failed runs in %.1f min", len(bad), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
