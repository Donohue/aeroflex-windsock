#!/usr/bin/env python3
"""
Download IEM ASOS history for many stations with few requests, then split it
into one CSV per station (same format as fetch_iem_history.sh).

IEM rate-limits rapid requests (HTTP 429), so this asks for BATCH stations per
request and waits PAUSE seconds between requests, backing off on 429.

Usage:
  python3 scripts/fetch_iem_batch.py in_crop 2023-01-01 2023-02-01
Output:
  data/raw/iem/<SID>_<YYYY-MM>_<YYYY-MM>.csv  (header-only file if a station had no reports)
"""

from __future__ import annotations

import csv
import io
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/iem"
BATCH = 40
PAUSE = 10
FIELDS = ["tmpf", "dwpf", "sknt", "drct", "gust", "alti", "mslp", "metar"]
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"


def request(stations: list[str], start: str, end: str) -> str:
    y1, m1, d1 = (int(x) for x in start.split("-"))
    y2, m2, d2 = (int(x) for x in end.split("-"))
    q = "&".join(f"station={s}" for s in stations)
    q += "&" + "&".join(f"data={f}" for f in FIELDS)
    q += (f"&year1={y1}&month1={m1}&day1={d1}&year2={y2}&month2={m2}&day2={d2}"
          "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no"
          "&report_type=3&report_type=4")
    wait = 60
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=900) as r:
                return r.read().decode()
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            print(f"  429 from IEM; waiting {wait}s", flush=True)
            time.sleep(wait)
            wait *= 2
    raise RuntimeError("unreachable")


def main(col: str, start: str, end: str) -> None:
    tag = f"{start[:7]}_{end[:7]}"
    with open(ROOT / "config/stations.csv") as f:
        sids = [r["sid"] for r in csv.DictReader(f) if r[col] == "True"]
    todo = [s for s in sids if not (OUT / f"{s}_{tag}.csv").exists()]
    print(f"{len(sids)} stations, {len(todo)} to fetch, {len(todo) // BATCH + 1} requests", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for k in range(0, len(todo), BATCH):
        chunk = todo[k : k + BATCH]
        text = request(chunk, start, end)
        reader = csv.reader(io.StringIO(text))
        header = next(reader)
        rows: dict[str, list[list[str]]] = {s: [] for s in chunk}
        for row in reader:
            rows.setdefault(row[0], []).append(row)
        for s in chunk:
            with open(OUT / f"{s}_{tag}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(rows.get(s, []))
        n_rows = sum(len(v) for v in rows.values())
        print(f"[{k + len(chunk)}/{len(todo)}] {n_rows} reports", flush=True)
        time.sleep(PAUSE)
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
