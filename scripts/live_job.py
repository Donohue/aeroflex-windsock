#!/usr/bin/env python3
"""
Entrypoint of the live forecast container (infra/live/Dockerfile), run hourly on
Fargate at :20 (infra/terraform/live).

  1. Fetch the model (best.pt, stats.json, risk_cutoffs.json) from s3://$BUCKET/models/$MODEL/.
  2. Run scripts/live_forecast.py for the latest whole hour (extra arguments are passed
     through, e.g. --issue ... --compare ... for a parity run).
  3. Upload to the project bucket:
       live/forecasts/YYYY/MM/DD/forecast_<T>.csv.gz   every box station x lead
       live/runs/YYYY/MM/DD/run_<T>.json               timing, missing inputs, memory
       live/stores/<T>/                                the built inputs, at STORE_HOURS (parity checks)
     and, for live runs only (no --issue), publish the website file to $PUBLIC_BUCKET:
       forecast.json                                   Cache-Control max-age=300
       history/YYYY/MM/DD/<T>.json
  4. On failure: email the log tail through $TOPIC_ARN and exit 2 (the EventBridge
     alert for stopped tasks ignores exit code 2, so a failure emails once).

Env: BUCKET, MODEL, PUBLIC_BUCKET, TOPIC_ARN, STORE_HOURS (e.g. "0,12"), THREADS, LEADS.
"""

from __future__ import annotations

import collections
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import boto3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/live")


def env(name, default=None):
    v = os.environ.get(name, default)
    if v is None:
        raise SystemExit(f"missing env {name}")
    return v


def main():
    bucket, model = env("BUCKET"), env("MODEL")
    public, topic = os.environ.get("PUBLIC_BUCKET", ""), os.environ.get("TOPIC_ARN", "")
    extra = sys.argv[1:]
    live_run = "--issue" not in extra
    s3 = boto3.client("s3")
    tail = collections.deque(maxlen=80)
    try:
        md = WORK / "model" / model
        md.mkdir(parents=True, exist_ok=True)
        for f in ("best.pt", "stats.json", "risk_cutoffs.json"):
            s3.download_file(bucket, f"models/{model}/{f}", str(md / f))
        out = WORK / "out"
        cmd = [sys.executable, str(ROOT / "scripts/live_forecast.py"), "--model-dir", str(md), "--out", str(out),
               "--issue", "now", "--delay", "15min", "--retries", "4", "--retry-wait", "180",
               "--leads", os.environ.get("LEADS", "30min"), "--threads", os.environ.get("THREADS", "2"),
               "--workers", "2", *extra]   # later --issue wins (argparse keeps the last)
        print("running:", " ".join(cmd), flush=True)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
        for line in p.stdout:
            sys.stdout.write(line)
            if "Warning" not in line:
                tail.append(line.rstrip())
        if p.wait() != 0:
            raise RuntimeError(f"live_forecast.py exited {p.returncode}")

        run_file = max(out.glob("run_*.json"), key=lambda f: f.stat().st_mtime)
        run = json.loads(run_file.read_text())
        T = pd.Timestamp(run["issue"])
        s, day = f"{T:%Y%m%dT%H%M}", f"{T:%Y/%m/%d}"
        csv = out / f"forecast_{s}.csv"
        s3.put_object(Bucket=bucket, Key=f"live/forecasts/{day}/forecast_{s}.csv.gz",
                      Body=gzip.compress(csv.read_bytes()), ContentType="text/csv", ContentEncoding="gzip")
        s3.upload_file(str(run_file), bucket, f"live/runs/{day}/run_{s}.json")
        if T.hour in {int(h) for h in os.environ.get("STORE_HOURS", "").split(",") if h.strip()} or not live_run:
            for f in (out / "stores").rglob("*"):
                if f.is_file():
                    s3.upload_file(str(f), bucket, f"live/stores/{s}/{f.relative_to(out / 'stores')}")
        if live_run and public:
            body = (out / "forecast.json").read_bytes()
            s3.put_object(Bucket=public, Key="forecast.json", Body=body, ContentType="application/json",
                          CacheControl="public, max-age=300")
            s3.put_object(Bucket=public, Key=f"history/{day}/{s}.json", Body=body, ContentType="application/json",
                          CacheControl="public, max-age=86400")
            s3.put_object(Bucket=bucket, Key="live/latest/forecast.json", Body=body, ContentType="application/json")
        print(f"published {s} (live={live_run}); missing inputs: {run['missing'] or 'none'}", flush=True)
    except Exception as e:
        msg = f"Aeroflex Windsock live forecast FAILED: {e}\n\nLast log lines:\n" + "\n".join(tail)
        print(msg, flush=True)
        if topic:
            boto3.client("sns").publish(TopicArn=topic, Subject="cavu: live forecast FAILED"[:100], Message=msg[:250_000])
        sys.exit(2)


if __name__ == "__main__":
    main()
