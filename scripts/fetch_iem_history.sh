#!/usr/bin/env bash
# Download IEM ASOS history (routine + special METARs) for stations listed in
# config/stations.csv, one at a time, skipping files that already exist.
#
# Usage: scripts/fetch_iem_history.sh [column] [start YYYY-MM-DD] [end YYYY-MM-DD]
#   defaults: in_output 2022-10-01 2026-10-01 (end is exclusive)
#   e.g. scripts/fetch_iem_history.sh in_crop 2023-01-01 2023-02-01
set -euo pipefail
cd "$(dirname "$0")/.."
COL="${1:-in_output}"
START="${2:-2022-10-01}"
END="${3:-2026-10-01}"
IFS=- read -r Y1 M1 D1 <<< "$START"
IFS=- read -r Y2 M2 D2 <<< "$END"
TAG="${Y1}-${M1}_${Y2}-${M2}"
[[ "$START" == 2022-10-01 && "$END" == 2026-10-01 ]] && TAG="2022-10_2026-10"
OUT=data/raw/iem
mkdir -p "$OUT"

python3 - "$COL" <<'PY' > "$OUT/.queue"
import csv, sys
col = sys.argv[1]
for r in csv.DictReader(open("config/stations.csv")):
    if r[col] == "True":
        print(r["sid"])
PY

n=$(wc -l < "$OUT/.queue" | tr -d ' ')
i=0
while read -r sid; do
  i=$((i + 1))
  f="$OUT/${sid}_${TAG}.csv"
  if [[ -s "$f" ]]; then echo "[$i/$n] $sid exists"; continue; fi
  url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=${sid}&data=tmpf&data=dwpf&data=sknt&data=drct&data=gust&data=alti&data=mslp&data=metar&year1=${Y1}&month1=${M1#0}&day1=${D1#0}&year2=${Y2}&month2=${M2#0}&day2=${D2#0}&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4"
  if curl -sS -f -m 600 --retry 3 --retry-delay 10 -o "$f.part" "$url"; then
    mv "$f.part" "$f"; echo "[$i/$n] $sid $(wc -l < "$f" | tr -d ' ') lines"
  else
    rm -f "$f.part"; echo "[$i/$n] $sid FAILED"
  fi
  sleep 1  # be polite to IEM
done < "$OUT/.queue"
echo "done"
