# Data: where it lives and how to get it

S3 is the master copy. `data/` on any machine is a local cache that git ignores, so you can delete it and fetch it again whenever you like.

**Bucket:** `s3://cavu-wx-rgz2b4` (us-east-1, AWS account under the `personal` CLI profile)

| Prefix | What | Size | Local path |
|---|---|---|---|
| `raw/iem/` | IEM METAR histories, Oct 2022 – Sep 2026, for the 57 output-box stations (`<SID>_2022-10_2026-10.csv`); Jan 2023 for all 747 crop stations (`<SID>_2023-01_2023-02.csv`); `networks/*_ASOS.geojson` station metadata | ~550 MB | `data/raw/iem/` |
| `raw/hrrr/` | HRRR terrain (HGT) and land mask (LAND) for 2023-01-15 00Z: static fields and grid check | 2 MB | `data/raw/hrrr/` |
| `hrdps/` | HRDPS cycles from the archiver on `i-08d3ae923e25ee696`, one NetCDF per cycle | ~15–30 MB per cycle | not needed locally |
| `raw/baselines/` | Baseline inputs: HRRR point forecasts (`hrrr_points/hrrr_points_YYYY-MM.csv.gz`, Oct 2024 – Sep 2025) and LAMP for K12N/KFWN/KMMU (`lamp/`) | ~80 MB | `data/baselines/` |
| `zarr/` | Training-ready samples. `2023-01.zarr` (5.7 GB) and build logs in `zarr/logs/` | ~6 GB per month | not needed locally |
| `raw/baselines/point_model/` | Gradient-boosted point model forecasts for the validation year (`point_2024-10_2025-09.csv.gz`), from `scripts/point_model.py`. The top-level file is the current version (v3); `v1/`, `v2/` and `v3/` keep each version | ~80 MB each | `data/baselines/point_model/` |
| `raw/baselines/hrrr_points/` | (also) train years Oct 2022 – Sep 2024 for the point model | ~100 MB | `data/baselines/hrrr_points/` |
| `raw/baselines/hrrr_extra/` | Extra HRRR fields at the output-box stations for gust work (`extract_hrrr_points.py --extra`), Oct 2022 – Sep 2025, plus `logs/` | see `aws s3 ls` | `data/baselines/hrrr_extra/` |
| `raw/baselines/nbm/` | NBM hourly station guidance (NBH) for the validation year, from `scripts/extract_nbm.py` | ~140 MB | `data/baselines/nbm/` |
| `scores/baselines/` | Baseline scorecard for the validation year (`.csv` and `.txt`) | small | `data/baselines/scores.csv` |
| `code/` | Code tarball used by EC2 user-data until it switches to git clone | small | |
| `checkpoints/` | Model checkpoints. **Deleted automatically after 30 days.** | | |
| `scores/` | Baseline and model scorecards | | |

## Setting up a new computer

1. Install the AWS CLI. Then set up the `personal` profile, using `aws login --profile personal` or `aws configure --profile personal` with region `us-east-1`. Check it:
   ```bash
   aws sts get-caller-identity --profile personal   # should show account 630588206808
   ```
2. From the repo root, fetch the raw data:
   ```bash
   aws s3 sync s3://cavu-wx-rgz2b4/raw/iem/  data/raw/iem/  --profile personal
   aws s3 sync s3://cavu-wx-rgz2b4/raw/hrrr/ data/raw/hrrr/ --profile personal
   aws s3 sync s3://cavu-wx-rgz2b4/raw/baselines/ data/baselines/ --profile personal
   ```
   `sync` only downloads what's missing or changed, so running it again is cheap.

## Rebuilding from the original sources

If S3 is ever lost, everything in `raw/` can be downloaded again:
- **IEM station histories:** run `scripts/fetch_iem_history.sh in_output`. It reads `config/stations.csv`, waits 2 s between stations to go easy on IEM's servers, and skips files that already exist.
- **IEM network metadata:** `https://mesonet.agron.iastate.edu/geojson/network/<NET>_ASOS.geojson`, where NET is a state code (`NJ`, `NY`, …) or a Canadian code (`CA_ON`, `CA_QC`, …).
- **HRRR static fields:** download the HGT:surface and LAND:surface byte ranges of `noaa-hrrr-bdp-pds/hrrr.20230115/conus/hrrr.t00z.wrfsfcf00.grib2`, using its `.idx` file to find the ranges.

`hrdps/` **can't** be rebuilt, because MSC Datamart keeps only about 24 hours. It exists only in S3.

## Uploading new raw data

```bash
aws s3 sync data/raw/iem/ s3://cavu-wx-rgz2b4/raw/iem/ --exclude ".queue" --exclude "*.part" --profile personal
```
