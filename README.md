# Aeroflex Windsock

An open, observation-driven neural weather model for the next 6 hours at **Aeroflex–Andover Airport (12N), New Jersey**, and the 43 airports within about 150 km of it. It forecasts wind, gusts, temperature and dew point every 10 minutes out to 6 hours, from satellite, radar, surface stations and NOAA's HRRR model. It starts at 12N and will grow across the Northeast.

- **Live forecast:** https://aeroflex-windsock.vercel.app
- **Weights and model card:** https://huggingface.co/bthdonohue/aeroflex-windsock

> **Not an official forecast.** This is a research model. Don't use it for flight planning or any safety decision; get an official weather briefing.

<p align="center">
  <a href="https://aeroflex-windsock.vercel.app"><img src="docs/images/windsock.gif" alt="The wind sock filling and emptying as the slider moves through the 6-hour forecast" width="800"></a>
</p>

<p align="center">
  <a href="https://aeroflex-windsock.vercel.app"><img src="docs/images/screenshot.png" alt="Aeroflex Windsock forecast page: current wind and gust at 12N, the wind sock, and the 6-hour wind chart" width="800"></a>
</p>

*Shown with the site's sample data (`?sample`).*

## What's here

- `windsock/`: the data pipeline (GOES, MRMS, HRRR and station observations onto a 9 km grid), training samples and the live-forecast inputs
- `scripts/`: training, prediction, baseline scoring, the gradient-boosted point model and the live forecast job
- `infra/`: AWS jobs, IAM policies and the Terraform for the hourly live forecast
- `web/`: the forecast website
- `hf/`: the Hugging Face model card
- `docs/`: the plans: `training-plan.md` (MetNet-style training, costs and the 12N prototype; the one being followed) and `goes-east-plan.md` (overall GOES-East model and benchmarking)
- `DATA.md`: where the data lives and how to restore it

Code and weights are Apache-2.0.

## HRDPS archive job (`archive_hrdps.py`)

**Why HRDPS is the only feed to archive.** MSC Datamart keeps only about the last 24 hours of HRDPS, so anything not saved now is lost. The other sources already have permanent archives:

- **HRRR:** NOAA's archive on AWS, `s3://noaa-hrrr-bdp-pds`, 2014–present
- **METARs:** Iowa Environmental Mesonet

**What the job does.** It runs every hour. For each HRDPS cycle (00/06/12/18Z) that has published all 48 forecast hours and isn't in S3 yet, it:

1. Downloads these fields:
   - 10 m wind (u/v) and gust
   - 80 m wind (u/v)
   - 2 m temperature and dewpoint
   - Mean sea-level pressure
2. Crops them to a box about 440 km square around 12N, on the native 2.5 km grid.
3. Writes one compressed NetCDF per cycle to
   `s3://$WX_ARCHIVE_BUCKET/hrdps/YYYY/MM/DD/hrdps_YYYYMMDDTHHZ_12N.nc`

**When data is missing:**
- A missing field or forecast hour is filled with NaN and logged. Every file has the same variables and steps.
- If a field is missing at only some hours, the cycle isn't written yet, and it's retried next hour. Once the cycle is `WX_PARTIAL_AFTER_HOURS` old (default 18), it's written with whatever exists, because Datamart is about to drop it.
- A field missing at *every* hour usually means a wrong name in `FIELDS`. That doesn't block the write. Look for the "check the names in FIELDS" warning.
- Each file's attributes include `complete` (1/0), `n_missing_fields` and `missing`, which maps each missing field to its forecast hours as JSON.
- If one cycle fails, the error is logged and the run moves on to the next cycle. The exit code is 1 if any cycle failed.

**Testing so far.** Offline tests mock Herbie and S3 and cover complete cycles, gaps, retries and failures in a single cycle:

```bash
uv run --with xarray --with netcdf4 --with pytest pytest -q
```

The script hasn't run against real Datamart or S3 yet. Its first real run is step 6 of the setup below; watch the log.

### Setup on EC2

1. **Create the bucket** (us-east-1, next to the NOAA data):

   ```bash
   aws s3 mb s3://YOUR-BUCKET --region us-east-1
   ```

2. **Create an IAM role for the instance.** It needs `s3:PutObject` and `s3:GetObject` on `arn:aws:s3:::YOUR-BUCKET/*`, and `s3:ListBucket` on `arn:aws:s3:::YOUR-BUCKET`. `ListBucket` is what makes a missing key return a 404 instead of a 403.

3. **Launch the instance.**
   - Type: t4g.small (ARM), Amazon Linux 2023, 30 GB gp3. Each cycle downloads a few GB of full-domain GRIB files before cropping, which is why the disk needs room.
   - Attach the role from step 2.
   - Expected cost: roughly $15/month for the instance and disk. S3 for the archive is under $1/month.

4. **Install the Python environment:**

   ```bash
   curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
   bash Miniforge3-Linux-aarch64.sh -b
   ~/miniforge3/bin/mamba create -y -n wx -c conda-forge python=3.12 herbie-data xarray cfgrib eccodes netcdf4 boto3
   ```

5. **Install cron.** Amazon Linux 2023 doesn't ship it:

   ```bash
   sudo dnf install -y cronie && sudo systemctl enable --now crond
   ```

6. **Run it once by hand and check the output:**

   ```bash
   WX_ARCHIVE_BUCKET=YOUR-BUCKET ~/miniforge3/envs/wx/bin/python archive_hrdps.py
   aws s3 ls s3://YOUR-BUCKET/hrdps/ --recursive
   ```

7. **Schedule it hourly** with `crontab -e`. `flock` stops runs from overlapping.

   ```
   25 * * * * cd $HOME/cavu && WX_ARCHIVE_BUCKET=cavu-wx-rgz2b4 AWS_DEFAULT_REGION=us-east-1 TMPDIR=$HOME/tmp /usr/bin/flock -n /tmp/hrdps.lock $HOME/miniforge3/envs/wx/bin/python archive_hrdps.py >> $HOME/hrdps.log 2>&1
   ```

   `TMPDIR=$HOME/tmp` matters (create it with `mkdir -p ~/tmp`). On Amazon Linux 2023, `/tmp` is a RAM-backed tmpfs of about 900 MB on a t4g.small, and Herbie keeps full GRIB files there while each forecast hour is processed.

**As deployed (Nov 2026):** `i-08d3ae923e25ee696` (t4g.small, AL2023, `wx-archiver` role, no inbound ports). Reach it through SSM Session Manager. There's no SSH key. The code is in `~/cavu` and the log is `~/hrdps.log`.

8. **Watch the log for a day:** `tail -f ~/hrdps.log`. You should see four cycles a day get archived.

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `WX_ARCHIVE_BUCKET` | required | S3 bucket |
| `WX_ARCHIVE_PREFIX` | `hrdps` | Key prefix |
| `WX_BOX_HALF_DEG` | `2.0` | Crop half-width in degrees of latitude (~220 km) |
| `WX_LOOKBACK_HOURS` | `30` | How far back to look for unarchived cycles |
| `WX_MAX_FXX` | `48` | Last forecast hour |
| `WX_PARTIAL_AFTER_HOURS` | `18` | Cycle age after which gaps no longer block writing |

### Things to verify on the first real run

- **HRDPS URL layout.** The script goes through Herbie's HRDPS template, which currently uses `https://dd.weather.gc.ca/YYYYMMDD/WXO-DD/model_hrdps/continental/2.5km/...`. MSC has reorganized this layout before. If cycles never complete, upgrade Herbie and check that URL in a browser.
- **Field names.** If one name doesn't exist (for example `DPT` at `AGL-2m`), the log shows a "missing" warning for that field. Swap it in `FIELDS`, e.g. `DEPR`, the dewpoint depression.
- **File size.** Each cycle should be roughly 15–30 MB.
