# Project context for Claude Code

This repo builds an observation-driven, MetNet-style neural weather model that starts at 12N (Aeroflex–Andover, NJ) and grows outward. It's an open-weight research project. Nothing it produces is an official forecast.

The plans are in `docs/`: `goes-east-plan.md`, `coastal-wind-plan.md` (not exported yet) and `training-plan.md`. `training-plan.md` is the one to follow. Its "Shoestring prototype" and "Hero site: 12N" sections define the current scope. The decisions below override the docs where they differ.

## Decisions (Nov 2026)

- **Compute:** train on rented GPUs, using a GPU-focused cloud or spot instances. Use the local Mac mini for everything else:
  - data pipeline development
  - the baseline scoring harness
  - the gradient-boosted point model
  - the Step 6 smoke test and per-step timing
- **Grid:**
  - Preprocess the **Northeast plus an upstream margin** from the start, at **9 km** on HRRR's Lambert projection. The Northeast is about 38–47N and 80–66W. The margin is about 500–700 km, giving roughly 2,400 km square, or about 270×270. Set the exact extent in Step 3.
  - Why 9 km and not the docs' 8 km: each cell is exactly a 3×3 block of HRRR's 3 km cells. HRRR regrids by plain averaging, and the 192×192 crop covers 1,728 km of context.
  - The seed model trains on a 192×192 crop from that grid, centered on 12N.
  - Cropping a bigger box costs almost nothing extra, because GOES, MRMS and HRRR are downloaded as full-CONUS files either way. Growing to the Northeast later means changing the target stations and sample centers, not rerunning the pipeline.
- **Growing to the Northeast:** tile it, MetNet-style. Keep the same patch geometry and center samples across the region. Don't stretch one output box to 1,000 km, which would leave too little upstream context for 12 h leads.
- **HRDPS:** removed from the baselines and from the point model's inputs. No archive covers the train, validation or test splits yet.
  - Pending check: does CaSPAr (caspar-data.ca) hold HRDPS for Oct 2022 – Sep 2026, including gust and 80 m wind, under a usable license? If it does, backfill from CaSPAr and restore HRDPS as the plan describes.
  - Until then, keep `archive_hrdps.py` running as cheap insurance, on the Mac mini or a t4g.nano.

## Current scope (shoestring, budget cap $5k)

- **Grid:** see Decisions. The seed model uses a 192×192 crop centered on 41.0086N 74.7380W.
- **Output:** about 200–300 km square around 12N. Targets are every ASOS/AWOS station in that region, with a per-station embedding.
- **Leads:** 0–6 h only for now. 0–12 h comes next, and 0–24 h is a possible later stage, each only if the previous stage beats HRRR at 12N. 24 h would need a coarse wide-context input of about 4,000–5,000 km, and the HRRR subset would become required.
- **GPU budget for the 0–6 h stage:** about $400–1,500 (6–8 runs).
- **Inputs:**
  - 8 GOES-East ABI bands
  - MRMS
  - Gridded station observations
  - Optional HRRR analysis subset of about 30 channels
  - Static fields
- **Named scoring sites:** K12N, KFWN, KMMU.
- **Baselines:**
  - persistence
  - raw HRRR
  - NBM/LAMP
  - a gradient-boosted point model, with HRRR, GFS, NBM and nearby observations as inputs
  - HRDPS only if the CaSPAr check succeeds
- **Data split:**
  - Train: Oct 2022 – Sep 2024
  - Validate: Oct 2024 – Sep 2025
  - Test: Oct 2025 – Sep 2026, frozen. Never tune on it.
  - `goes-east-plan.md` trains from Oct 2020. The shoestring uses two years.

## Conventions

- **AWS account:** the `personal` CLI profile (account 630588206808). Always pass `--profile personal`, or set `AWS_PROFILE=personal`. The `default` profile is a different account.
- **Project bucket:** `s3://cavu-wx-rgz2b4` (us-east-1). Prefixes: `raw/`, `hrdps/`, `zarr/`, `checkpoints/`, `scores/`.
- **IAM and infrastructure:** policy and config JSON files are in `infra/`. EC2 roles: `wx-compute` (preprocessing and training) and `wx-archiver` (HRDPS job only).
- **Region:** AWS us-east-1, where the NOAA buckets are: `noaa-goes16`, `noaa-goes19`, `noaa-mrms-pds`, `noaa-hrrr-bdp-pds`.
- **GOES satellites:** GOES-16 through Apr 2025, GOES-19 after. Give the satellite ID as an input and check each band for distribution shift.
- **Station history:** Iowa Environmental Mesonet.
- **HRDPS:** comes from MSC Datamart, which keeps only about 24 h. `archive_hrdps.py` saves it hourly to S3. See Decisions.
- **Training-ready data:** Zarr, chunked by time.
- **Data locations and restore steps:** `DATA.md`. S3 is the master copy, and `data/` is a local cache.

## Status

- [x] Step 2: HRDPS archive job (`archive_hrdps.py`).
  - Hardened: failures are caught per cycle, gaps are filled with NaN, and temporary gaps are retried until the cycle is 18 h old.
  - Offline tests are in `tests/`.
  - Live since 2026-11-11 on `i-08d3ae923e25ee696`. The first cycle (20261111T12Z, 38 MB) is in S3.
- [ ] Check CaSPAr's HRDPS coverage. caspar-data.ca was unreachable on 2026-11-11; next step is to email caspar.data@uwaterloo.ca.
- [x] Step 1: AWS workspace
  - Bucket with lifecycle rules, the `wx-compute` and `wx-archiver` roles, the S3 gateway endpoint and the `cavu-monthly` budget are set up.
  - The G-family spot quota request is pending. On-demand G is 768 vCPUs.
- [x] Step 3: grid (Northeast plus margin) and station list
  - [x] `windsock/grid.py`: DOMAIN is 218×233 cells at 9 km, verified against HRRR's own coordinates. CROP_12N is 192×192, shifted 8 cells west because HRRR ends about 804 km east of 12N. OUTPUT_12N is 33×33 (297 km).
  - [x] `config/stations.csv`: 989 IEM stations in the domain, 747 in the crop and 57 in the output box. The output box has 46 targets, 7 holdouts (frozen) and 4 excluded.
  - [x] Raw HRRR terrain and land mask, plus IEM histories for the 57 output-box stations, are in `data/raw/` on the Mac, not in git.
  - [x] K12N record checked (`scripts/check_station_record.py`). Usable as a target.
    - Hourly coverage is about 99% in train and test, but the station was down 2025-01-22 to 2025-02-24, in the validation year.
    - It reports no visibility or sky condition, so ceiling and visibility targets must come from FWN and MMU.
    - Sustained wind is about 0.87× FWN's, and only about 160 hourly reports per year reach 10 kt or more. Gust-threshold scores at 12N will rest on small samples, so pool them with FWN, MMU and the other stations.
    - QC is required: MMU has a 148 kt gust on 2026-03-21.
- [x] Step 4: one month of training samples, end to end
  - `s3://cavu-wx-rgz2b4/zarr/2023-01.zarr`: 5.66 GB, 4,470 ten-minute steps plus 746 HRRR hours. No failed files.
  - Built by `windsock/build.py` on an on-demand c7i.4xlarge with `infra/build-month-userdata.sh` in 53 min, about $0.65. Measured stage times: GOES 14 min, MRMS 12 min per product, HRRR 2 min.
  - The main process writes each step to S3 one at a time, which is the bottleneck (CPU about 25% busy). Batch the writes before the backfill.
  - Spot requests fail with "no capacity" on every type and zone (account-level), so this used on-demand. Ask AWS about it on the open quota case.
  - Checks: GOES-16 for every step, about 2% NaN (edge of the CONUS scan). MRMS about 11% NaN (no radar coverage). HRRR complete. About 680 station cells reporting per step. At :00 steps, 86% of targets are filled, and 98% for 12N.
  - Jan 2023 was very warm at 12N: mean 4.4 °C, range −4.4 to 18.3 °C.
  - Backfill estimate for 24 months at the current speed: about 21 instance-hours (about $15 on-demand) and about 136 GB of Zarr (about $3/month).
- [x] Step 5: baseline scoring harness. Persistence, HRRR, LAMP, NBM and the gradient-boosted point model (v3) are scored.
  - `scripts/score_baselines.py` covers the validation year (Oct 2024 – Sep 2025), issued hourly at leads 1–6 h. Each metric compares sources on identical cases.
  - Results are in `data/baselines/scores.csv` and `s3://cavu-wx-rgz2b4/scores/baselines/`.
  - HRRR points come from `s3://hrrrzarr` via `scripts/extract_hrrr_points.py` (3 tiles, about 2.5 h on the Mac). Runs from T−1 h.
  - **HRRR u/v are grid-relative.** Rotate them by `CONE*(lon+97.5)` with CONE = sin(38.5°); this was verified on 14,708 cases, cutting direction bias from −11° to +3°. The training Zarr's HRRR u/v are still grid-relative, so fix `windsock/hrrr.py` before the backfill.
  - IEM archives only the 00/06/12/18Z LAMP runs, so LAMP tables cover issue times 01/07/13/19Z only.
  - Findings:
    - Persistence wins at 1 h. HRRR overtakes temperature by about 2 h and wind by about 3 h.
    - Raw HRRR gust is biased high by about 5 kt across the region and about 8 kt at 12N. Wind speed is about 3 kt too high at 12N, which is sheltered.
    - LAMP beats persistence and raw HRRR at 12N, FWN and MMU. At 12N it scores about 0.8–1.1 K temperature MAE, about 2.4 kt vector RMSE, about 2.2 kt gust MAE and about 17° direction MAE.
    - NBM (`scripts/extract_nbm.py`, EC2 job `infra/nbm-userdata.sh`, 2026-11-13, 34 min): hourly NBH bulletins for the validation year, 0 runs missing, in `raw/baselines/nbm/`. It covers 52 of 53 output-box stations (no OQN). Each issue uses the newest run published by then (80% the T−1 h run). NBM is steady across leads but its gust runs about +4–5 kt high, so it scores well on gust calls and badly on gust MAE (about 5 kt at 12N).
    - Scorecard extras (2026-11-16): big-miss rates (> 3 °F, > 5 kt, > 30°) and high-impact groups, "gusty" (obs gust ≥ 20 kt) and "changing" (wind ≥ 10 kt or T ≥ 3 K change since issue), at all targets, at the named sites, and for 12N+FWN+MMU pooled at LAMP hours. Hours selected on the observation favor sources that run high, so read them with the full tables.
    - The point model (`scripts/point_model.py`) is the strongest baseline, and the one the neural model has to beat. Versions are kept in `raw/baselines/point_model/v1/`, `v2/` and `v3/`; the top-level file is the current version (v3).
      - v1 (2026-11-13): HRRR at the station, latest obs and changes, FWN and MMU, time and station. 61 features, 54 min on the Mac.
      - v2 (2026-11-16): adds recent gustiness (1 h and 3 h peak gust, gust reports in 3 h) and upstream MPO, AVP, BGM and MDT. 94 features. Small gains only.
      - v3 (2026-11-16, EC2 c7i.8xlarge, 39 min of training, `infra/point-model-userdata.sh`): adds HRRR mixing fields from `raw/baselines/hrrr_extra/` (`extract_hrrr_points.py --extra`, EC2 job `infra/hrrr-extra-userdata.sh`, about 4 h): 80 m, 925 and 850 hPa wind, hourly max 10 m wind, 925/850 hPa temperature, PBL height, friction velocity, CAPE and reflectivity. 115 features. Modest gains: all-target T MAE 0.79 → 0.76 K, vector RMSE 3.23 → 3.18 kt, gust MAE 2.48 → 2.43 kt.
      - At 12N, at LAMP hours, 1 h / 6 h (v1): temperature MAE 0.59 / 1.10 K (LAMP 0.81 / 1.12), vector RMSE 2.04 / 2.28 kt (LAMP 2.32 / 2.47), gust MAE 1.87 / 2.05 kt (LAMP 2.16 / 2.24). It has the fewest big misses of any source.
      - Gusty hours are its weak spot: the median gust is calibrated on average but can't tell which of HRRR's gusty forecasts verify (when HRRR says 25–30 kt at 12N, only about a third gust ≥ 20 kt), so on hours that do gust ≥ 20 kt it runs about 6.5 kt low at 12N. Max-gust-in-hour target: not the problem (12N reports a gust group on every windy report).
      - So it has three gust outputs, all scored: `point` (median, for accuracy), `plan` (90% quantile, "gusts possibly to") and `risk` (classifiers for ≥ 15/20/25 kt with CSI-best cutoffs on Jul–Sep 2024: 0.23, 0.21, 0.16; risk_gust is the highest threshold warned for). Risk has the best hit/false-alarm balance: all targets at 20 kt, 82% caught and 36% false alarms (NBM 68% / 39%), gust MAE 2.5 kt. Across 12N+FWN+MMU at LAMP hours it beats LAMP at 20 and 25 kt.
      - 12N at 25 kt is still weak: 49 such hours in the validation year; risk catches 35% (NBM 34%, plan 61% with about two thirds false alarms). Its misses are near misses: 72% still showed 20–25 kt and 2% showed under 15 kt. The user prefers to lean toward warning on dangerous gusts; making the 25 kt cutoff more cautious is an open decision.
      - Holdout stations run about 0.7–0.8 kt high on speed and gust.
- [x] Step 6: smoke-test a scaled-down metnet3-pytorch (Mac, then one rented GPU), 2026-11-17
  - Code: `windsock/samples.py` (month store -> metnet3 samples), `scripts/smoke_train.py`, `infra/smoke-gpu-userdata.sh`. metnet3-pytorch 0.0.12 is MIT licensed.
  - Sample geometry: 192x192 input at 9 km (1,728 km) centered on 12N itself, because metnet3 always predicts the center of its input (so not CROP_12N's 8-cell west shift; the 7 columns past HRRR's east edge are masked). 83 input channels (last hour of GOES, last 30 min of MRMS, stations at T and T-1 h, static, time, satellite ID, masks), a 12-channel 3,456 km wide context at 18 km, raw HRRR (34 channels) from T-1 h, padded with channel means. Targets: a 32x32 box (288 km, OUTPUT_12N minus its last row and column; 43 target stations) of station bins with -100 elsewhere (cross-entropy's ignore index), plus MRMS rate, at leads of 10 min to 6 h. Normalized inputs are clipped to +-10 (MRMS is heavy-tailed).
  - Mac (tiny, 0.9M params, MPS): overfit one day, loss 27 -> 8.8 in 400 steps. Month run (train Jan 1-26, validate Jan 27-31), 1,500 steps: held-out loss 17.5 -> 15.6, station T MAE 2.17 -> 1.34 K, gust MAE 3.19 -> 2.41 m/s. About 5,700 steps/hour.
  - GPU, batch 8, bf16, month mode. Results in `s3://…/scores/smoke/` (`2026-11-17T1651` is the A10G, `2026-11-17T1724` the L40S).
    - g5.2xlarge (A10G 24 GB, about $1.21/h): small (4.3M) 8,870 steps/h; medium (15.8M) 4,780 steps/h, 17.5 GB; base (34.5M) out of memory at batch 8.
    - g6e.4xlarge (L40S 48 GB, about $3/h): small 11,930 steps/h (data-bound: 28% waiting on 6 loader workers); medium 8,120 steps/h, 17.5 GB; base 4,950 steps/h, 26 GB.
    - Roughly $0.25 per 1k steps for medium on either GPU and about $0.60 for base on the L40S, so a 50k-step base run is about $30. The 0-6 h budget ($400-1,500) is not the constraint.
    - On one month, held-out loss levels off after about 500-750 steps for medium and base (about 3-5 epochs of 1,200 samples), while station T and gust MAE keep improving. More data (the backfill) is the next lever, not model size.
  - GPU access: spot fails everywhere. On-demand g6e (all sizes) and g6 were refused with InsufficientInstanceCapacity in every zone (1e and 1f don't offer g6e), until a retry got a g6e.4xlarge in us-east-1a. g5.2xlarge launched first time. Raise this on the open quota case. **Launch GPU jobs with `infra/launch_gpu.sh <user-data> <name>`**: it tries g6e.2xlarge, 4xlarge and xlarge in zones 1a-1d every 5 min for up to an hour, then falls back to g5.2xlarge. `DRY_RUN=1` checks permissions without launching. User-data should pick its batch from GPU memory (`gpu_batch` in `infra/smoke-gpu-userdata.sh`: 8 on the L40S, 4 on the A10G for base). If AWS keeps refusing, use a GPU cloud.
  - For Step 7: the data loader needs more CPUs per GPU (or prepared samples) on fast GPUs.
- [ ] Step 7: backfill two years and train the seed model (rented GPUs)
  - [x] Backfill done 2026-11-17: `zarr/YYYY-MM.zarr` for all 24 train months (Oct 2022 – Sep 2024), 135 GB, all `hrrr_winds="earth-relative"`.
    - First, IEM histories for the 747 crop stations were fetched per month (`scripts/fetch_iem_batch.py`; before this only Jan 2023 had them). They're in `raw/iem/*_YYYY-MM_*.csv`, and `raw/iem/_done/YYYY-MM` marks a complete month. The EC2 fetcher (`infra/iem-fetch-userdata.sh`) failed 2023-04 and 2024-03 outright (cause not logged); refetching from the Mac worked.
    - Builds: `infra/launch_backfill.sh 6 <months>` on 6 on-demand c7i.4xlarge (`infra/backfill-userdata.sh`; builders wait for the IEM marker). 19–24 min per month, about $8 in total.
    - Checks: every month has the expected number of steps (days × 144 + 6) and HRRR hours, about 680–696 reporting stations per step, 86–99% of targets filled at :00 steps (12N 95–100%), and no HRRR NaN. 0.41% of steps (435 of 105,408) have no GOES scan (`goes_sat` = 0; worst month Sep 2024 at 2.8%). MRMS rate is about 10% NaN, but about 15–18% from Jun to Nov 2023 (a coverage change, not missing files).
  - [x] Pilot run `seed1` (2026-11-17, `scripts/train.py` via `infra/launch_gpu.sh infra/train-gpu-userdata.sh`):
    - Got a g6e.2xlarge (L40S) on the launcher's 3rd round. About 3.2 h on the instance, about $7: a 10.5-min data sync (126 GB to instance NVMe), then 15,000 steps at batch 8 in 2.9 h (5,170 steps/h, no data wait, 26 GB peak).
    - Base (34.5M); trained on 30,420 issue times (Oct 2022 – Jun 2024) and validated on a fixed set of 480 (issue, lead) pairs from Jul–Sep 2024.
    - Validation loss improved at 14 of 15 evals, 12.43 → 10.32, and was still falling slowly at the end (no overfitting, unlike the one-month runs, which flattened at about 14.6). Station T MAE 2.17 → 0.98 K, gust MAE 1.32 → 1.08 m/s.
    - These MAEs mix leads of 10 min to 6 h, use a summer validation slice, and score against bin centers, so they aren't comparable with the baseline scorecard yet.
    - Checkpoint and stats are kept in `s3://…/models/seed1/` (`checkpoints/` expires after 30 days). Logs are in `scores/train/seed1-2026-11-18T0120/`.
  - [x] Validation year built (2026-11-18, 4 builders plus the EC2 IEM fetcher, now with retries, about $4). All 12 months are complete: GOES-16 → GOES-19 on 2025-04-07, about 685–695 stations per step, no HRRR NaN. 12N targets are sparse Nov 2024 – Feb 2025 (outage; Feb 15%).
    - Each month's first hour has no T−1 h station frame, because builds don't read the previous month's reports. Minor; fix with a 1 h lead-in.
  - [x] seed1 scored on the validation year (`scripts/predict_nn.py` plus `infra/predict-gpu-userdata.sh` on a g6e.4xlarge, about 1.2 h, about $3.5). Forecasts are in `raw/baselines/nn/`; `score_baselines.py` has `nn`/`nnplan` sources in "+nn" tables (50 box stations, identical cases).
    - Beats raw HRRR at 1–3 h on everything. At 43 box targets, 1/3/6 h: T MAE 0.82/1.03/1.33 K (HRRR 1.08/1.23/1.37), speed MAE 1.79/2.07/2.38 kt (HRRR 2.52/2.56/2.59), gust MAE 2.47/2.89/3.35 kt (HRRR 6.05/6.19/6.25). At 6 h it's level with HRRR on temperature and worse on vector wind (4.45 vs 4.37 kt) and direction (25° vs 21°).
    - Behind the point model at every lead (T 0.55/0.77/0.93 K, gust 2.22/2.42/2.55 kt) and behind LAMP and NBM by 3–6 h. It degrades fastest with lead time: it only sees HRRR's analysis from T−1 h, while the point model sees HRRR's forecast for T+L.
    - Holdout stations are much worse (T MAE 1.48 K at 1 h, worse than persistence's 0.82). With no station dropout it learned target-pixel specifics and doesn't carry over to new sites.
    - Gusts: the median runs low on gusty hours (−5.4 kt at 1 h), like the point model. nnplan (90% quantile) makes decent gust calls (box 20 kt CSI 0.54 at 1 h vs risk 0.60).
    - Next levers, in order: (1) HRRR forecast fields for the valid time as inputs (needs HRRR f01–f07 in the stores); (2) station dropout and masked-station targets (MetNet-3 densification) for generalization; (3) longer training (loss was still falling at 15k).
  - [x] Levers 1 and 2 built (2026-11-18):
    - HRRR forecast companion stores `zarr/hrrrf/YYYY-MM.zarr` for all 36 months (`scripts/build_hrrrf.py`, `windsock.build.build_hrrr_forecasts`, EC2 job `infra/hrrrf-userdata.sh` via `USERDATA=infra/hrrrf-userdata.sh NAME=cavu-hrrrf infra/launch_backfill.sh 6 <months>`; export those variables, since zsh doesn't pass them through `eval`). 6 builders, about 7 min per month, 0 failed files, about $3; about 6.5 GB per month (233 GB in total).
      - Contents: forecast hours 1–8 of every hourly run on the main store's hour axis, with 24 fields (`hrrr.FCST_FIELDS`: surface T/Td/wind/gust, hourly max 10 m wind, 80 m wind, MSLP, PBL, friction velocity, cloud, CAPE, visibility, reflectivity, precip rate, 925/850 hPa).
      - Storage: float16 encoded as (x − offset)/scale (`FCST_ENCODE`: temperatures in °C, MSLP as an hPa anomaly, visibility in km, precip in mm/h), and only the samples' 192×192 window around 12N (attributes x0 and y0).
    - `samples.py hrrrf=True` interpolates the run from floor(T − 1 h) to the valid time, adding 24 channels, an availability mask and the forecast age to input_2496 (now 109 channels). `sample(drop=r)` hides each station input cell with probability r. `train.py --hrrrf --station-dropout 0.5` (rate ~ U(0, 0.5) per training sample; validation sees every station).
    - Next run, `seed2`: `infra/train-gpu-userdata.sh` (60k steps, 13 h cap, then predicts and scores the validation year on the same instance, writing `models/seed2/` and the scorecard). Launch: `PREFERRED="g6e.2xlarge g6e.4xlarge" FALLBACK= infra/launch_gpu.sh infra/train-gpu-userdata.sh cavu-train-seed2 180`. No g6e.xlarge, whose 250 GB instance store is too small for the 293 GB of training data, and no A10G fallback. Expect about 14 h and $30–45.
  - [x] seed2 (2026-11-19/20): g6e.4xlarge (the 2xlarge was refused everywhere), 60,000 steps in 11.6 h at 5,177 steps/h, then predict and score on the same instance; about 12.5 h, about $38.
    - Validation loss: best 9.64 at step 20k (seed1 10.32). It was flat from 20k to 60k while training loss kept falling, so the extra steps gave little. Next levers are more data or regularization, not steps. best.pt is the 20k checkpoint, in `models/seed2/` (copied by hand: the finish trap didn't upload it; the job now copies it right after training).
    - Validation-year scorecard (`scores/baselines/validation_2024-10_2025-09.*`, now including seed2), 43 box targets, 1/3/6 h, nn vs seed1:
      - T MAE 0.83/0.93/1.03 K (seed1 0.82/1.03/1.33).
      - Speed MAE 1.69/1.77/1.84 kt (seed1 1.79/2.07/2.38).
      - Vector RMSE 3.03/3.18/3.33 kt (seed1 at 6 h 4.45).
      - Direction 14.6/15.6/16.5° (seed1 at 6 h 25°).
      - Gust MAE 2.37/2.48/2.59 kt (seed1 2.47/2.89/3.35).
    - It now beats HRRR and NBM on every metric at every lead. Against the point model it wins or ties on vector wind and direction from 3 h (6 h: 3.33 vs 3.35 kt, 16.5 vs 16.7°), but is still behind on temperature (0.93 vs 0.77 K at 3 h; worst at 1 h, 0.83 vs 0.55), speed and gust MAE (6 h gust 2.59 vs 2.55).
    - At 12N it beats the point model on vector wind (1.91/2.05/2.19 vs 1.94/2.07/2.22 kt) and direction (13.3/14.8/15.8 vs 14.5/15.9/16.4°). It's behind on T (0.88/0.98/1.09 vs 0.58/0.86/1.04) and gust (1.93/1.97/2.06 vs 1.74/1.82/1.96). Its 12N gust calls are poor (20 kt CSI about 0.07; risk 0.40).
    - At 12N+FWN+MMU at LAMP hours, 3 h: it beats LAMP on T (1.00 vs 1.04), vector (2.68 vs 2.97) and gust MAE (2.15 vs 2.27). LAMP is better on T at 1 h (0.86 vs 0.91).
    - Holdouts improved a lot with station dropout: T MAE at 1 h 1.48 → 1.02 K, beating persistence from 2 h. Still behind the point model (0.58) and persistence at 1 h.
    - Weak spots: 1 h temperature (it doesn't use the latest observation the way persistence and the point model do; also t bins are 0.55 K wide), and gust-threshold calls (the median runs low; nnplan is better).

## Next steps (updated 2026-11-17)

**On a new machine:** clone the repo, set up the `personal` AWS profile, and fetch the local data with the commands in `DATA.md` (`raw/iem/` and `raw/baselines/`). Run Python through `uv run --with ...`, using the dependency lists at the top of each script and test.

1. [x] **Gradient-boosted point model.** v3 is done (2026-11-16); see Step 5. Open: how cautious the 25 kt gust-risk cutoff should be.
2. [x] **NBM baseline.** Done 2026-11-13; see Step 5.
   - EC2 jobs now email the result through the SNS topic `cavu-jobs` (`wx-compute` may publish to it) and terminate themselves; see `infra/*-userdata.sh`.
3. **Fixes before the 2-year backfill:**
   - [x] HRRR u/v (all 7 levels) are now rotated to earth-relative in `windsock/hrrr.py` (`rotate_winds`, which `score_baselines.py` also uses). New stores carry the attribute `hrrr_winds="earth-relative"`. Tests: `tests/test_hrrr_winds.py`.
   - [x] `windsock/build.py` writes GOES and MRMS a day at a time (144 steps, aligned to the 6-step chunks) on 2 background threads (`BlockWriter`). Tests: `tests/test_build_writes.py`.
   - [x] Rebuilt 2023-01 on 2026-11-12 (c7i.4xlarge, **22.8 min** vs 53 before, about $0.30). GOES 9 min (was 14), each MRMS product 3–4 min (was 12), and 0 failed steps. Checked against the old store: GOES, MRMS, stations, targets and coordinates are identical at sampled steps, including each side of a block boundary. All 7 HRRR wind pairs equal rotate(old) to within 1e-5 m/s, and the 12N 10 m direction shifts by 14.2°. The new backfill estimate is about 9 instance-hours for 24 months (about $6.50 on-demand).
   - The rebuilt store is now `zarr/2023-01.zarr` (attribute `hrrr_winds="earth-relative"`). The previous build, with grid-relative winds, is kept as `zarr/2023-01-old.zarr`. Don't train on it.
   - EC2 code delivery is still the tarball: `git archive HEAD` goes to `s3://…/code/cavu.tar.gz`, and the previous one is kept as `code/cavu-prev.tar.gz`.
4. [x] **Step 6 smoke test.** Done 2026-11-17; see Status.
   - Spot quota for G is now 8 vCPUs (one g6e.2xlarge), but every spot request has failed with "no capacity" at the account level. Try spot, then fall back to on-demand.
5. **Code delivery to EC2.** The repo is now on GitHub (`DonohueTech/cavu`, private). Switch the user-data from `s3://…/code/cavu.tar.gz` to a git clone; that needs a deploy key or token on the instance.

**Test year scored (2026-12-01), seed3, used once for the Hugging Face release:** `data/baselines/scorecard_test.txt` and `scores_test.csv` (`SCORE_PERIOD=test NN_FILE=data/baselines/nn/test/nn_seed3_2025-10_2026-09.csv.gz`; inputs in `raw/baselines/*/` for 2025-10..2026-09, `nn/test/`, `point_model/test/`). Close to the validation year: at 43 box targets, 1/6 h, T MAE 0.52/1.01 K (HRRR 1.14/1.43, point 0.57/0.99), speed 1.72/1.88 kt (point 1.60/1.82), gust 2.45/2.68 kt (HRRR 6.37/6.55, point 2.36/2.72), 20 kt CSI (nnrisk) 0.57/0.54 (risk 0.57/0.53, NBM 0.45/0.44). Holdouts are weak (T 1.04 K at 1 h vs point 0.59; no better than HRRR by 6 h). Don't use the test year again for model choices.

**Naming (2026-12-01):** the Python package is `windsock` (was `cavu`); the public name is Aeroflex Windsock, Hugging Face repo `aeroflex-windsock` (one repo; new models are new versions). AWS resources, the bucket, the GitHub repo and the EC2 code tarball (`code/cavu.tar.gz`) keep the `cavu` name.

**Live forecast (since 2026-11-30):** `infra/terraform/live` (Terraform, `personal` profile pinned, state in `s3://cavu-wx-rgz2b4/tfstate/live.tfstate`; see its README).
- EventBridge Scheduler runs the Fargate task `cavu-live` (2 vCPU, 8 GB, image `cavu-live:latest` in ECR) at :20 UTC every hour: `scripts/live_job.py` -> `scripts/live_forecast.py` builds issue time T (latest whole hour) with `windsock/live.py` (a tiny training-format store from the real-time feeds, read by the unchanged `MonthSamples`; parity with the archive is bit-identical), runs the model (`models/$MODEL`, now seed3) on CPU at 30-minute steps out to 6 h (12 leads; `LEADS` = `all` for every 10 min, or `hourly`), and writes `live/forecasts/`, `live/runs/` (timing, missing inputs, peak memory), `live/stores/` (00Z and 12Z) in the project bucket.
- Website: publishes `forecast.json` to the public bucket `cavu-web-ec57931a5c594995a4f7c76ed6` behind CloudFront: https://d3pbzielnmw718.cloudfront.net/forecast.json (max-age 300, CORS *). `web/app.js` fetches it and falls back to the bundled sample (`?sample` forces it).
- First run (18Z 2026-11-30, all 36 leads): 9 min total, 13.7 s per lead on Fargate's 2 vCPU (vs 5.3 s on a c7i.xlarge), peak memory 4.6 GB, about $14/month. Switched to 30-minute steps the same day: about 4 min per run, about $5/month.
- Deploys: GitHub Actions (`.github/workflows/live-image.yml`) builds and pushes the image on pushes to main touching `windsock/`, `scripts/`, `config/` or `infra/live/`, through the OIDC role `cavu-github-ecr` (the repo uses GitHub's immutable OIDC subject `repo:DonohueTech@92525350/cavu@1454473209`). `infra/live/build_image.sh` (CodeBuild) is the manual fallback. A new model is just `-var model=...` and `apply`.
- Failures email `cavu-jobs`: the job sends its own (log tail, exit 2); an EventBridge rule catches crashes, OOM kills and tasks that never start. Test runs: `infra/live/run_once.sh [--issue ... --compare s3://.../zarr/YYYY-MM.zarr]`; logs: `aws logs tail /cavu/live`.
- Open: wind speed reads low in light/variable wind (speed from the mean u/v); a speed head in the next model would fix it. The HRDPS archiver tests (`tests/test_archive_hrdps.py`) fail on current libraries (6 tests, not from these changes).

**Running in the background:** the HRDPS archiver on `i-08d3ae923e25ee696` (t4g.small, about $15/month). Check it with `aws s3 ls s3://cavu-wx-rgz2b4/hrdps/ --recursive --profile personal`.
