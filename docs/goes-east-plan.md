# GOES-East Observation-Driven Forecast Model: Plan & Benchmarking

Nov 10, 2026 · Brian Donohue

## Summary

Train an open-weight model that forecasts the next 0–12 hours (24 h as a stretch goal) of precipitation and surface weather, including wind, over the Northeast US. It learns directly from observations: GOES-East imagery, MRMS radar and surface stations. Build the benchmark harness **before** the model, so the first deliverable is an honest scorecard of HRRR and the existing open AI models on a frozen test year. The project succeeds if the model beats operational HRRR, with statistically significant margins, on precipitation at 1–6 h and on station temperature and wind at 1–12 h, scored against observations on that held-out year and then in a live shadow run.

## 1. Goal and scope

- **Domain:** Northeast US, roughly 38–47°N and 80–66°W (Mid-Atlantic to Maine, including the coastal waters). The model sees a wider context window, about 1,000–1,500 km to the west and south, because weather arrives from upstream.
- **Grid:** 3 km on the HRRR Lambert grid. Using the same grid makes every HRRR comparison free and lets us reuse NVIDIA's StormScope data loaders, which already use it.
- **Lead times:** 0–12 h in 10-minute steps for phase 1, extended to 24 h as a stretch.
- **Phase 1 targets:**
  - MRMS composite reflectivity and precipitation rate
  - 2 m temperature and dewpoint at stations
  - 10 m wind speed, direction and gusts at stations
- **Phase 2 candidate targets:**
  - Hub-height wind at 80–100 m for wind energy, including offshore lease areas
  - Aviation ceiling and visibility (flight categories from METAR)
  - Few AI models target either of these, which makes them good wedges.
- **Non-goals:** a global model, medium-range forecasts (more than 2 days), operational warnings.

## 2. Prior art: what we're up against

| System | What it is | Open? | Role here |
| --- | --- | --- | --- |
| **MetNet-3** (Google, 2023) | Trained on direct observations (stations, radar, satellite) for CONUS. Forecasts 24 h at 1–4 km in 2-minute steps and beat HRRR and ECMWF ENS. Its key trick is *densification*: some stations are masked out of the inputs but kept as targets, and others are held out entirely for evaluation. | No | Closest blueprint for the design |
| **StormScope** (NVIDIA Earth-2, Jan 2026) | Generative nowcasting from GOES-East and MRMS (plus GLM lightning) on the HRRR 3 km grid, in 10-minute steps, 0–6 h. Lives in Earth2Studio. | Yes, open weights on Hugging Face | Baseline and fine-tuning starting point |
| **WeatherNext 3** (Google, Sep 2026) | Global model at up to 5 km, hourly, trained with raw satellite data and station observations. Data access requires an allowlist request. | Data only | Comparator on a station subset, if access is granted |
| **HRRR** (NOAA) | Operational 3 km convection-allowing physics model, rerun hourly. Archive on AWS since 2014. | Yes | **The main bar to beat** |

**The gap:** StormScope already covers open radar and satellite *nowcasting*. As far as I found, nobody has released open weights for a MetNet-3-style model that forecasts station-level temperature, wind and precipitation from observations out to 12–24 h. That's the target.

## 3. Data

| Source | Used as | Where | History |
| --- | --- | --- | --- |
| GOES-East ABI imagery (16 bands, CONUS scan every 5 min) | Input | `s3://noaa-goes16` (through Apr 2025), `s3://noaa-goes19` (after) | 2017– |
| GOES GLM lightning | Input | GOES buckets on NODD | 2018– (from memory) |
| MRMS radar mosaic: reflectivity, precip rate, QPE | Input and target | `s3://noaa-mrms-pds` | AWS backfilled to fall 2020 |
| ASOS/METAR stations (hourly, 5-min, 1-min) | Input and target | NCEI ISD, Iowa Environmental Mesonet | Decades |
| HRRR analyses and forecasts | Optional context input; baseline | `s3://noaa-hrrr-bdp-pds`, `s3://hrrrzarr` | 2014– |
| GFS (and GEFS) | Large-scale context for leads over 6 h | NODD | Decades |
| Static fields: terrain, land/sea mask, land cover, solar zenith | Input | Various | Static |

Everything above is open NOAA data and can be used as desired. All of it sits in AWS us-east-1, so compute should run there to avoid egress fees.

### Train / validation / test split

- **Train:** Oct 2020 – Sep 2024. The start date is set by MRMS availability on AWS.
- **Validation:** Oct 2024 – Sep 2025.
- **Test (frozen, touched once):** Oct 2025 – Sep 2026, a full annual cycle.
- **Live shadow run:** Dec 2026 onward.
- Leave a 1–2 week gap at each boundary to stop autocorrelated weather leaking across splits.
- **Stations:** hold out a fixed ~15% of stations from training entirely, spread geographically, to test generalization to places the model never saw.

### Pipeline decisions

- Regrid everything onto the HRRR 3 km grid, crop to the domain plus halo, and store as time-chunked Zarr. Earth2Studio already has GOES, MRMS and HRRR data sources to build from.
- **The GOES-16 → GOES-19 switch in April 2025 is a deliberate stress test.** Training data is mostly GOES-16 and the test year is entirely GOES-19. Add the satellite ID as an input and check per-band distribution shift before training.
- Store radar-coverage and station-presence masks. MRMS has no data far offshore, so over the ocean the model gets satellite data only.
- Rough volume estimate (not checked): raw CONUS ABI data runs to many TB per year, but cropping and regridding to 3 km should cut it to low single-digit TB per year across all sources.

## 4. Model design

There are two candidate models (A and B), taken in order of cost.

### Model A: fine-tune StormScope (cheap, fast credibility)

- Start from the open StormScope GOES and MRMS checkpoints and fine-tune on the Northeast domain.
- Add a sparse station head for temperature, dewpoint and 10 m wind.
- Check the checkpoint's license first, because it governs what the released weights can be. The StormScope family uses NVIDIA's open licenses, which allow commercial use.

### Model B: MetNet-style, trained from scratch (the actual contribution)

- **Inputs:**
  - The last 1–2 h of GOES bands at 10-minute steps
  - MRMS and GLM
  - Gridded sparse station observations, with values and masks
  - GFS context (and optionally HRRR context)
  - Static fields
- **Lead-time conditioning:** run one forward pass per requested lead time instead of rolling the model forward step by step. This avoids error compounding and lets the model jump straight to +12 h.
- **Densification:** randomly drop 20–40% of stations from the inputs while keeping them as targets, so the model learns to fill in between stations.
- **Probabilistic outputs:** per-pixel categorical bins with cross-entropy, as in MetNet, is simple and well calibrated. A diffusion head would give spatially coherent ensembles if needed later.
- **Backbone:** a U-Net or a neighborhood-attention transformer, as in StormScope.
- **Framework:** PhysicsNeMo plus Earth2Studio, because the GOES, MRMS and HRRR plumbing already exists there. Anemoi is the alternative if a limited-area global-nest setup is wanted.

### Key ablations

- **Pure observations vs. observations + GFS/HRRR context.** This is the question the project exists to answer: how far ahead can observations alone carry the forecast?
- With and without GLM lightning; with and without 1-minute ASOS data.
- Domain halo size.

## 5. Benchmarking

**Principles:**

- Freeze the test set and the scoring code before training the final models.
- Score against **observations**, never against a model analysis.
- Every forecast may only use data that would actually have existed at its issue time.

### Baselines

1. **Persistence and climatology**, the floor.
2. **Optical-flow extrapolation** (pySTEPS) for radar, 0–3 h. Surprisingly hard to beat at very short leads.
3. **Operational HRRR**, the main bar. Score the latest HRRR run that would actually have been available at issue time, not the run initialized at issue time. HRRR output arrives roughly an hour after initialization (from memory; verify).
4. **National Blend of Models (NBM)**, a strong station baseline for temperature and wind (from memory; on NODD).
5. **StormScope off the shelf**, the open AI comparator.
6. **WeatherNext 3**, compared at stations via its BigQuery station table, if access is granted.

### Truth data

- **Precipitation:** MRMS for rate and reflectivity; gauge-corrected MRMS QPE for accumulations.
- **Surface:** ASOS stations, scored separately on training stations and held-out stations.
- **Hub-height wind (phase 2):** sparse. Candidates are tall towers and offshore lidar buoys. Their availability and licensing still need to be checked.

### Metrics, all broken out by lead time, season and hour of day

- **Precipitation:**
  - CSI/ETS at 0.1, 1, 5 and 10 mm/h
  - Fractions Skill Score at 3–50 km neighborhoods
  - CRPS
  - Reliability diagrams
  - Power spectra, to catch the blurriness AI models are prone to
- **Temperature and dewpoint:** RMSE, MAE, bias, CRPS.
- **Wind:**
  - Speed RMSE and bias
  - Vector RMSE
  - Direction error, only where speed exceeds 2.5 m/s
  - Gust hit rate above 25 and 35 kt
  - Ramp events (a rise of more than 5 m/s within 1 h)
- **Aviation (phase 2):** flight-category accuracy and Heidke skill for VFR, MVFR, IFR and LIFR.

### Statistics

- Paired comparisons on identical forecast cases.
- Block-bootstrap confidence intervals over whole days, to respect autocorrelation.
- Report where the model *loses*, not just where it wins.

### Case studies (from the test year)

- Nor'easters
- Summer squall lines and convection
- Lake-effect snow in upstate NY
- Sea-breeze fronts
- Strong post-frontal wind events

### Live shadow run

- Run in real time for at least 3 months and score daily on the same harness.
- Watch for latency and data outages too. GOES-19 had a 2-day outage in July 2026, so the model needs a defined fallback for missing inputs.

### Publish the benchmark

Release the scoring code, the test-case index and all baseline scores with the weights, so anyone can reproduce or beat the result.

## 6. Compute and cost (rough estimates, not quotes)

| Item | Estimate |
| --- | --- |
| Data prep (CPU spot instances, a few weeks) | Low thousands of $ |
| Storage, domain-cropped Zarr (~5–20 TB) | Roughly $100–500/month on S3 |
| Model A fine-tune (one 8-GPU node, days) | ~$2–5k |
| Model B from scratch (8–32 GPUs, 1–3 weeks, plus ablations) | ~$10–50k |
| Live inference | One GPU instance, run every 10–60 min |

Figures are order-of-magnitude, based on published model training budgets. Prototype at 6 km and 1-hour steps first to cut costs by about 10× before committing to 3 km.

## 7. Milestones

1. **Weeks 1–2, plumbing:**
   - Pull one month of GOES, MRMS, ASOS and HRRR data.
   - Regrid it to the domain.
   - Run StormScope inference over the Northeast.
2. **Weeks 3–6, benchmark first:**
   - Build the 2020–2026 dataset.
   - Score all baselines on the test year.
   - **Gate 1:** publish a scorecard of HRRR vs. NBM vs. StormScope. It's useful even if the model never ships.
3. **Weeks 7–10, Model A:**
   - Fine-tune StormScope and add the station head.
   - **Gate 2:** does it beat HRRR anywhere? If not, diagnose before spending on Model B.
4. **Weeks 11–18, Model B:**
   - Train from scratch with densification and run the ablations.
   - Prototype at 6 km, then scale to 3 km.
5. **Weeks 19–24, ship:**
   - Live shadow run.
   - Model card.
   - Open weights on Hugging Face under Apache-2.0 or CC-BY (or the inherited license, if fine-tuned).
   - Release the benchmark code.

## 8. Risks and open questions

**Risks:**

- **Short history:** only about 4 training years, set by MRMS on AWS. Rare events will be under-sampled. Older MRMS archives (e.g., Iowa State) might extend this; check.
- **Satellite shift:** GOES-16 vs. GOES-19 calibration differences could hurt the test score.
- **Offshore blind spot:** no radar and few stations over water, which matters most for coastal storms and offshore wind.
- **Station licensing:** ASOS is public domain, but many mesonets (including state networks) restrict redistribution. Keep them out of released training data unless cleared.
- **Leakage:** HRRR and GFS context fields assimilate the same observations we score against. That's acceptable at forecast time, but keep the obs-only ablation clean.
- **Lead-time ceiling:** observation-only skill may fade past about 6 h. Large-scale model context may be required for 12–24 h.

**Open questions:**

- Who is the primary user: pilots (ceilings, gusts), wind energy (hub height) or the general public (precipitation)? The answer sets the phase 2 targets.
- Is 3 km resolution needed for the targets that matter, or is 6 km sufficient?
- Does Operational WeatherBench (Brightband) accept regional entries?

## Sources

- [MetNet-3 (Google Research)](https://research.google/blog/metnet-3-a-state-of-the-art-neural-weather-model-available-in-google-products/)
- [StormScope GOES/MRMS example (Earth2Studio)](https://nvidia.github.io/earth2studio/main/examples/04_nowcasting/03_stormscope_goes_example/)
- [StormScope paper: Learning Accurate Storm-Scale Evolution from Observations](https://www.alphaxiv.org/abs/2601.17268)
- [StormScope checkpoints on Hugging Face](https://huggingface.co/nvidia/stormscope-goes-mrms)
- [WeatherNext 3 data access](https://developers.google.com/weathernext/guides/access-forecast)
- [NOAA GOES on AWS](https://registry.opendata.aws/noaa-goes/)
- [NOAA HRRR on AWS](https://registry.opendata.aws/noaa-hrrr-pds)
- [NOAA MRMS on AWS](https://registry.opendata.aws/noaa-mrms-pds/)
- [NWS NODD notes (MRMS backfill)](https://www.weather.gov/media/wrn/NWS_NODD_AWS_Office_Hours_Notes.pdf)
- [NOAA OSPO GOES-19 outage, July 2026](https://ospo.noaa.gov/data/messages/2026/07/MSG_20260717_2344.html)
- [Anemoi (ECMWF)](https://www.ecmwf.int/en/about/media-centre/aifs-blog/2026/anemoi-european-framework-operational-ai-weather-and-climate)
