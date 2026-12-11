---
license: apache-2.0
library_name: pytorch
tags:
  - weather
  - nowcasting
  - wind
  - aviation
  - metnet
pipeline_tag: time-series-forecasting
---

# Aeroflex Windsock

An open, observation-driven neural weather model for the next 6 hours at **Aeroflex–Andover Airport (12N), New Jersey**, and the 43 airports within about 150 km of it. It forecasts wind, gusts, temperature and dew point every 10 minutes out to 6 hours, from satellite, radar, surface stations and NOAA's HRRR model.

This release is model version **seed3**. Later models will be published here as new versions.

> **Not an official forecast.** This is a research model. Don't use it for flight planning or any safety decision; get an official weather briefing.

The live forecast: https://aeroflex-windsock.vercel.app

## Model

- **Architecture:** MetNet-3 (Andrychowicz et al., 2023), scaled down to 34.8M parameters, using the open-source [metnet3-pytorch](https://github.com/lucidrains/metnet-3-pytorch) (MIT).
- **Weights:** `model.safetensors`. `config.json` describes the input layout, targets and lead times, and `stats.json` holds the input normalization. `risk_cutoffs.json` has the gust-warning probability cutoffs.
- **Training:** 24,000 steps (batch 8, bf16) on one NVIDIA L40S, about 5 hours.

## Inputs

All inputs are free public data. The model looks at a 1,728 km square on a 9 km grid (192×192) centered on 12N, plus a coarser 3,456 km context:

| Source | What | Window |
|---|---|---|
| GOES-East ABI (NOAA, on AWS) | 8 bands | the last hour, every 10 min |
| MRMS (NOAA, on AWS) | composite reflectivity, precipitation rate, radar quality index | the last 30 min |
| Surface stations (ASOS/AWOS via the Iowa Environmental Mesonet) | temperature, dew point, wind, gust, pressure from about 700 airports | now and 1 h ago |
| HRRR (NOAA, on AWS) | 34-field analysis from 1 h before; 24-field forecast for the valid time | latest run that's out |
| Static | terrain, land/water, latitude/longitude | |

## Outputs

A probability distribution, in bins, for each target airport at each lead (10 min to 6 h):

- wind u and v components, and gust;
- temperature and dew point, as the change from the airport's latest report (or from HRRR's forecast if there's no recent report);
- yes/no probabilities for gust or sustained wind reaching 15, 20 and 25 kt (gust warnings, with the cutoffs in `risk_cutoffs.json`);
- radar precipitation rate over the 288 km box (an auxiliary target).

`scripts/predict_nn.py` and `scripts/live_forecast.py` turn these into expected values, a 90% gust ("plan for"), and warning flags.

## Quick start: a live forecast

```bash
pip install -r requirements.txt
python scripts/live_forecast.py --model-dir . --issue now --out out
```

`windsock/live.py` downloads the latest GOES, MRMS, HRRR and station reports for the issue time and builds the inputs with exactly the code used for training. This was checked to be bit-identical against the training data. One forecast takes about 1–4 minutes on a CPU. The first run also fetches HRRR's terrain and land mask (about 2 MB). The outputs are a CSV for every airport and lead, and a small JSON for 12N.

## Training data and splits

| Split | Period | Use |
|---|---|---|
| Train | Oct 2022 – Jun 2024 | fitting |
| Early stop / tuning | Jul – Sep 2024 | checkpoint choice, gust-warning cutoffs |
| Validation | Oct 2024 – Sep 2025 | model design choices |
| Test | Oct 2025 – Sep 2026 | scored once, for this release; never tuned on |

Training stores are rebuilt from the public archives by `scripts/build_month.py` and `scripts/build_hrrrf.py`.

Regularization:
- station dropout: up to half the station inputs hidden at random;
- whole-box dropout: practice for unseen airports;
- weight decay 0.05.

## Evaluation

Every source is scored on identical cases against what the airports actually reported. The numbers in the tables below are errors: the average difference between the forecast and what the airport reported (mean absolute error), so **lower is better**. The exception is the critical success index for gust warnings, where higher is better (1 is perfect).

How the scoring works:
- **Issue times:** every hour on the hour, with leads of 1 to 6 hours.
- **Truth:** the airport's report nearest the valid time, within 15 minutes, the same rule used for the training targets.
- **No hindsight:** each source only gets what had been published by the issue time.
- **Same cases:** a comparison only counts cases where every source in it has a forecast and there's a report to check it against.
- **Gusts:** scored as "gust or sustained wind, whichever is higher", so a report with no gust group counts as its sustained speed.

The comparisons:
- **Persistence:** "the weather stays as it is now." The airport's latest report from the past hour is the forecast for every lead. It's hard to beat in the first hour and falls off quickly after that.
- **HRRR:** NOAA's High-Resolution Rapid Refresh, a 3 km model run every hour. Each forecast uses the run from an hour before the issue time, since a run takes about that long to be published, so a 1 h forecast is that run's 2 h forecast. Values are taken from the grid point nearest each airport, with winds rotated from the model's grid to true north. HRRR is uncorrected model output: it runs about 5 kt high on gusts across the region (about 8 kt at 12N) and about 3 kt high on wind speed at 12N, which is sheltered.
- **NBM:** NOAA's National Blend of Models, which blends many models and corrects them against observations. It's scored from the hourly station guidance bulletin (NBH), using the newest run available by the issue time (by when it appeared on NOAA's servers). That's usually the run from an hour before. NBM is steady across leads, but its gusts run about 4–5 kt high, so it does reasonably on gust warnings and poorly on gust error. It has no forecasts for one target airport (OQN).
- **LAMP (MOS):** the GFS-based Localized Aviation MOS Program, from the run an hour before the issue time. A blank gust means no gust is expected, so it's scored as the sustained speed. LAMP was collected only for 12N, FWN and MMU. It's compared only four times a day, because the Iowa Environmental Mesonet archives just the 00, 06, 12 and 18Z runs.
- **Station model:** a gradient-boosted HRRR correction per airport, trained on the same years. It's the strongest baseline.

### Test year (Oct 2025 – Sep 2026)

Scored once, after the model, its checkpoint and its gust-warning cutoffs were frozen. Nothing was tuned on this year. Mean absolute error at 12N, 1 h / 6 h ahead (lower is better):

| | Wind direction | Wind speed | Gusts | Temperature |
|---|---|---|---|---|
| **This model** | **13° / 14°** | **1.4 / 1.5 kt** | **2.1 / 2.2 kt** | **0.6 / 1.1 °C** |
| Station model | 13° / 16° | 1.2 / 1.4 kt | 1.9 / 2.2 kt | 0.6 / 1.1 °C |
| NBM | 20° / 22° | 1.5 / 1.6 kt | 5.6 / 5.6 kt | 1.1 / 1.2 °C |
| HRRR | 20° / 22° | 3.1 / 3.2 kt | 8.5 / 8.7 kt | 1.2 / 1.5 °C |
| Persistence | 22° / 49° | 1.5 / 2.7 kt | 2.3 / 4.2 kt | 0.9 / 4.2 °C |

Across all 43 target airports (about 360,000 cases per lead):
- **Against HRRR:** temperature errors are 54% smaller at 1 h and 29% at 6 h. Wind speed errors are about 30% smaller, vector wind 24–29%, and gusts about 60%.
- **Against the station model:** roughly a tie. This model is better on temperature at 1 h (0.52 vs 0.57 °C) and on direction from 3 h; the station model is better on wind speed (1.7–1.9 vs 1.6–1.8 kt) and slightly on gusts.
- **Gust warnings, 20 kt+:** a critical success index of 0.54–0.57 across the targets (station model 0.53–0.57, NBM 0.44–0.45). At 12N it's 0.34–0.37 (station model 0.30–0.36, NBM 0.28–0.30).

The scores are close to the validation year's, so the model didn't lose ground on unseen data.


### Validation year (Oct 2024 – Sep 2025): 12N, 1 h / 6 h ahead

Mean absolute error (lower is better):

| | Wind direction | Wind speed | Gusts | Temperature |
|---|---|---|---|---|
| **This model** | **14° / 16°** | **1.4 / 1.4 kt** | **1.9 / 2.0 kt** | **0.5 / 1.1 °C** |
| Station model | 14° / 16° | 1.2 / 1.3 kt | 1.7 / 2.0 kt | 0.6 / 1.0 °C |
| NBM | 19° / 20° | 1.5 / 1.5 kt | 5.1 / 5.2 kt | 1.1 / 1.2 °C |
| HRRR | 21° / 22° | 3.1 / 3.2 kt | 7.9 / 8.0 kt | 1.1 / 1.4 °C |
| Persistence | 26° / 55° | 1.4 / 2.7 kt | 2.1 / 3.9 kt | 1.0 / 4.7 °C |

Across all 43 target airports, errors are 25–55% smaller than HRRR's for temperature and wind, and about 60% smaller for gusts. Against the station model it's roughly a tie. At 12N, gust warnings for 20 kt+ score a critical success index of 0.40–0.45, against 0.38–0.43 for the station model and 0.36–0.38 for NBM.

## Limitations

- **One region:** trained for a 288 km box around 12N only. Elsewhere it needs retraining.
- **Light, variable winds read low:** speed comes from the averaged wind vector.
- **25 kt gusts at 12N are under-warned:** there are only about 40 such hours a year, and the warning catches few of them (critical success index 0.16–0.24).
- **Unseen airports are weaker:** on the test year, seven holdout airports score 1.0 °C at 1 h (targets 0.5 °C), and by 6 h their temperature is no better than HRRR's. Use the station model or HRRR away from the trained airports.
- **GOES-16 → GOES-19:** the switch on 2025-04-07 falls in the validation year; the satellite ID is an input.
- **12N's record has gaps:** including an outage from late January to late February 2025.

## License and credits

- **License:** Apache-2.0 for the code and weights.
- **Data:** NOAA (GOES, MRMS, HRRR, NBM) via the NOAA Open Data Dissemination program on AWS; station reports via the Iowa Environmental Mesonet.
- **MetNet-3:** Andrychowicz et al., "Deep Learning for Day Forecasts from Sparse Observations" (2023).
- **metnet3-pytorch:** Phil Wang, MIT.
