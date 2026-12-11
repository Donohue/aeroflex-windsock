# Open MetNet-3: Training Plan & Cost Estimate

Nov 11, 2026 · @Brian Donohue

## Bottom line

**One full MetNet-3-scale training run costs roughly $11k–75k in GPU time today**, depending mostly on where you rent. A Northeast-only version is cheaper per run. A realistic project, with a prototype, a few full runs, ablations, data prep and six months of storage and inference, lands at about:

| Scenario | What you get | All-in cloud cost |
| --- | --- | --- |
| **Shoestring** | 8 km prototype, Northeast, 12 h, 1–2 serious runs on spot GPUs | **\~$3k–8k** |
| **Realistic (recommended)** | 4 km Northeast model, scaling ladder, 2–3 full runs, ablations, live shadow run | **\~$25k–50k** |
| **Full CONUS replica** | MetNet-3 at its original scale, 24 h, with ablations, on hyperscaler pricing | **\~$50k–150k+** |

Recommendation: plan for the realistic tier, but spend only the shoestring amount until the prototype beats HRRR somewhere on the benchmark. The biggest cost is engineering time, not GPUs.

All figures are order-of-magnitude estimates from MetNet-3's published compute and November 2026 GPU prices. Section 4 shows the arithmetic.

**What these totals include:** cloud costs only, assuming $0 engineering time. That means GPU training, CPU preprocessing, data transfer, storage, and live inference. They assume a GPU-focused cloud at about $2.50 per H100-hour. Training on AWS on-demand instead puts the realistic tier at **about $70k–110k**.

| Realistic tier, line by line | GPU-focused cloud | AWS on-demand |
| --- | --- | --- |
| GPU training (all stages, \~9,600–14,600 GPU-h) | $24k–37k | $66k–100k |
| CPU preprocessing (HRRR, GOES, MRMS) | $1k–3k | $1k–3k |
| Data transfer, S3 → GPU cloud (\~15 TB) | \~$1k | $0 (same region) |
| Storage, \~10–15 TB × 6 months | $1.5k–2k | $1.5k–2k |
| Live inference, 6 months | $0.6k–4k | $0.6k–4k |
| **Total** | **\~$28k–47k** | **\~$69k–109k** |

## Shoestring prototype (budget cap: $5k)

The goal is to learn whether an observation-driven MetNet-style model can beat HRRR **anywhere** in the Northeast, for the price of a used laptop. If it can, scale up. If it can't, you've spent very little finding out.

### Configuration

| Setting | Shoestring | vs. MetNet-3 |
| --- | --- | --- |
| Output region | Northeast box, about 1,000 km square | CONUS |
| Input context | About 1,536 km square at **8 km** (192×192 pixels), single resolution | 624×624 at 4 km plus a 4,992 km wide context; about 10× fewer pixels |
| Lead times | 0–6 h first, then 0–12 h | 0–24 h |
| GOES | 8 ABI bands (the set NVIDIA's StormScope uses), last hour at 10-minute steps | 16 bands, one frame |
| Radar | MRMS reflectivity and precip rate, last 30 min | Similar |
| Stations | ASOS gridded onto the model grid: temperature, dewpoint, wind u/v, gust, pressure, plus a presence mask | 1-minute ASOS, 14 channels |
| HRRR | **Two variants:** none (obs only), and about 30 key analysis channels | 617 channels |
| Static | Elevation, land/sea mask, lat/lon, time of day and year | Similar |
| Targets | MRMS precip rate (binned); station temperature, dewpoint, wind u/v and gust (binned) | Same idea |
| Model | About 20–40M parameters: scaled-down metnet3-pytorch (U-Net plus a few MaxViT blocks) | 227M |
| Data | Train Oct 2022 – Sep 2024; validate Oct 2024 – Sep 2025; test year untouched | 2017–2022 |
| Samples | One every 30 min, about 35k per year | Far more |

### Why it's cheap

- **Data size:** at 192×192 pixels and about 60 channels in fp16, each sample is about 4–5 MB. Two years of training data is roughly **300 GB**, which fits on one machine's local SSD.
- **Model size:** a 30M-parameter model at that size trains on **one GPU**. Expect a full run in roughly 1–3 days on one H100, or on a 24 GB+ desktop GPU at lower speed. This is a guess until measured.
- **HRRR downloads:** fetch only the needed HRRR fields with byte-range requests (e.g., the Herbie library), not whole GRIB files.

### Budget

| Item | Estimate |
| --- | --- |
| Preprocessing on AWS spot CPUs in us-east-1 (GOES, MRMS, HRRR subset, ASOS) | $200–800 |
| Moving about 300 GB to a GPU cloud | Under $50 |
| Storage, 6 months | Under $100 |
| GPU experiments: 10–15 runs, about 300–1,000 H100-hours | $600–2,500 |
| Live inference, 3-month shadow run (small GPU or even CPU, hourly) | $0–150 |
| **Total** | **About $1k–4k** |

### Run order

1. **Baselines first.** Score persistence, optical flow, HRRR and LAMP/NBM on the validation year at the Northeast stations. This costs almost nothing.
2. **Smoke test.** One month of data, one GPU. Overfit a day and measure GPU-hours per run.
3. **Obs-only model, 0–6 h.** About 3–4 runs to settle bins, station dropout and learning rate.
4. **Add the HRRR-subset variant.** Compare it with obs-only.
5. **Extend to 0–12 h** with the better variant.
6. **Score once on the test year,** then run live for 3 months.

### What counts as a win

- **Radar:** beats optical flow and persistence on MRMS at 0–2 h, and is competitive with HRRR at 2–6 h.
- **Stations:** beats raw HRRR on wind speed and gust at 1–6 h at a meaningful share of stations. That would also kick-start the coastal wind project, since the targets are the same.
- Either result justifies moving to 4 km and the realistic tier. Neither result means fixing the data and features before spending more.

### Hero site: 12N Aeroflex–Andover

**Why this site:**

- There's no TAF at 12N or at any nearby airport, so a wind forecast here has a real user.
- 12N has its own automated station reporting METARs as K12N. That gives us truth at the exact field, not just at Sussex (FWN, 13 nm NE) or Morristown (MMU, 19 nm SE).
- The single runway, 03/21, is short (1,981 ft) and restricted to approach category A aircraft, so crosswind and gusts really matter.
- The field sits in Kittatinny Valley, between Kittatinny Ridge and the Highlands. Valley channeling is exactly what coarse models miss (local-terrain point from general knowledge).

**Baseline to beat (cheap, built alongside the neural model, not instead of it):** a learned point model for 12N. It isn't the product. It's the bar the neural model has to clear to prove its extra cost is worth it.

- **Target:** K12N wind speed, direction and gust, hourly out to 12–18 h.
- **Inputs:**
  - HRRR forecasts at and around 12N
  - HRDPS forecasts (Canada's 2.5 km model, which covers northern NJ)
  - GFS and NBM
  - Recent K12N observations, plus FWN, MMU and other nearby ASOS stations
  - Hour of day and season
- **Model:** gradient-boosted trees with quantile outputs for gusts. Trains in minutes on a CPU.
- **Benchmark:** raw HRRR, raw HRDPS, NBM and LAMP at FWN/MMU, scored on gust hits above 15/20/25 kt and crosswind error on runway 03/21.
- **Data caveats to check first:**
  - How far back K12N's METAR record goes (Iowa Environmental Mesonet likely archives it).
  - Whether the station logs gusts reliably. Recent METARs show AO1 (no precipitation sensor) and a $ maintenance flag.
  - HRDPS is easy to get in real time but harder historically, so **start archiving HRDPS forecasts for 12N now**. Every week of archive becomes benchmark data. (HRRR doesn't need this: NOAA's AWS archive already goes back to 2014.)

**The neural model, centered on 12N and grown outward:**

1. **Seed (shoestring budget).**
   - Small MetNet-style model, 8 km, 0–6 h.
   - Input context about 1,536 km square around 12N, for upstream fetch.
   - Output region about 200–300 km square around 12N.
   - Targets are **every ASOS/AWOS station in that output region**, not just K12N. That's dozens of sites, so far more training signal, with 12N, FWN and MMU as named scoring sites.
   - Add a learned per-station embedding so the model picks up each site's quirks, like 12N's valley channeling, that an 8 km grid can't resolve.
2. **Grow lead time** to 0–12 h.
3. **Grow the output region** to the full Northeast. The model and inputs stay the same; you mostly add target area and a bit of compute.
4. **Grow resolution** to 4 km, fine-tuning from the 8 km weights.
5. **Grow targets** to precipitation, then ceiling and visibility.

At each step, score against the point-model baseline, HRRR and HRDPS at 12N, FWN and MMU before spending on the next.

## 1. What MetNet-3 actually used

From the paper (arXiv 2306.06079):

- **Model:** 227M trainable parameters. A U-Net-style network with MaxViT blocks, with the lead time given as an input embedding. Outputs are categorical (binned) probability distributions per pixel.
- **Compute:** 512 TPUv3 cores, with each sample split across a 4×4 grid of 16 cores. **Training took 7 days.**
- **Recipe:**
  - Batch size 64
  - 260k training steps, plus 80k fine-tuning steps on the station (OMO) targets
  - AdamW optimizer, learning rate 8e-5, weight decay 0.1
- **Training data:** July 2017 – September 2022.
- **Context windows:**
  - 2,496 km square at 4 km (624×624 pixels)
  - Plus a 4,992 km square at 8 km

| Input | Resolution | Channels | Time slices |
| --- | --- | --- | --- |
| MRMS radar | 4 km | 2 | 11 |
| Stations (1-minute ASOS, "OMO") | 4 km | 14 | 9 |
| HRRR assimilated state | 4 km | 617 (+1 timestamp) | 1 |
| Elevation, coordinates, topographic embeddings | 4 km | 23 | 1 |
| MRMS radar (wide context) | 8 km | 1 | 1 |
| GOES satellite | 8 km | 16 | 1 |

**Takeaways:**

- Every input is open NOAA data.
- HRRR's 617 channels make up most of the input volume.
- The model is small by today's standards. The cost comes from the huge input images, not the parameter count.
- Inference is cheap: about 1 second per lead time, and roughly 10 minutes for a full CONUS forecast across all lead times.

## 2. Our scaled-down configuration

| Setting | MetNet-3 | Ours (Northeast) | Why |
| --- | --- | --- | --- |
| Output region | CONUS | Northeast box (\~1,000 km square) | Scope from the GOES-East plan |
| High-res context | 2,496 km at 4 km | \~1,536 km at 4 km (384×384) | Enough upstream fetch for 12 h; about 0.4× the pixels |
| Wide context | 4,992 km at 8 km | \~3,072 km at 8 km | Same ratio |
| Lead times | 0–24 h, 2-minute steps | 0–12 h (24 h stretch) | Phase 1 scope |
| HRRR channels | 617 | \~100–150 selected (surface, boundary layer, key pressure levels), plus an obs-only variant with **none** | Cuts data volume \~5×; enables the key ablation |
| GOES | 16 bands at 8 km | 16 bands at 4 km over the high-res context | Satellite is our differentiator, so give it more resolution |
| Params | 227M | Scaling ladder: 30M → 100M → \~230M | Only go big if smaller models leave skill on the table |
| Training years | 2017–2022 | Oct 2020 – Sep 2024 (MRMS on AWS) | Per the GOES-East split; extend if older MRMS archives prove usable |

**Starting code:** [lucidrains/metnet3-pytorch](https://github.com/lucidrains/metnet3-pytorch). It's the full architecture, including the auxiliary HRRR-prediction loss, with no data pipeline or weights. Check its license before building on it.

**Hardware assumption:** H100 80 GB GPUs. With activation checkpointing and bf16, one sample should fit on 1–2 GPUs rather than the 16 TPU cores MetNet-3 needed (to verify in Stage 1).

## 3. Training plan

This assumes the data pipeline and benchmark harness from the GOES-East plan (weeks 1–6) are done. Every stage ends with a score on the **validation** year, never the test year.

### Stage 1: smoke test (1 GPU, \~1 week)

- Run metnet3-pytorch on its fake data, then on one month of real Northeast data.
- Confirm the model can overfit a single day. Measure memory per sample, throughput, and the data-loader ceiling.
- **Exit:** a real-data loss curve, plus a measured "GPU-hours per 1k steps" number. That number replaces the estimates in section 4.

### Stage 2: 8 km prototype (8 GPUs, \~1–2 days per run)

- Use 8 km everywhere, one training year, and a \~30M-parameter model.
- Settle the recipe:
  - Number of output bins
  - Station dropout ratio for densification (start at 25%)
  - HRRR channel subset
  - Whether to keep the auxiliary HRRR loss
- **Gate:** does it beat persistence and optical flow at 0–2 h and come close to HRRR at 3–6 h? If not, fix the data before scaling.

### Stage 3: scaling ladder (8–16 GPUs)

- Train 30M, 100M and \~230M models on 1 and 3 years of data, each for a fixed short budget.
- Plot validation skill against compute. This shows whether the full run is worth it and what size to use.

### Stage 4: full run (32–64 GPUs, \~5–10 days)

- 4 km configuration, chosen size, MetNet-3 recipe: about 260k steps at batch 64, then about 80k steps of station fine-tuning.
- Checkpoint every few hours so interruptions only lose that much.
- Run it twice: **with HRRR** inputs (the MetNet-3 replica) and **without** (the observation-only contribution).

### Stage 5: ablations (on the Stage 2–3 configuration, not the full model)

- Drop GOES; drop stations; drop GLM lightning.
- Vary the station dropout ratio.
- Vary the context size.

### Stage 6: evaluate and ship

- Score once on the frozen test year (Oct 2025 – Sep 2026).
- Then run a 3-month live shadow run on one inference GPU.

## 4. Cost estimate

### Converting MetNet-3's compute to GPUs

- **MetNet-3's peak compute:** 512 TPUv3 cores = 256 chips at \~123 TFLOPS bf16 each, about 31 PFLOPS. *(Chip specs from memory.)*
- **H100 equivalent:** one H100 is \~1 PFLOPS dense bf16, so that's roughly **32 H100s at peak**. Real utilization differs, so assume **32–64 H100s for 7 days**.
- **One full CONUS-scale run** is about **5,400–10,800 GPU-hours.**
- **Our Northeast configuration** (\~0.4× the pixels, fewer HRRR channels) is about **2,500–5,000 GPU-hours** per full run.
- Stage 1 replaces these with measured numbers.

### Price per H100-hour (November 2026)

- **GPU-focused clouds:** $2–3 on-demand (e.g., \~$2.00–4.29 at GMI Cloud, Lambda, CoreWeave). Spot can be lower.
- **AWS:** p5 is about $6.88 on-demand, about $5.19 through Capacity Blocks, and about $3.10 on a 3-year Savings Plan.
- **Assumption used below:** $2.50 at a GPU-focused cloud and $6.88 at AWS on-demand.

### Realistic tier, by stage

| Stage | GPU-hours | At $2.50/h | At $6.88/h |
| --- | --- | --- | --- |
| 1. Smoke test | \~100 | $250 | $700 |
| 2. 8 km prototype (\~5 runs) | \~1,500 | $3.8k | $10k |
| 3. Scaling ladder (\~6 runs) | \~2,000 | $5k | $14k |
| 4. Full runs (with and without HRRR) | \~5,000–10,000 | $12.5k–25k | $34k–69k |
| 5. Ablations (\~6 small runs) | \~1,000 | $2.5k | $7k |
| **GPU subtotal** | **\~9,600–14,600** | **\~$24k–37k** | **\~$66k–100k** |

The realistic tier in the bottom line assumes GPU-focused cloud pricing, a lean ladder, and most experiments at 8 km. Pay AWS on-demand rates and the total roughly doubles or triples.

### Non-GPU costs (6 months)

| Item | Estimate | Basis |
| --- | --- | --- |
| Preprocessing: decoding \~6 years of HRRR GRIB2, regridding GOES and MRMS | $1k–3k | CPU spot instances in us-east-1, close to the data |
| Storage of training tensors (\~10–15 TB) | \~$250–350/month | HRRR subset at fp16 is \~10 TB; MRMS \~1 TB; GOES and stations small; S3 at \~$23/TB-month |
| Moving data to a GPU-focused cloud | \~$1k one-time | \~15 TB of S3 egress (from memory; avoid by training on AWS) |
| Live inference, hourly runs | \~$100–700/month | One GPU, rented only while forecasts run, versus a dedicated instance |
| **Non-GPU subtotal** | **\~$4k–9k** |  |

### What decides where you land

- Whether the Northeast run really needs 32+ GPUs, or fits in 8–16 for longer. Stage 1 answers this.
- Neo-cloud or spot pricing vs. AWS on-demand. This alone moves the total 2–3×.
- How many full runs you do. Most of the learning should come from the 8 km stages.

## 5. Ways to cut cost

- **Do most experiments at 8 km.** That's about 4× fewer pixels. Move to 4 km only for the final runs, possibly starting from 8 km weights (progressive resizing).
- **Trim HRRR channels** from 617 to \~100–150. It cuts storage and I/O \~5×, with probably little skill loss. The obs-only run needs none at all.
- **Preprocess once into training-ready tensors** so expensive GPUs never wait on GRIB decoding.
- **Use spot capacity with frequent checkpoints.** That gives roughly 2–3× cheaper GPU-hours, at the cost of babysitting interruptions.
- **Use bf16, flash-attention kernels and activation checkpointing.** These modern kernels didn't exist when MetNet-3 was trained on TPUv3.
- **Apply for credits** (availability to verify):
  - Google's TPU Research Cloud, where the original JAX/TPU recipe would feel at home
  - The NSF NAIRR pilot
  - NVIDIA Inception
  - AWS research or open-data credits
- **Stop early at the gates.** If the 8 km prototype can't beat HRRR anywhere, fix the data and features before spending on the full run.

## 6. Releasing open weights

- **Release:**
  - Weights for both variants (with HRRR and obs-only) on Hugging Face
  - Training code and the preprocessing pipeline
  - The benchmark harness and test-case index
  - A model card with every baseline score, including where the model loses
- **Licenses:**
  - Apache-2.0 for code
  - A permissive weights license (Apache-2.0, CC-BY-4.0 or OpenMDW)
  - Confirm the reimplementation's license, and make sure nothing borrowed carries non-commercial terms
- **Data:** NOAA inputs are open and redistributable. Keep any restricted mesonet data out of the training set if the weights will be released.
- **Diligence:** MetNet-3's methods are published, but before commercial use, check whether Google holds patents on techniques like densification. *(Unknown; worth a quick search, or a lawyer before any commercial product.)*
- **Framing:** experimental, not an official forecast. Point to NWS products for warnings.

## Sources

- [MetNet-3 paper: Deep Learning for Day Forecasts from Sparse Observations (arXiv 2306.06079)](https://arxiv.org/pdf/2306.06079)
- [MetNet-3 blog (Google Research)](https://research.google/blog/metnet-3-a-state-of-the-art-neural-weather-model-available-in-google-products/)
- [lucidrains/metnet3-pytorch](https://github.com/lucidrains/metnet3-pytorch)
- [AWS GPU pricing guide (Opslyft)](https://www.opslyft.com/blog/aws-gpu-pricing)
- [H100 rental prices, 2026 (Akash)](https://akash.network/the-bid/h100-rental-price-2026-cost-per-hour/)
- [GPU cloud pricing 2026 (GMI Cloud)](https://www.gmicloud.ai/en/blog/gpu-cloud-pricing-llm-inference-2026)
- [Lambda H100 pricing, Oct 2026 (Hivenet)](https://www.hivenet.com/post/nvidia-h100-pricing)
- Companion docs: GOES-East Observation-Driven Forecast Model: Plan & Benchmarking; Coastal Surface Wind Model for Pilots & Sailors
