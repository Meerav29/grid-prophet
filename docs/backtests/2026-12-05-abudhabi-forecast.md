# Abu Dhabi 2026 (R23) forecasts

**Date:** 2026-12-05 · **Code:** main@980d074 · **Forecasts:** `2026-12-05-abudhabi-forecasts.csv`

- **Pre-qualifying forecast:** NUTS fit through 2026:22, made Dec 1. Output: `outputs/20261201_073501`.
- **Post-quali forecast:** the same fit, conditioned on R23 qualifying with `--grid-from-quali`. Output: `outputs/abudhabi23_postquali`.

Neither is scored yet. The race is on Dec 6. Scoring follows the Qatar note's method once `repair_round.py 2026 23 R` has the race rows.

## Data

- **Qualifying came from jolpica, with all 22 times.** `repair_round.py 2026 23 Q` wrote 22 rows and nothing was entered by hand. The order matches the published classification: HAD ANT RUS VER PIA HAM NOR LEC LIN LAW GAS HUL COL BEA SAI BOR ALB CAM ALO STR BOT PER. Hadjar's pole lap was 1:23.956, with Antonelli +0.117, Russell +0.204 and Verstappen +0.208.
- **The grid is the qualifying order.** As of the evening after qualifying, no grid penalties had been confirmed. Bearman's unsafe release in Q2 got Haas a €5,000 fine and no grid drop ([RaceFans](https://www.racefans.net/2026/12/05/2026-abu-dhabi-grand-prix-grid/), [Crash](https://www.crash.net/f1/results/1112081/1/f1-abu-dhabi-grand-prix-full-starting-grid-after-qualifying)). If a penalty is confirmed before the race, rerun with `--grid-file`.
- **Weather is not recorded** for the R23 quali rows, as for R21 and R22.
- **`best_lap_s` looks like the last segment's lap, not the session best.** Lawson (P10, Q3) has 1:25.219 stored, which is slower than Gasly's 1:25.169 (P11, Q2). The order and grid don't depend on it. Earlier jolpica rounds haven't been checked.

## Conditioning fell back to a full refit

The warm start took 165.4 s against the 120 s target, so `condition_on_quali` ran its full refit (79 s) and logged a §6 regression. Total time was 244.5 s. The forecast below comes from that full refit, so it is still conditioned on qualifying. This is the first fallback since the Singapore R17 real-grid run. Qatar warmed in 99 s and Vegas in 40 s. The sampler itself reported 119 s, so most of the overrun is wall-clock overhead, probably load on the laptop (compare `docs/checks/2026-11-27-slow-refit.md`). Details are in `outputs/abudhabi23_postquali/conditioning_log.csv`.

## Forecast

| Driver | Grid | p(win) pre → post | p(podium) pre → post | Median finish post |
|---|---|---|---|---|
| Antonelli | 2 | 18.3% → **29.1%** | 47.8% → **63.8%** | P3 |
| Verstappen | 4 | 24.6% → **26.6%** | 53.2% → **61.0%** | P3 |
| Russell | 3 | 12.6% → **14.1%** | 38.9% → **47.5%** | P4 |
| Hadjar | 1 | 6.2% → **11.6%** | 24.7% → **41.6%** | P4 |
| Leclerc | 8 | 15.9% → **5.5%** | 43.3% → **24.0%** | P5 |
| Hamilton | 6 | 7.1% → **4.4%** | 27.4% → **19.9%** | P6 |
| Piastri | 5 | 5.1% → **3.9%** | 21.8% → **18.4%** | P6 |
| Norris | 7 | 7.8% → **3.7%** | 28.6% → **17.3%** | P6 |

Everyone else is under 0.3% to win and 1.2% for a podium in both versions.

## What it says

- **Mercedes and Red Bull pull away.** Their four drivers hold 81% of the win probability after qualifying, against 62% before. Leclerc loses the most: P8, 0.43 s off pole.
- **The pole sitter is fourth favourite.** Hadjar's p(win) nearly doubles but stays at 11.6%, behind three cars his race pace trails. This is the case the pole-rate check (`2026-11-27-pole-rate-check.md`) flags: the post-quali model underweights pole by about 13 points across 2022–2025, worst in the ≤20% band (predicted 15%, pole won 36%). Read Hadjar's number as likely low.
- **Third in the drivers' championship.** Russell (282 points, P3) starts ahead of Hamilton (275, P6) and Norris (274, P7). His podium probability is 47.5%, against 19.9% and 17.3%.
