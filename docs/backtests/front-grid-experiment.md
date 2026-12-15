# Post-qualifying grid effect

The simulator on main at `10afa73` charges a constant cost per grid slot. This experiment fixes one alternative before replaying any races. For zero-based slot x and last slot L it uses x(1.5 − 0.5x/L), with the existing circuit multiplier. Pole and the last slot retain their endpoint costs. The first few passing moves cost more and the last few cost less.

## Paired GP replay

The opt-in backtest forecasts twice from the same qualifying-conditioned posterior. Both forecasts use the same entrants, penalty-adjusted grid, reliability draws and simulation seed. Target race outcomes enter the score after the forecast. Each prior uses earlier rounds, the conditioning fit holds out the target race, and overtaking difficulty is fitted through the preceding round. The grid represents what was known once the starting order was set. Both arms use main’s hand-rated circuit prior, whose historical publication dates are unavailable. A historical grid alone does not establish when a late penalty was announced.

For a bounded test, use the first four weekends of 2022, fit starting from round 1 and score rounds 2–4. This deliberately drops earlier training seasons and uses one conditioning chain. It tests the current code on a short history. To reproduce in a **fresh checkout with an empty generated data directory**, install the project requirements and run:

```bash
git fetch origin forecast-data
snapshot=48b9dce715b5974aa2269c57c6bde3b8af60eb55
git show "${snapshot}:data/driver_meta.csv" > data/driver_meta.csv
git show "${snapshot}:data/driver_rounds.csv" | python -c '
import pandas as pd, sys
d = pd.read_csv(sys.stdin)
d[d.season.eq(2022) & d["round"].le(4)].to_csv("data/driver_rounds.csv", index=False)'
OPENBLAS_NUM_THREADS=1 python -m src.cli backtest --seasons 2022 --rounds all \
  --post-quali --compare-grid-curve --method nuts --n-trials 5000 \
  --post-quali-chains 1 --out-dir outputs/front-grid-2022
```

The source is the repository's own `forecast-data` snapshot. The full driver-round file has SHA-256 `6835916ec03086ada46c8b8e17bf00849ae4eb70d5c17d5bf95a823de741cb9c`. For the 88-race run, materialize the entire driver-round file from that commit and use `--seasons 2022-2025 --post-quali-chains 2`. Compare the paired `*_postquali` and `*_front_grid` columns of `backtest_metrics.csv`. Inspect missing rounds and conditioning statuses before averaging.

All three paired rounds scored with warm starts and zero fallbacks. The values below are from 5,000 trials per arm with Python 3.12, PyMC 5.25.1 and NumPy 2.2.6.

| Round | Pole / winner | Pole probability, baseline → curve | Winner log loss, baseline → curve |
|---|---|---:|---:|
| Saudi Arabia | PER / VER | 35.54% → 41.40% | 2.854 → 3.302 |
| Australia | LEC / LEC | 46.48% → 51.60% | 0.766 → 0.662 |
| Emilia Romagna | VER / VER | 31.88% → 39.00% | 1.143 → 0.942 |
| Mean | 2/3 pole wins | 37.97% → 44.00% | 1.588 → 1.635 |

Podium Brier rose from 0.07554 to 0.07612 and points Brier from 0.18368 to 0.18437. A repeat CLI run matched every paired score column exactly. The curve improved the pole calibration gap in this small sample, but the loss on the non-pole winner outweighed the two gains. Keep the current production setting. The 88-race physical-curve comparison and sealed 2026 evaluation remain unverified.

## Archived winner-probability sensitivity

Run `python scripts/score_pole_step.py`. PR #36's checked-in NUTS scores cover 88 scored rounds and contain both the pole starter's win probability and the winner's log loss. The GP simulation and scoring algorithm did not change between that archive and the experiment base. These columns suffice to test one specific adjustment: multiply pole's win probability by k and renormalize every starter by the same sum. All non-pole starters retain their relative odds.

Fit k on 2022 alone (21 races, k = 1.191159), then freeze it across 2023–25. The hypothesis was inspired by the already published four-season summary, so this is retrospective time-ordered evidence. The adjustment is applied without using the evaluation winner. The winner identity enters only when scoring. The archive's winner probabilities lie inside the scoring clip and can be recovered from log loss. This adjustment cannot reconstruct simulator outcomes under a continuous grid curve.

| Slice | Races | Pole won | Mean pole probability, baseline → adjusted | Winner log loss, baseline → adjusted |
|---|---:|---:|---:|---:|
| 2022 fit | 21 | 42.9% | 39.0% → 42.9% | 1.426 → 1.422 |
| 2023 | 21 | 61.9% | 46.0% → 49.7% | 0.870 → 0.845 |
| 2024 | 23 | 43.5% | 38.7% → 42.5% | 1.523 → 1.518 |
| 2025 | 23 | 65.2% | 37.0% → 40.8% | 1.202 → 1.156 |
| 2023–25 | 67 | 56.7% | 40.4% → 44.2% | 1.208 → 1.183 |
| Pole won, 2023–25 | 38 | 100% | 47.1% → 50.9% | 0.843 → 0.754 |
| Non-pole won, 2023–25 | 29 | 0% | 31.7% → 35.3% | 1.685 → 1.744 |

The adjustment closes 3.7 percentage points of the holdout pole calibration gap. It increases log loss in every non-pole win. The largest seasonal gain comes in 2025. The mean paired loss difference is −0.0252 nats (race-resampled 95% interval −0.0439 to −0.0064). This descriptive interval treats races as independent and holds the 2022 multiplier fixed. The sealed 2026 evaluation has not been run.
