# Abu Dhabi 2026 (R23) scored

**Date:** 2026-12-06 · **Code:** main@980d074 · **Scores:** `2026-12-06-abudhabi-scores.csv`

- **Pre-qualifying forecast:** NUTS fit through 2026:22, made Dec 1. Output: `outputs/20261201_073501`.
- **Post-quali forecast:** the same fit, conditioned on qualifying, with the qualifying order as the grid (`grid_source` is `quali_classification`). Output: `outputs/abudhabi23_postquali`.

Both are scored with `backtest.score_round` against the race rows, which were fetched with `repair_round.py 2026 23 R`. The data file was backed up first to `data/driver_rounds.pre-r23r-2026-12-06.csv`.

## Data

- **No FastF1 timing, as at Qatar.** Race results came from jolpica through FastF1's Ergast fallback, and clean-air pace from jolpica lap times (`jolpica_laps`, 21 of 22 drivers; Lindblad has no pace rows). Weather is not recorded, so `is_wet` is blank for R23.
- **The result is from jolpica alone.** It is dated 2026-12-06 and the gaps are its own (Verstappen won by 1.672 s), so it isn't a cached 2025 result. When this was written, the press results pages for the 2026 race were not up yet, so it hasn't been checked against a second source.
- **The grid matched qualifying.** Every driver started where they qualified, so the post-quali grid file needed no penalty corrections.
- **The post-quali conditioning missed its time target.** The warm start took 165 s and fell back to a full refit (79 s), 245 s in all against a 120 s target. `conditioning_log.csv` flags it as a regression under spec §6. It doesn't change the forecast, but Qatar's warm start finished in 99 s, so it is worth a look.

## Result

Verstappen won from P4, 1.7 s ahead of Piastri (P5) and 2.3 s ahead of Antonelli (P2). Russell was fourth from P3. Hadjar, on pole, finished eighth. Lindblad (from P9), Bortoleto and Bottas retired.

| Version | Winner log loss | Podium Brier | Points Brier | Spearman | In 80% range | VER p(win) | HAD p(win) |
|---|---|---|---|---|---|---|---|
| **Post-quali** | **1.324** | **0.067** | 0.086 | 0.83 | **21/22** | 26.6% | 11.6% |
| Pre-qualifying | 1.403 | 0.076 | **0.084** | **0.85** | 20/22 | 24.6% | 6.2% |

Lower is better for log loss and Brier, and higher is better for Spearman.

**Reference numbers:**

| Comparison | Pre-weekend | Post-quali |
|---|---|---|
| Backtest mean winner log loss (Nov 26 re-run) | 1.804 | 1.266 |
| Qatar R22 | 1.688 | 1.137 |
| Vegas, repaired (pre-qualifying; raw-quali grid) | 1.373 | 0.990 |

**Baselines:** "pole wins" scores 6.91, since the pole sitter didn't win. The pace-rating baseline scores 2.32. Both forecasts beat both baselines.

## What it says

- **The pre-qualifying forecast did better than its backtest average, and the post-quali forecast did a little worse than its own.** Pre-qualifying scored 1.403 against a mean of 1.804. Post-quali scored 1.324 against 1.266. Verstappen was second favourite in both, at 25–27%, behind Antonelli at 29% post-quali.
- **Qualifying helped less than usual.** Post-quali beat pre-qualifying by 0.08 nats on winner log loss and by 0.009 on podium Brier, against 0.55 nats at Qatar. It was slightly worse on points Brier and on Spearman (0.83 against 0.85). Qatar went the same way on Spearman. In the backtest, post-quali beat pre-weekend on log loss in 75 of 88 rounds (`docs/phase2-status.md`), so a small gain like this one is within the normal range.
- **The model didn't believe Hadjar's pole, and it was right.** It gave the pole sitter 11.6% to win, against 29% for Antonelli (P2), 27% for Verstappen (P4) and 14% for Russell (P3). Hadjar finished eighth. That goes against the pole-rate finding (`2026-11-27-pole-rate-check.md`), where pole won more often than the model expected, but one race says little either way.
- **Race pace didn't decide the order.** Russell had the best median clean-air lap (88.739 s) and finished fourth. Verstappen's median was 0.69 s slower and he won. Piastri's was 0.26 s off Russell's. The data doesn't say why (strategy, safety cars and track position are not in it), so this note doesn't guess.
- **Piastri beat his forecast at the front for the second race running.** He finished second against a median of P6 and an 18% podium chance post-quali (22% pre-qualifying). At Qatar he was third against a median of P5. Bearman (P10 from P14) and Camara (P15 from P18) also beat their medians.
- **The 80% ranges held again.** Post-quali had 21 of 22 drivers inside their range. The miss was Lindblad, who retired from P9 (range P7–P18, with a 10.7% DNF chance). Pre-qualifying also missed Bortoleto, who retired and was classified 20th against a range of P7–P19. Lindblad has now retired in two races in a row, and Racing Bulls' 10.7% DNF chance is close to the grid's middle.
- **Qualifying took the air out of the pre-qualifying Leclerc call.** Before qualifying he was third favourite at 15.9%. He qualified eighth, which cut that to 5.5%, and he finished seventh.

## Championship, final

Antonelli is champion on 442 points, and Verstappen is second on 341. Russell took third:

| Driver | Before R23 | R23 | Final |
|---|---|---|---|
| Antonelli | 427 | 15 | 442 |
| Verstappen | 316 | 25 | 341 |
| Russell | 282 | 12 | 294 |
| Norris | 274 | 10 | 284 |
| Hamilton | 275 | 8 | 283 |
| Leclerc | 256 | 6 | 262 |

The pre-weekend projection (`outputs/season_2026_r22`) gave Russell a 67% chance of third, Hamilton 17% and Norris 16%. Russell got there. Hamilton was the projection's median fourth, and Norris passed him by a point. These points come from the race result plus the Qatar standings, since Abu Dhabi had no sprint.
