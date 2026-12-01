# Qatar 2026 (R22) scored

**Date:** 2026-11-29 · **Code:** main@48fe997 · **Scores:** `2026-11-29-qatar-scores.csv`

- **Pre-qualifying forecast:** NUTS fit through 2026:21, made Nov 27. Output: `outputs/20261127_231618`.
- **Post-quali forecast:** the same fit, warm-start conditioned on qualifying in 99 s with no fallback. Run with `--grid-file`, using the qualifying order as the grid. Output: `outputs/qatar22_postquali`.

Both are scored with `backtest.score_round` against the race rows, which were fetched with `repair_round.py 2026 22 R`.

## Data

- **No FastF1 timing.** F1 live timing now needs an F1TV token. Race results came from jolpica through FastF1's Ergast fallback, and clean-air pace from jolpica lap times (`jolpica_laps`). Weather is not recorded, so `is_wet` is blank for R22.
- **Qualifying was entered by hand.** jolpica posted the order before the times. The 22 Q rows were built from the published lap times; RaceFans and Autosport agree to the thousandth. jolpica's order and Q1/Q2/Q3 segments match those rows exactly.
- **The grid file was the qualifying order.** Camara actually started 18th, not 15th, after a grid drop. That moves Hülkenberg, Sainz and Albon up one place each against the forecast's grid. Pérez's five-place penalty didn't change his slot, because he qualified last.

## Result

Antonelli won from P2, ahead of Russell (pole) and Piastri (P4). Verstappen was fourth from P6, and Norris fifth from P3. Lindblad retired from P8. Alonso and Stroll also retired.

| Version | Winner log loss | Podium Brier | Points Brier | Spearman | In 80% range | ANT p(win) | RUS p(win) |
|---|---|---|---|---|---|---|---|
| **Post-quali** | **1.137** | **0.052** | **0.085** | 0.86 | 21/22 | 32.1% | 40.3% |
| Pre-qualifying | 1.688 | 0.083 | 0.095 | 0.88 | 21/22 | 18.5% | 16.2% |

Lower is better for log loss and Brier, and higher is better for Spearman.

**Reference numbers:**

| Comparison | Pre-weekend | Post-quali |
|---|---|---|
| Backtest mean winner log loss (Nov 26 re-run) | 1.804 | 1.266 |
| Vegas, repaired (pre-qualifying; raw-quali grid) | 1.373 | 0.990 |
| Vegas, repaired (penalty grid) | | 0.761 |

**Baselines:** "pole wins" scores 6.91, since the pole sitter didn't win. The pace-rating baseline scores 1.68.

## What it says

- **The post-quali forecast beat its backtest average on every metric that has one.** Winner log loss was 1.137 against 1.266. Antonelli was the second favourite at 32%, and the two Mercedes together had 72%. The podium Brier of 0.052 is better than either Vegas post-quali run (0.088–0.092, repaired); R18–R20 have no podium Brier recorded on `main` to compare with.
- **Qualifying helped the winner call and the podium call, and not the order.** Post-quali log loss is 0.55 nats better than pre-qualifying. Spearman is slightly worse: 0.86 against 0.88. In the backtest (`docs/phase2-status.md`) post-quali beat pre-weekend on log loss in 75 of 88 rounds, and Spearman moved much less than log loss (0.600 to 0.665, `2026-11-26-postquali-backtest.md`). Here it went slightly the other way, which one race can do.
- **The 80% ranges held.** 21 of 22 drivers finished inside them in both versions. The one miss is Lindblad, who retired (range P7–P16 post-quali, P6–P19 pre-qualifying). Both versions gave him a 9.4% DNF chance.
- **The pace read was right about Mercedes and a little low on Antonelli.** His median clean-air lap was 0.80 s quicker than Russell's, which the forecast didn't expect from a 0.13 s qualifying gap. Russell from pole was still the right favourite on the information available. This race doesn't bear on the pole-rate finding (`2026-11-27-pole-rate-check.md`: pole won 48% of the time in rounds where the model gave it 35–50%). Pole lost here, which a 40% forecast allows.
- **Piastri beat his forecast at the front.** He finished third against a median of P5 and a 22% podium chance (Bortoleto and Hülkenberg also beat their medians by two places). Hamilton gained the most on the grid, P9 to P6. Norris lost two places from P3. Verstappen, Hamilton and Leclerc finished close to their medians.

## Championship after R22

Antonelli has 427 and Verstappen 316, so first and second are settled, as the Nov 27 projection had it. Third is between three drivers going into Abu Dhabi:

| Driver | Points |
|---|---|
| Russell | 282 |
| Hamilton | 275 |
| Norris | 274 |
| Leclerc | 256 (out of reach: a win would take him to 281) |

Before Qatar, Hamilton was third on 267, and Norris and Russell were tied on 264. Russell's second place moved him from joint fourth to third. The projection made before qualifying had Russell's top-3 chance at 42%. The next projection comes with the Abu Dhabi pre-weekend fit.
