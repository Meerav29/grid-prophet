"""Score a pole-only odds multiplier using the archived rolling forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/backtests/2026-11-27-pole-rate-metrics.csv"


def main():
    rows = pd.read_csv(ARCHIVE)
    assert rows.postquali_status.eq("ok").all() and not rows.duplicated(["season", "round"]).any()
    pole_won = rows.actual_winner == rows.grid_pole_driver
    p = rows.p_win_pole_postquali
    # Before the 2023 evaluation starts, fit one intercept by matching
    # expected to observed pole wins in the first season.
    train = rows.season == 2022
    low, high = 0., 100.
    for _ in range(60):
        k = (low + high) / 2
        fitted = k * p[train] / (1 + (k - 1) * p[train])
        if fitted.mean() < pole_won[train].mean():
            low = k
        else:
            high = k

    normalizer = 1 + (k - 1) * p
    base_loss = rows.log_loss_winner_postquali
    # The archive stores clipped log loss. Recovering the raw winner
    # probability is exact only for interior scores.
    winner_p = np.exp(-base_loss)
    assert winner_p.between(.001, .999, inclusive="neither").all()
    adjusted = winner_p * np.where(pole_won, k, 1.) / normalizer
    candidate_loss = -np.log(adjusted.clip(.001, .999))
    holdout = rows.season > 2022
    print(f"2022 fitted pole odds multiplier {k:.6f}")
    print("slice,n,observed_pole,baseline_pole,candidate_pole,baseline_loss,candidate_loss")
    groups = [(str(year), rows.season == year) for year in sorted(rows.season.unique())]
    groups.extend([("holdout", holdout), ("pole winners", holdout & pole_won),
                   ("non-pole winners", holdout & ~pole_won)])
    for name, mask in groups:
        metrics = [pole_won, p, k * p / normalizer, base_loss, candidate_loss]
        print(f"{name},{mask.sum()}," + ",".join(f"{m[mask].mean():.5f}" for m in metrics))

    delta = (candidate_loss - base_loss)[holdout].to_numpy()
    rng = np.random.default_rng(2022)
    means = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
    lo, hi = np.quantile(means, [.025, .975])
    print(f"Paired race bootstrap, holdout mean loss delta: {delta.mean():.5f} "
          f"(95% interval {lo:.5f} to {hi:.5f})")


if __name__ == "__main__":
    main()
