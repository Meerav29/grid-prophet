"""Rolling race-level backtest (spec sec 7), phase 1 scope.

For each held-out season and round r: fit on everything strictly before
round r (earlier seasons in full, plus rounds 1..r-1 of season r), forecast
round r, score against what actually happened.

Baselines (spec sec 7):
  - "pole wins": p_win = 1 for whoever actually started on pole, 0 else.
    A zero-model baseline -- it needs no fit, just the round's own grid.
  - "pace rating": a simple Elo-style sanity check (spec sec 2: "a
    pace-rating baseline is a useful sanity check and takes an afternoon").
    Implemented here as a trailing-average-pace rating per driver
    (identical feature to the challenger's `driver_recent_pace`) converted
    to a win probability via a softmax over the round's actual entrants.

Compute-budget techniques actually used (spec sec 7):
  - ADVI by default for the backtest loop (`--method advi`), NUTS reserved
    for the production `gp fit`.
  - A coarse round grid by default (`--rounds coarse`): refit at rounds
    2, 4, 6, 9, 12, 16, 20 and score every round using the most recently
    fitted posterior (this is explicitly the sec 7 "coarser backtest grid
    for iteration" recipe). `--rounds all` runs the full per-round grid
    for the actual phase gate.
  - Reduced Monte Carlo trial count by default (5,000, vs 50k for a real
    forecast) -- ranking/log-loss metrics converge well before 50k trials
    and the backtest runs this dozens of times.

Sequential warm starts (fit round r from round r-1's posterior) and
parallelising across seasons are NOT yet implemented -- flagged as
remaining work in docs/phase1-status.md; each season's fits currently run
independently and from a fresh init, which is the main reason the full-grid
backtest is slower than the sec 7 target in this environment.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from team_names import check_team_names
from scipy.stats import spearmanr

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "..", "data")
OUTPUTS_DIR = os.path.join(_THIS_DIR, "..", "outputs")

COARSE_ROUNDS = [2, 4, 6, 9, 12, 16, 20]
EPS = 1e-3
# Podium calibration bins: ten equal-width bins on [0, 1], the same 0.1 bins
# docs/phase2-status.md reads the pre-weekend file with.
CALIBRATION_N_BINS = 10
# A round is listed as a post-quali "confident miss" when its winner log loss is
# worse than pre-weekend's by more than this many nats (~2.7x less probability
# on the actual winner). Listing only; it feeds no verdict.
POSTQUALI_WORSE_THRESHOLD_NATS = 1.0


def _log_loss_winner(p_win: dict, actual_winner: str) -> float:
    p = p_win.get(actual_winner, 0.0)
    p = min(max(p, EPS), 1 - EPS)
    return -np.log(p)


def _pole_wins_baseline(entrants: pd.DataFrame) -> dict:
    """p_win = 1 for the pole-sitter (grid_position == 1), 0 for everyone else."""
    p = {d: 0.0 for d in entrants["abbreviation"]}
    pole = entrants[entrants["grid_position"] == 1]
    if not pole.empty:
        p[pole.iloc[0]["abbreviation"]] = 1.0
    else:
        # no recorded grid (shouldn't happen for a real race row) -- fall back to uniform
        p = {d: 1.0 / len(p) for d in p}
    return p


def _pace_rating_baseline(driver_rounds: pd.DataFrame, entrants: pd.DataFrame,
                           season: int, round_: int, temperature: float = 0.4) -> dict:
    """Softmax over each entrant's trailing-mean race pace (lower gap = faster)."""
    hist = driver_rounds[(driver_rounds["session_type"] == "R") &
                          ((driver_rounds["season"] < season) |
                           ((driver_rounds["season"] == season) & (driver_rounds["round"] < round_)))]
    hist = hist.dropna(subset=["gap_to_winner_median_clean_air_s"])
    recent = hist.groupby("abbreviation")["gap_to_winner_median_clean_air_s"].apply(
        lambda s: s.tail(5).mean()
    )
    field_mean = hist["gap_to_winner_median_clean_air_s"].mean() if len(hist) else 1.0

    ratings = {}
    for d in entrants["abbreviation"]:
        ratings[d] = -recent.get(d, field_mean) / temperature
    m = max(ratings.values())
    exps = {d: np.exp(v - m) for d, v in ratings.items()}
    z = sum(exps.values())
    return {d: v / z for d, v in exps.items()}


def _actual_outcomes(driver_rounds: pd.DataFrame, season: int, round_: int) -> pd.DataFrame:
    rows = driver_rounds[(driver_rounds["season"] == season) & (driver_rounds["round"] == round_)
                          & (driver_rounds["session_type"] == "R")]
    return rows.dropna(subset=["abbreviation"])


def _brier(predicted_prob: dict, actual_hits: set) -> float:
    errs = [(predicted_prob.get(d, 0.0) - (1.0 if d in actual_hits else 0.0)) ** 2 for d in predicted_prob]
    return float(np.mean(errs)) if errs else float("nan")


def _spearman_vs_actual(forecast: pd.DataFrame, actual: pd.DataFrame) -> float:
    common = [d for d in forecast["driver"] if d in set(actual["abbreviation"])]
    model_rank = {d: i for i, d in enumerate(forecast.sort_values("exp_points", ascending=False)["driver"])
                  if d in common}
    actual_rank = dict(zip(actual["abbreviation"], actual["finish_position"]))
    if len(common) < 3:
        return float("nan")
    spear, _ = spearmanr([model_rank[d] for d in common], [actual_rank[d] for d in common])
    return spear


def score_round(forecast: pd.DataFrame, driver_rounds: pd.DataFrame, season: int, round_: int,
                 challenger_forecast: pd.DataFrame | None = None) -> dict | None:
    """Score the Bayesian model's forecast against reality and against the
    pole-wins / pace-rating baselines (spec sec 7). If `challenger_forecast`
    is given, also scores the XGBoost challenger through the identical
    metrics -- both models go through the same `sim.race` resolver and the
    same reliability draws, so this is an apples-to-apples comparison (spec
    sec 2: "phase 1's backtest decides whether it beats, matches, or gets
    ensembled with the Bayesian model")."""
    actual = _actual_outcomes(driver_rounds, season, round_)
    if actual.empty:
        return None

    actual_winner_rows = actual[actual["finish_position"] == 1]
    if actual_winner_rows.empty:
        return None
    actual_winner = actual_winner_rows.iloc[0]["abbreviation"]
    podium = set(actual[actual["finish_position"] <= 3]["abbreviation"])
    points_scorers = set(actual[actual["points"] > 0]["abbreviation"])

    p_win_model = dict(zip(forecast["driver"], forecast["p_win"]))
    p_podium_model = dict(zip(forecast["driver"], forecast["p_podium"]))
    p_points_model = dict(zip(forecast["driver"], forecast["p_points"]))

    p_win_pole = _pole_wins_baseline(actual)
    p_win_pace = _pace_rating_baseline(driver_rounds, actual, season, round_)

    pole = actual[actual["grid_position"] == 1]
    result = {
        "season": season, "round": round_, "n_drivers": len(actual),
        "actual_winner": actual_winner,
        "grid_pole_driver": pole.iloc[0]["abbreviation"] if not pole.empty else None,
        # The model's win probability for the pole sitter, so the pole-rate check
        # (Nov 11 review, item B) can compare it with how often pole converts.
        "p_win_pole_model": (float(p_win_model.get(pole.iloc[0]["abbreviation"], 0.0))
                             if not pole.empty else float("nan")),
        "log_loss_winner_model": _log_loss_winner(p_win_model, actual_winner),
        "log_loss_winner_pole": _log_loss_winner(p_win_pole, actual_winner),
        "log_loss_winner_pace_rating": _log_loss_winner(p_win_pace, actual_winner),
        "brier_podium_model": _brier(p_podium_model, podium),
        "brier_points_model": _brier(p_points_model, points_scorers),
        "spearman_model": _spearman_vs_actual(forecast, actual),
    }

    if challenger_forecast is not None:
        p_win_ch = dict(zip(challenger_forecast["driver"], challenger_forecast["p_win"]))
        p_podium_ch = dict(zip(challenger_forecast["driver"], challenger_forecast["p_podium"]))
        p_points_ch = dict(zip(challenger_forecast["driver"], challenger_forecast["p_points"]))
        result.update({
            "log_loss_winner_challenger": _log_loss_winner(p_win_ch, actual_winner),
            "brier_podium_challenger": _brier(p_podium_ch, podium),
            "brier_points_challenger": _brier(p_points_ch, points_scorers),
            "spearman_challenger": _spearman_vs_actual(challenger_forecast, actual),
        })

    return result


def forecast_race_challenger(challenger_model, reliability_data, driver_rounds: pd.DataFrame,
                              circuits: pd.DataFrame, season: int, round_: int,
                              n_trials: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Same race resolver, same reliability draws, pace sourced from the
    XGBoost challenger's quantile function instead of the pace-model
    posterior -- an apples-to-apples comparison against `cli.forecast_race`.

    Simplification: the challenger has no separate quali equation (only the
    Bayesian model does, per spec sec 3.1), so its own race-pace quantile
    draws stand in for both race pace and grid here (quali/race noise set to
    0 -- the quantile draw already carries the challenger's full predictive
    uncertainty, so adding resolver noise on top would double-count it).
    Since grid and race pace share the same per-trial draw, the grid-lock
    term this induces doesn't reorder anything, so it is harmless."""
    from model.challenger import sample_pace
    from model.reliability import (
        combined_dnf_prob, sample_incident_dnf_prob, sample_mechanical_dnf_prob,
    )
    from sim.race import RaceTrialInputs, simulate_positions, summarize_trials, load_points_table
    from cli import _entrants_for_round, _circuit_info, _round_event_name
    from model.overtaking import build_overtaking_data

    rng = np.random.default_rng(seed)
    entrants = _entrants_for_round(driver_rounds, season, round_)
    # Same fitted overtaking parameter the Bayesian path uses, off the same
    # pre-round window -- "same race resolver" above has to stay true.
    overtaking_data = build_overtaking_data(driver_rounds, circuits,
                                             before_season=season, before_round=round_,
                                             event_name=_round_event_name(driver_rounds, season, round_))
    circuit_type, overtaking_difficulty = _circuit_info(circuits, driver_rounds, season, round_,
                                                         overtaking_data)

    hist = driver_rounds[(driver_rounds["session_type"] == "R") &
                          ((driver_rounds["season"] < season) |
                           ((driver_rounds["season"] == season) & (driver_rounds["round"] < round_)))]
    hist = hist.dropna(subset=["gap_to_winner_median_clean_air_s"])
    team_recent = hist.groupby("team")["gap_to_winner_median_clean_air_s"].apply(lambda s: s.tail(5).mean())
    driver_recent = hist.groupby("abbreviation")["gap_to_winner_median_clean_air_s"].apply(lambda s: s.tail(5).mean())
    field_mean = float(hist["gap_to_winner_median_clean_air_s"].mean()) if len(hist) else 1.0

    driver_ids = entrants["abbreviation"].tolist()
    teams = entrants["team"].tolist()
    n_drivers = len(driver_ids)

    race_pace = np.zeros((n_trials, n_drivers))
    mech_prob = np.zeros((n_trials, n_drivers))
    incident_prob = np.zeros((n_trials, n_drivers))
    team_dnf_cache = {team: sample_mechanical_dnf_prob(reliability_data, team, season, n_trials, rng)
                       for team in sorted(set(teams))}

    for i, (driver, team) in enumerate(zip(driver_ids, teams)):
        trp = float(team_recent.get(team, field_mean))
        drp = float(driver_recent.get(driver, field_mean))
        race_pace[:, i] = sample_pace(challenger_model, team, driver, circuit_type, trp, drp, n_trials, rng)
        mech_prob[:, i] = team_dnf_cache[team]

    # Both channels here too, so "same reliability draws" stays true of the
    # comparison. The challenger has no quali equation, so its own race-pace
    # ranking supplies the grid slot the incident hazard needs.
    hazard_grid = np.argsort(np.argsort(race_pace.mean(axis=0))) + 1
    for i, driver in enumerate(driver_ids):
        incident_prob[:, i] = sample_incident_dnf_prob(reliability_data, driver,
                                                       hazard_grid[i], n_trials, rng)

    inputs = RaceTrialInputs(
        driver_ids=driver_ids, race_pace=race_pace,
        race_noise_nu=np.full(n_trials, 8.0), race_noise_sigma=np.zeros(n_trials),
        quali_pace=race_pace.copy(), quali_noise_sigma=np.zeros(n_trials),
        dnf_prob=combined_dnf_prob(mech_prob, incident_prob),
        overtaking_difficulty=overtaking_difficulty,
    )
    positions, dnf = simulate_positions(inputs, rng)
    points_table = load_points_table()
    return summarize_trials(positions, dnf, driver_ids, teams, points_table)


def _calibration_bins(forecast: pd.DataFrame, actual: pd.DataFrame, col: str, threshold_fn) -> list[tuple[float, bool]]:
    hits = threshold_fn(actual)
    out = []
    for _, row in forecast.iterrows():
        d = row["driver"]
        if d in set(actual["abbreviation"]):
            out.append((row[col], d in hits))
    return out


CALIBRATION_COLUMNS = ["p_podium_pred", "podium_actual", "season", "round"]


def _podium_calibration(forecast: pd.DataFrame, actual: pd.DataFrame, season: int,
                         round_: int) -> list[tuple]:
    """One (p_podium_pred, podium_actual, season, round) row per scored driver.
    Both arms write this shape, so their files can be compared row for row."""
    return [(p, hit, season, round_) for p, hit in _calibration_bins(
        forecast, actual, "p_podium", lambda a: set(a[a["finish_position"] <= 3]["abbreviation"]))]


def calibration_summary(calib: pd.DataFrame, n_bins: int = CALIBRATION_N_BINS) -> dict:
    """Binned reliability table and expected calibration error for one arm.

    Bins are equal-width on [0, 1] (p = 1.0 falls in the top bin); empty bins
    are left out of the table. ECE is the n-weighted mean of
    |mean predicted - observed rate| over the non-empty bins: 0 is perfectly
    calibrated, and it is in probability units, so 0.02 means the forecast is
    off by two points on average where its predictions actually fall."""
    if calib.empty:
        return {"n": 0, "ece": None, "bins": []}
    p = calib["p_podium_pred"].astype(float).to_numpy()
    hit = calib["podium_actual"].astype(bool).to_numpy()
    idx = np.clip(np.floor(p * n_bins).astype(int), 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        if not n:
            continue
        mean_pred, rate = float(p[mask].mean()), float(hit[mask].mean())
        ece += n / len(p) * abs(mean_pred - rate)
        bins.append({"bin_lo": b / n_bins, "bin_hi": (b + 1) / n_bins, "n": n,
                     "mean_pred": mean_pred, "observed_rate": rate})
    return {"n": len(p), "ece": float(ece), "bins": bins}


def postquali_worse_rounds(metrics_df: pd.DataFrame,
                           threshold: float = POSTQUALI_WORSE_THRESHOLD_NATS) -> list[dict]:
    """Rounds where post-quali winner log loss is worse than pre-weekend's by
    more than `threshold` nats, worst first, with the grid-pole driver and the
    actual winner. Raw material for "do the confident misses share a cause";
    no cause is inferred here."""
    cols = {"log_loss_winner_model", "log_loss_winner_postquali", "season", "round"}
    if not cols <= set(metrics_df.columns):
        return []
    both = metrics_df.dropna(subset=["log_loss_winner_postquali"])
    delta = both["log_loss_winner_postquali"] - both["log_loss_winner_model"]
    worse = both.assign(delta=delta)[delta > threshold].sort_values("delta", ascending=False)
    return [{"season": int(r["season"]), "round": int(r["round"]),
             "log_loss_pre": float(r["log_loss_winner_model"]),
             "log_loss_postquali": float(r["log_loss_winner_postquali"]),
             "delta": float(r["delta"]),
             "grid_pole_driver": r.get("grid_pole_driver"),
             "actual_winner": r.get("actual_winner")}
            for _, r in worse.iterrows()]


POST_QUALI_METRICS = ("log_loss_winner", "brier_podium", "brier_points", "spearman")


def post_quali_summary(metrics_df: pd.DataFrame, conditioning_log: pd.DataFrame,
                        rounds_mode: str = "all") -> dict:
    """Phase 2's gate in numbers (spec sec 8): does conditioning on quali beat
    the pre-weekend forecast on the *same* rounds, and how often did the warm
    start fall back (spec sec 6: a high rate is a signal, not something to
    absorb). Log-loss means are taken over rounds that have a post-quali score,
    so a round that failed to condition cannot flatter either side.

    Every attempted round is accounted for: `n_postquali_attempted`,
    `n_postquali_failed` and `postquali_failed_rounds` come from each round's
    `postquali_status`, because a round that failed never reaches the
    conditioning log and would otherwise vanish from `fallback_rate` and
    `n_regressions`. The gate verdict is only reported as a real boolean when
    it is valid -- `rounds_mode == "all"` and no attempted round failed;
    otherwise it is None and `gate_invalid_reasons` says why."""
    out: dict = {}
    scored_col = "log_loss_winner_postquali"
    both = (metrics_df.dropna(subset=[scored_col]) if scored_col in metrics_df.columns
            else metrics_df.iloc[0:0])
    out["n_rounds_scored_postquali"] = len(both)

    failed = []
    if "postquali_status" in metrics_df.columns:
        attempted = metrics_df[metrics_df["postquali_status"].notna()]
        bad = attempted[attempted["postquali_status"] != "ok"]
        failed = [f"{int(r.season)}:{int(r.round)} ({r.postquali_status})" for r in bad.itertuples()]
        out["n_postquali_attempted"] = len(attempted)
        out["n_postquali_failed"] = len(bad)
        out["postquali_failed_rounds"] = failed

    if len(both):
        for m in POST_QUALI_METRICS:
            out[f"mean_{m}_pre_paired"] = float(both[f"{m}_model"].mean())
            out[f"mean_{m}_postquali"] = float(both[f"{m}_postquali"].mean())
        out["postquali_log_loss_delta"] = (out["mean_log_loss_winner_postquali"]
                                           - out["mean_log_loss_winner_pre_paired"])
        reasons = []
        if rounds_mode != "all":
            reasons.append(f"rounds_mode={rounds_mode}: the pre forecast comes from a stale "
                           "posterior, so the delta mixes data freshness with conditioning")
        if failed:
            reasons.append(f"{len(failed)} attempted round(s) failed and are missing from the "
                           "paired means")
        out["gate_valid"] = not reasons
        out["gate_invalid_reasons"] = reasons
        out["postquali_beats_pre_log_loss"] = (bool(out["postquali_log_loss_delta"] < 0)
                                               if not reasons else None)
        out["postquali_worse_threshold_nats"] = POSTQUALI_WORSE_THRESHOLD_NATS
        out["postquali_worse_rounds"] = postquali_worse_rounds(both)
    if len(conditioning_log):
        from model.conditioning import fallback_rate, regressions
        out["fallback_rate"] = fallback_rate(conditioning_log)
        out["n_conditioned_rounds"] = len(conditioning_log)
        out["n_fallbacks"] = int(conditioning_log["fell_back"].astype(bool).sum())
        out["n_regressions"] = len(regressions(conditioning_log))
    return out


def _post_quali_arm(prior_idata, driver_rounds, driver_meta, circuits, reliability_data,
                     season: int, round_: int, n_trials: int, chains: int,
                     conditioning_records: list, outdir: str,
                     calibration_rows: list | None = None, compare_grid_curve: bool = False) -> dict:
    """Condition on round `round_`'s quali (warm-started NUTS, spec sec 6),
    forecast from the real grid, score it. Always returns a `postquali_status`
    -- "ok" with the `*_postquali` metric keys, or "conditioning_failed" /
    "forecast_failed" / "unscored" with nothing else. A failure is printed and
    counted by `post_quali_summary`; the round has no post-quali score, never a
    silent zero. Only a round that conditioned writes a conditioning record, and
    only a scored round adds rows to `calibration_rows`."""
    from dataclasses import asdict
    from cli import forecast_race
    from model.conditioning import append_record, condition_on_quali

    try:
        idata, data, record = condition_on_quali(
            driver_rounds, driver_meta, season, round_, prior_idata, chains=chains, seed=round_,
        )
    except Exception as exc:
        print(f"    WARNING: post-quali conditioning failed for {season}:{round_}: {exc}")
        return {"postquali_status": "conditioning_failed"}
    conditioning_records.append(asdict(record))
    append_record(os.path.join(outdir, "conditioning_log.csv"), record)
    print(f"    post-quali {season}:{round_} path={record.path} total={record.total_s:.1f}s"
          f"{' REGRESSION' if record.regression else ''}")
    try:
        forecast = forecast_race(idata, data, reliability_data, driver_rounds, circuits, season,
                                  round_, n_trials=n_trials, seed=round_, mode="post-quali")
    except Exception as exc:
        print(f"    WARNING: post-quali forecast failed for {season}:{round_}: {exc}")
        return {"postquali_status": "forecast_failed"}
    scored = score_round(forecast, driver_rounds, season, round_)
    if scored is None:
        print(f"    WARNING: post-quali forecast for {season}:{round_} could not be scored")
        return {"postquali_status": "unscored"}
    if calibration_rows is not None:
        calibration_rows.extend(_podium_calibration(
            forecast, _actual_outcomes(driver_rounds, season, round_), season, round_))
    out = {f"{m}_postquali": scored[f"{m}_model"] for m in POST_QUALI_METRICS}
    out["p_win_pole_postquali"] = scored.get("p_win_pole_model", float("nan"))
    if compare_grid_curve:
        candidate = forecast_race(idata, data, reliability_data, driver_rounds, circuits, season,
                                  round_, n_trials=n_trials, seed=round_, mode="post-quali",
                                  front_loaded_grid=True)
        candidate_score = score_round(candidate, driver_rounds, season, round_)
        for key in (*POST_QUALI_METRICS, "p_win_pole"):
            out[f"{key}_front_grid"] = candidate_score[f"{key}_model"]
    out["postquali_status"] = "ok"
    return out


def run_backtest(seasons: list[int], n_trials: int = 5000, method: str = "advi",
                  rounds: str = "coarse", advi_steps: int = 4000, out_dir: str | None = None,
                  post_quali: bool = False, post_quali_chains: int = 2,
                  compare_grid_curve: bool = False) -> pd.DataFrame:
    from model.pace import build_pace_data, fit_nuts, fit_advi
    from model.reliability import build_reliability_data
    from model.challenger import build_challenger_frame, fit_challenger
    from cli import forecast_race, _load_circuits

    driver_rounds = check_team_names(pd.read_csv(os.path.join(DATA_DIR, "driver_rounds.csv")))
    driver_meta_path = os.path.join(DATA_DIR, "driver_meta.csv")
    driver_meta = pd.read_csv(driver_meta_path) if os.path.exists(driver_meta_path) else None
    circuits = _load_circuits()

    results = []
    calibration_rows = []
    calibration_rows_postquali = []
    conditioning_records = []
    t_start = time.time()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = out_dir or os.path.join(OUTPUTS_DIR, f"backtest_{ts}")
    if post_quali:
        # the log is appended to per round; a reused --out-dir would otherwise
        # mix an earlier run's records into this run's counts
        os.makedirs(outdir, exist_ok=True)
        stale_log = os.path.join(outdir, "conditioning_log.csv")
        if os.path.exists(stale_log):
            os.remove(stale_log)
    if post_quali and rounds == "coarse":
        print("[backtest] WARNING: --post-quali with --rounds coarse compares a conditioned "
              "refit through round rr against a pre forecast from a stale posterior, so the "
              "delta mixes data freshness with conditioning. Use --rounds all for the gate "
              "(the summary will report the gate as invalid).")

    for season in seasons:
        season_rounds = sorted(driver_rounds[(driver_rounds["season"] == season) &
                                              (driver_rounds["session_type"] == "R")]["round"].unique())
        if not season_rounds:
            continue
        fit_rounds = [r for r in season_rounds if r >= 2]
        if rounds == "coarse":
            fit_rounds = [r for r in COARSE_ROUNDS if r in season_rounds]
        if not fit_rounds:
            continue

        cached_idata, cached_data = None, None
        cached_through = None

        for i, r in enumerate(fit_rounds):
            t0 = time.time()
            through_round = r - 1
            print(f"[backtest] season={season} round={r}: fitting through {season}:{through_round} "
                  f"({method}) ...")
            data = build_pace_data(driver_rounds, driver_meta, through_season=season, through_round=through_round)
            if method == "advi":
                idata = fit_advi(data, n=advi_steps, draws=300)
            else:
                idata = fit_nuts(data, draws=250, tune=250, chains=1)
            reliability_data = build_reliability_data(driver_rounds, through_season=season, through_round=through_round)

            challenger_model = None
            try:
                challenger_frame = build_challenger_frame(driver_rounds, through_season=season,
                                                            through_round=through_round)
                if len(challenger_frame) >= 30:
                    challenger_model = fit_challenger(challenger_frame)
            except Exception as exc:
                print(f"    WARNING: challenger fit failed: {exc}")

            fit_elapsed = time.time() - t0
            print(f"    fit done in {fit_elapsed:.1f}s (challenger={'yes' if challenger_model else 'no'})")

            # score round r, and (coarse mode) every round strictly between this
            # fit and the next fit-round using this same posterior, per sec 7's
            # "forecast the intervening rounds from the most recent fit".
            next_fit_round = fit_rounds[i + 1] if i + 1 < len(fit_rounds) else (max(season_rounds) + 1)
            score_rounds = [rr for rr in season_rounds if r <= rr < next_fit_round]

            for rr in score_rounds:
                try:
                    forecast = forecast_race(idata, data, reliability_data, driver_rounds, circuits,
                                              season, rr, n_trials=n_trials, seed=rr)
                except Exception as exc:
                    print(f"    WARNING: forecast failed for {season}:{rr}: {exc}")
                    continue

                challenger_forecast = None
                if challenger_model is not None:
                    try:
                        challenger_forecast = forecast_race_challenger(
                            challenger_model, reliability_data, driver_rounds, circuits,
                            season, rr, n_trials=n_trials, seed=rr,
                        )
                    except Exception as exc:
                        print(f"    WARNING: challenger forecast failed for {season}:{rr}: {exc}")

                metrics = score_round(forecast, driver_rounds, season, rr, challenger_forecast=challenger_forecast)
                if metrics is not None and post_quali:
                    metrics.update(_post_quali_arm(
                        idata, driver_rounds, driver_meta, circuits, reliability_data, season, rr,
                        n_trials, post_quali_chains, conditioning_records, outdir,
                        calibration_rows=calibration_rows_postquali, compare_grid_curve=compare_grid_curve,
                    ))
                if metrics is not None:
                    metrics["fit_elapsed_s"] = fit_elapsed
                    results.append(metrics)
                    calibration_rows.extend(_podium_calibration(
                        forecast, _actual_outcomes(driver_rounds, season, rr), season, rr))

    total_elapsed = time.time() - t_start
    print(f"[backtest] total elapsed: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")

    metrics_df = pd.DataFrame(results)
    calib_df = pd.DataFrame(calibration_rows, columns=CALIBRATION_COLUMNS)

    os.makedirs(outdir, exist_ok=True)
    metrics_df.to_csv(os.path.join(outdir, "backtest_metrics.csv"), index=False)
    calib_df.to_csv(os.path.join(outdir, "calibration_podium.csv"), index=False)

    summary = {
        "seasons": seasons, "n_rounds_scored": len(metrics_df), "rounds_mode": rounds,
        "method": method, "n_trials": n_trials, "total_elapsed_s": total_elapsed,
        "calibration_podium": {"pre": calibration_summary(calib_df)},
    }
    if not metrics_df.empty:
        summary.update({
            "mean_log_loss_winner_model": float(metrics_df["log_loss_winner_model"].mean()),
            "mean_log_loss_winner_pole": float(metrics_df["log_loss_winner_pole"].mean()),
            "mean_log_loss_winner_pace_rating": float(metrics_df["log_loss_winner_pace_rating"].mean()),
            "mean_brier_podium_model": float(metrics_df["brier_podium_model"].mean()),
            "mean_brier_points_model": float(metrics_df["brier_points_model"].mean()),
            "mean_spearman_model": float(metrics_df["spearman_model"].mean()),
            "beats_pole_baseline": bool(metrics_df["log_loss_winner_model"].mean() <
                                         metrics_df["log_loss_winner_pole"].mean()),
            "beats_pace_rating_baseline": bool(metrics_df["log_loss_winner_model"].mean() <
                                                metrics_df["log_loss_winner_pace_rating"].mean()),
        })
        if "log_loss_winner_challenger" in metrics_df.columns and metrics_df["log_loss_winner_challenger"].notna().any():
            ch = metrics_df.dropna(subset=["log_loss_winner_challenger"])
            summary.update({
                "n_rounds_scored_challenger": len(ch),
                "mean_log_loss_winner_challenger": float(ch["log_loss_winner_challenger"].mean()),
                "mean_brier_podium_challenger": float(ch["brier_podium_challenger"].mean()),
                "mean_brier_points_challenger": float(ch["brier_points_challenger"].mean()),
                "mean_spearman_challenger": float(ch["spearman_challenger"].mean()),
                "bayesian_beats_challenger_log_loss": bool(
                    ch["log_loss_winner_model"].mean() < ch["log_loss_winner_challenger"].mean()
                ),
            })
    if post_quali:
        summary["post_quali"] = True
        summary.update(post_quali_summary(metrics_df, pd.DataFrame(conditioning_records),
                                          rounds_mode=rounds))
        calib_post = pd.DataFrame(calibration_rows_postquali, columns=CALIBRATION_COLUMNS)
        calib_post.to_csv(os.path.join(outdir, "calibration_podium_postquali.csv"), index=False)
        # pre restricted to the rounds post-quali scored, so the two ECEs are
        # over the same races and differ only in the forecast
        paired = calib_df.merge(calib_post[["season", "round"]].drop_duplicates(),
                                on=["season", "round"])
        summary["calibration_podium"].update({
            "pre_paired": calibration_summary(paired),
            "postquali": calibration_summary(calib_post),
        })
    with open(os.path.join(outdir, "backtest_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved -> {outdir}")
    return metrics_df


# ---------------------------------------------------------------------------
# Season-level backtest (spec sec 7 season-level metrics, sec 8 Phase 3)
# ---------------------------------------------------------------------------

SEASON_CUTOFFS = (2, 6, 12)
# Legacy leave-one-season-out constructor-share Spearman at EARLY_ROUNDS=2
# (spec sec 4). Reported beside the rolling legacy number, never scored.
LEGACY_REFERENCE_SPEARMAN = 0.88


def backtest_schedule(driver_rounds: pd.DataFrame):
    """A `sim.season.remaining_calendar` loader that reads a held-out season's
    calendar off the rounds that actually ran, in FastF1's column names. A
    round is a sprint weekend if it has S rows (as `cli._round_has_sprint`)."""
    def loader(season: int) -> pd.DataFrame:
        rows = driver_rounds[driver_rounds["season"] == season]
        races = rows[rows["session_type"] == "R"].drop_duplicates("round").sort_values("round")
        sprints = set(rows.loc[rows["session_type"] == "S", "round"])
        return pd.DataFrame({
            "RoundNumber": races["round"].astype(int).to_numpy(),
            "EventName": races["event_name"].astype(str).to_numpy(),
            "EventFormat": ["sprint_qualifying" if r in sprints else "conventional"
                            for r in races["round"]],
        })
    return loader


def _champion(points: dict, wins: dict) -> str | None:
    """Most points, ties to more Grand Prix wins (as `sim.season.final_positions`)."""
    if not points:
        return None
    return max(points, key=lambda k: (points[k], wins.get(k, 0)))


def _title_brier(p_title: dict, champion: str | None) -> float:
    """Multi-class Brier on the title winner: summed over the field, 0 to 2."""
    if champion is None:
        return float("nan")
    p = dict(p_title)
    p.setdefault(champion, 0.0)
    return float(sum((v - (1.0 if k == champion else 0.0)) ** 2 for k, v in p.items()))


def _coverage80(table: pd.DataFrame, key: str, actual: dict, among=None) -> float:
    rows = table if among is None else table[table[key].isin(among)]
    hits = [r.p10_final_points <= actual.get(getattr(r, key), 0.0) <= r.p90_final_points
            for r in rows.itertuples(index=False)]
    return float(np.mean(hits)) if hits else float("nan")


def _share_spearman(predicted: dict, actual: dict) -> float:
    common = [k for k in predicted if k in actual]
    if len(common) < 3:
        return float("nan")
    rho, _ = spearmanr([predicted[k] for k in common], [actual[k] for k in common])
    return float(rho)


def score_season_cutoff(drivers: pd.DataFrame, constructors: pd.DataFrame,
                         driver_rounds: pd.DataFrame, season: int, lineup: list) -> dict:
    """Score one cutoff's championship tables against the season's real final
    standings (spec sec 7). Driver coverage is over `lineup`, the drivers the
    chain actually simulated: a driver who had already left keeps a fixed
    total, which an interval covers trivially."""
    from cli import _season_so_far

    last = int(driver_rounds.loc[driver_rounds["season"] == season, "round"].max())
    drv_pts, team_pts, drv_wins, team_wins = _season_so_far(driver_rounds, season, last)
    total = sum(team_pts.values())
    actual_share = {t: p / total for t, p in team_pts.items()} if total > 0 else {}
    return {
        "constructor_spearman_v2": _share_spearman(
            dict(zip(constructors["team"], constructors["exp_share"])), actual_share),
        "brier_drivers_title": _title_brier(dict(zip(drivers["driver"], drivers["p_title"])),
                                            _champion(drv_pts, drv_wins)),
        "brier_constructors_title": _title_brier(dict(zip(constructors["team"], constructors["p_title"])),
                                                 _champion(team_pts, team_wins)),
        "coverage80_drivers": _coverage80(drivers, "driver", drv_pts, among=lineup),
        "coverage80_constructors": _coverage80(constructors, "team", team_pts),
    }


def legacy_constructor_spearman(features: pd.DataFrame, season: int) -> float:
    """The legacy season-level model at a matching cutoff: `features` is
    `features.build_features(early_rounds=cutoff)`. Trained on seasons
    strictly before `season`, the same information the rolling v2 fit has,
    with `train.py`'s Ridge pipeline on its full feature set."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from train import FEATURE_COLS

    known = features[features["season_points_share"].notna()]
    train, test = known[known["year"] < season], known[known["year"] == season]
    if train.empty or len(test) < 3:
        return float("nan")
    model = Pipeline([("imp", SimpleImputer()), ("reg", Ridge(alpha=1.0))])
    model.fit(train[FEATURE_COLS], train["season_points_share"])
    rho, _ = spearmanr(model.predict(test[FEATURE_COLS]), test["season_points_share"])
    return float(rho)


def _legacy_features(cutoff: int) -> pd.DataFrame:
    from features import build_features

    return build_features(early_rounds=cutoff)


def season_level_summary(rows: pd.DataFrame, seasons: list, cutoffs: list) -> dict:
    """The season-level block of `backtest_summary.json`. Same discipline as
    `post_quali_summary`: every requested (season, cutoff) is accounted for,
    and `v2_beats_legacy_spearman` is None unless the run is complete -- every
    cutoff scored and a legacy number beside each one. When it is complete, the
    verdict is True only if v2's mean Spearman matches or beats legacy's at every
    cutoff (`v2_beats_legacy_spearman_by_cutoff`), not on the overall mean."""
    out: dict = {"seasons": list(seasons), "cutoffs": list(cutoffs),
                 "legacy_reference_spearman": LEGACY_REFERENCE_SPEARMAN,
                 "n_cutoffs_expected": len(seasons) * len(cutoffs)}
    ok = rows[rows["status"] == "ok"] if len(rows) else rows
    out["n_cutoffs_ok"] = len(ok)
    attempted = {(int(r.season), int(r.cutoff)) for r in rows.itertuples()} if len(rows) else set()
    missing = [f"{s}:{c} (not attempted)" for s in seasons for c in cutoffs if (s, c) not in attempted]
    failed = missing + [f"{int(r.season)}:{int(r.cutoff)} ({r.status})"
                        for r in rows.itertuples() if r.status != "ok"]
    out["failed_cutoffs"] = failed

    metrics = ["constructor_spearman_v2", "constructor_spearman_legacy", "brier_drivers_title",
               "brier_constructors_title", "coverage80_drivers", "coverage80_constructors"]
    per_cutoff = {}
    for c in cutoffs:
        at = ok[ok["cutoff"] == c] if len(ok) else ok
        per_cutoff[str(c)] = {"n_seasons": len(at),
                              **{f"mean_{m}": (float(at[m].mean()) if len(at) and at[m].notna().any()
                                               else None) for m in metrics}}
    out["per_cutoff"] = per_cutoff

    no_legacy = (ok[ok["constructor_spearman_legacy"].isna()] if len(ok) else ok)
    reasons = []
    if failed:
        reasons.append(f"{len(failed)} of {out['n_cutoffs_expected']} cutoff(s) did not score")
    if len(no_legacy):
        reasons.append(f"{len(no_legacy)} scored cutoff(s) have no legacy number to compare against")
    if len(ok) and ok["constructor_spearman_v2"].isna().any():
        reasons.append("a scored cutoff has no v2 Spearman (fewer than 3 teams in common)")
    if not len(ok):
        reasons.append("nothing scored")
    out["gate_valid"] = not reasons
    out["gate_invalid_reasons"] = reasons
    if len(ok):
        out["mean_constructor_spearman_v2"] = float(ok["constructor_spearman_v2"].mean())
        out["mean_constructor_spearman_legacy"] = (float(ok["constructor_spearman_legacy"].mean())
                                                   if ok["constructor_spearman_legacy"].notna().any()
                                                   else None)
    # Spec sec 7, Phase 3: v2 must match or beat legacy at *every* cutoff, so
    # the verdict is per cutoff. The overall means above are context only; a
    # run can win on the mean and still fail the gate at one cutoff.
    if reasons:
        out["v2_beats_legacy_spearman_by_cutoff"] = None
        out["v2_beats_legacy_spearman"] = None
    else:
        by_cutoff = {k: bool(v["mean_constructor_spearman_v2"] >= v["mean_constructor_spearman_legacy"])
                     for k, v in per_cutoff.items()}
        out["v2_beats_legacy_spearman_by_cutoff"] = by_cutoff
        out["v2_beats_legacy_spearman"] = all(by_cutoff.values())
    return out


def run_season_backtest(seasons: list[int], cutoffs=SEASON_CUTOFFS, n_trials: int = 5000,
                         method: str = "advi", advi_steps: int = 4000, advi_draws: int = 300,
                         out_dir: str | None = None, driver_rounds: pd.DataFrame | None = None,
                         driver_meta: pd.DataFrame | None = None, circuits: pd.DataFrame | None = None,
                         legacy_features=_legacy_features) -> pd.DataFrame:
    """For each held-out season and cutoff: fit through `season:cutoff`, chain
    the rest of that season with `cli.forecast_season`, and score the tables
    against how the season really ended. The chain sees only rows up to the
    cutoff; the real calendar is read off the season's own rows."""
    from cli import _entrants_for_round, _load_circuits, forecast_season
    from model.pace import build_pace_data, fit_advi, fit_nuts
    from model.reliability import build_reliability_data

    if driver_rounds is None:
        driver_rounds = check_team_names(pd.read_csv(os.path.join(DATA_DIR, "driver_rounds.csv")))
        meta_path = os.path.join(DATA_DIR, "driver_meta.csv")
        driver_meta = pd.read_csv(meta_path) if os.path.exists(meta_path) else None
    circuits = _load_circuits() if circuits is None else circuits
    outdir = out_dir or os.path.join(OUTPUTS_DIR, f"backtest_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(outdir, exist_ok=True)
    loader = backtest_schedule(driver_rounds)
    legacy_cache: dict = {}
    rows = []
    t_start = time.time()

    for season in seasons:
        season_rounds = set(driver_rounds.loc[(driver_rounds["season"] == season)
                                              & (driver_rounds["session_type"] == "R"), "round"])
        for cutoff in cutoffs:
            row = {"season": season, "cutoff": cutoff}
            rows.append(row)
            if cutoff not in season_rounds or cutoff >= max(season_rounds):
                row["status"] = "no_rounds_after_cutoff"
                continue
            t0 = time.time()
            print(f"[season-backtest] {season}: fitting through {season}:{cutoff} ({method}) ...")
            try:
                data = build_pace_data(driver_rounds, driver_meta, through_season=season,
                                       through_round=cutoff)
                idata = (fit_advi(data, n=advi_steps, draws=advi_draws) if method == "advi"
                         else fit_nuts(data, draws=250, tune=250, chains=1))
                reliability = build_reliability_data(driver_rounds, through_season=season,
                                                     through_round=cutoff)
            except Exception as exc:
                print(f"    WARNING: fit failed for {season}:{cutoff}: {exc}")
                row["status"] = "fit_failed"
                continue
            seen = driver_rounds[(driver_rounds["season"] < season)
                                 | ((driver_rounds["season"] == season) & (driver_rounds["round"] <= cutoff))]
            try:
                drivers, constructors = forecast_season(idata, data, reliability, seen, circuits,
                                                        n_trials=n_trials, seed=cutoff,
                                                        schedule_loader=loader)
            except Exception as exc:
                print(f"    WARNING: season chain failed for {season}:{cutoff}: {exc}")
                row["status"] = "forecast_failed"
                continue
            for name, table in (("drivers", drivers), ("constructors", constructors)):
                table.to_csv(os.path.join(outdir, f"season_{season}_r{cutoff}_{name}_championship.csv"),
                             index=False)
            lineup = _entrants_for_round(seen, season, cutoff)["abbreviation"].tolist()
            row.update(score_season_cutoff(drivers, constructors, driver_rounds, season, lineup))

            if cutoff not in legacy_cache:
                try:
                    legacy_cache[cutoff] = legacy_features(cutoff)
                except Exception as exc:
                    print(f"    WARNING: legacy features unavailable at cutoff {cutoff}: {exc}")
                    legacy_cache[cutoff] = None
            feats = legacy_cache[cutoff]
            row["constructor_spearman_legacy"] = (legacy_constructor_spearman(feats, season)
                                                  if feats is not None else float("nan"))
            row["status"] = "ok"
            row["elapsed_s"] = time.time() - t0

    rows_df = pd.DataFrame(rows)
    for col in ("constructor_spearman_v2", "constructor_spearman_legacy"):
        if col not in rows_df.columns:
            rows_df[col] = float("nan")
    rows_df.to_csv(os.path.join(outdir, "season_backtest_metrics.csv"), index=False)

    block = season_level_summary(rows_df, seasons, list(cutoffs))
    block.update({"method": method, "n_trials": n_trials, "total_elapsed_s": time.time() - t_start})
    # Join a race-level summary already in this --out-dir rather than overwrite it.
    summary_path = os.path.join(outdir, "backtest_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
    summary["season_level"] = block
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(block, indent=2))
    print(f"Saved -> {outdir}")
    return rows_df
