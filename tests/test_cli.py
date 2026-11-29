"""Tests for the deterministic CLI plumbing in src/cli.py (spec sec 6):
argument parsing and the lookup helpers that go from (season, round) to
entrants / circuit metadata. The `fit`/`race`/`backtest` command bodies
themselves invoke the probabilistic model and are covered by the backtest
run, not by unit tests here (see model/pace.py module docstring)."""

import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from cli import (
    build_parser, _parse_through, _entrants_for_round, _circuit_info, _hazard_grid,
    _real_grid_for_round, _round_has_sprint, forecast_weekend,
)


class TestParseThrough:
    def test_parses_season_colon_round(self):
        assert _parse_through("2026:16") == (2026, 16)

    def test_parses_single_digit_round(self):
        assert _parse_through("2022:1") == (2022, 1)


class TestArgParsing:
    def test_fit_requires_through(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["fit"])

    def test_fit_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["fit", "--through", "2026:16"])
        assert args.through == "2026:16"
        assert args.method == "nuts"

    def test_race_requires_round(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["race", "--mode", "pre"])

    def test_race_defaults_to_pre_mode(self):
        parser = build_parser()
        args = parser.parse_args(["race", "--round", "17"])
        assert args.mode == "pre"
        assert args.season == 2026

    def test_backtest_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["backtest"])
        assert args.seasons == "2022-2025"
        assert args.rounds == "coarse"


def _toy_driver_rounds(grid_positions=(1, 2, 3)):
    rows = []
    for season_round, event, ctype in [((2023, 1), "Bahrain Grand Prix", "mixed")]:
        season, rnd = season_round
        for (team, drv), gp in zip([("Team A", "d1"), ("Team A", "d2"), ("Team B", "d3")],
                                    grid_positions):
            rows.append(dict(season=season, round=rnd, event_name=event, circuit_type=ctype,
                              session_type="R", abbreviation=drv, team=team, grid_position=gp))
    return pd.DataFrame(rows)


class TestEntrantsAndCircuitLookup:
    def test_entrants_for_round(self):
        df = _toy_driver_rounds()
        entrants = _entrants_for_round(df, 2023, 1)
        assert set(entrants["abbreviation"]) == {"d1", "d2", "d3"}

    def test_entrants_missing_round_raises(self):
        df = _toy_driver_rounds()
        with pytest.raises(ValueError):
            _entrants_for_round(df, 2023, 99)

    def test_circuit_info_looks_up_overtaking_difficulty(self):
        df = _toy_driver_rounds()
        circuits = pd.DataFrame({
            "event_name": ["Bahrain Grand Prix"], "circuit_type": ["mixed"], "overtaking_difficulty": [4.5],
        })
        circuit_type, overtaking = _circuit_info(circuits, df, 2023, 1)
        assert circuit_type == "mixed"
        assert overtaking == 4.5

    def test_circuit_info_defaults_when_unmatched(self):
        df = _toy_driver_rounds()
        circuits = pd.DataFrame({"event_name": [], "circuit_type": [], "overtaking_difficulty": []})
        circuit_type, overtaking = _circuit_info(circuits, df, 2023, 1)
        assert circuit_type == "mixed"
        assert overtaking == 3.0


class TestRealGridLookup:
    """Spec sec 3.3 step 3 / sec 6: post-quali mode reads the round's real
    starting grid rather than simulating one."""

    def test_grid_is_aligned_to_the_requested_driver_order(self):
        df = _toy_driver_rounds(grid_positions=(3, 1, 2))
        grid = _real_grid_for_round(df, 2023, 1, ["d1", "d2", "d3"])
        assert list(grid) == [3, 1, 2]
        # a different entrant ordering gets the same grid, permuted with it
        grid = _real_grid_for_round(df, 2023, 1, ["d3", "d1", "d2"])
        assert list(grid) == [2, 3, 1]

    def test_non_contiguous_grid_numbers_are_densely_ranked(self):
        """Penalties and non-starters leave gaps; positions still have to come
        out as a clean 1..n permutation for the resolver."""
        df = _toy_driver_rounds(grid_positions=(5, 12, 9))
        assert list(_real_grid_for_round(df, 2023, 1, ["d1", "d2", "d3"])) == [1, 3, 2]

    @pytest.mark.parametrize("bad", [0, np.nan])  # FastF1 writes 0 for a pit-lane start
    def test_pit_lane_and_missing_starts_rank_last_not_to_pole(self, bad):
        df = _toy_driver_rounds(grid_positions=(bad, 1, 2))
        assert _real_grid_for_round(df, 2023, 1, ["d1", "d2", "d3"])[0] == 3

    def test_round_without_a_usable_grid_raises_rather_than_silently_simulating(self):
        for df, rnd in [(_toy_driver_rounds(grid_positions=(np.nan,) * 3), 1),
                         (_toy_driver_rounds(), 99)]:
            with pytest.raises(ValueError):
                _real_grid_for_round(df, 2023, rnd, ["d1", "d2", "d3"])


def _toy_sprint_weekend(race_grid=(1, 2, 3), sprint_grid=(3, 2, 1)):
    """A sprint round as collect_v2 writes it: Q rows, an S block, an R
    block, with the two races starting from their own grids (which from 2023
    are set by separate sessions and routinely differ)."""
    rows = []
    for session, grids in [("S", sprint_grid), ("R", race_grid)]:
        for (team, drv), gp in zip([("Team A", "d1"), ("Team A", "d2"), ("Team B", "d3")], grids):
            rows.append(dict(season=2023, round=4, event_name="Azerbaijan Grand Prix",
                              circuit_type="street", session_type=session,
                              abbreviation=drv, team=team, grid_position=gp))
    return pd.DataFrame(rows)


class TestSprintRoundDetection:
    """Spec sec 3.4: the sprint is an extra event inside the round, and
    whether a round has one is read off the collected data."""

    def test_round_with_sprint_rows_is_a_sprint_weekend(self):
        assert _round_has_sprint(_toy_sprint_weekend(), 2023, 4) is True

    def test_round_without_sprint_rows_is_not(self):
        assert _round_has_sprint(_toy_driver_rounds(), 2023, 1) is False

    def test_missing_round_is_not_a_sprint_weekend(self):
        assert _round_has_sprint(_toy_sprint_weekend(), 2023, 99) is False


class TestSprintGridLookup:
    def test_sprint_grid_is_read_from_the_sprint_rows_not_the_race_rows(self):
        df = _toy_sprint_weekend(race_grid=(1, 2, 3), sprint_grid=(3, 2, 1))
        drivers = ["d1", "d2", "d3"]
        assert list(_real_grid_for_round(df, 2023, 4, drivers, session_type="S")) == [3, 2, 1]
        assert list(_real_grid_for_round(df, 2023, 4, drivers)) == [1, 2, 3]

    def test_non_sprint_round_has_no_sprint_grid_to_read(self):
        with pytest.raises(ValueError):
            _real_grid_for_round(_toy_driver_rounds(), 2023, 1, ["d1", "d2", "d3"], session_type="S")


class TestHazardGrid:
    """The grid slot sec 3.2's incident hazard is conditioned on. Pre-weekend
    there is no grid yet, so the posterior-mean quali pace has to stand in --
    and the rank direction is the easy thing to invert (quali pace is a gap to
    the session best, so *lower* is further forward)."""

    def test_real_grid_is_used_verbatim_when_given(self):
        assert list(_hazard_grid(np.array([3, 1, 2]), np.zeros((5, 3)))) == [3.0, 1.0, 2.0]

    def test_pre_weekend_grid_ranks_the_fastest_car_to_pole(self):
        quali_pace = np.array([[0.9, 0.0, 0.4], [1.1, 0.0, 0.6]])
        assert list(_hazard_grid(None, quali_pace)) == [3.0, 1.0, 2.0]
        assert sorted(_hazard_grid(None, np.array([[0.3, 0.1, 0.2, 0.4]]))) == [1.0, 2.0, 3.0, 4.0]


class TestQualiGrid:
    def test_reads_quali_classification_and_ranks_unclassified_last(self):
        from cli import _quali_grid_for_round
        df = pd.DataFrame({
            "season": 2026, "round": 1, "session_type": "Q",
            "abbreviation": ["a", "b", "c"], "finish_position": [2.0, 1.0, np.nan],
        })
        assert list(_quali_grid_for_round(df, 2026, 1, ["a", "b", "c"])) == [2, 1, 3]

    def test_raises_without_quali_rows(self):
        from cli import _quali_grid_for_round
        df = pd.DataFrame({"season": 2026, "round": 1, "session_type": "R",
                           "abbreviation": ["a"], "finish_position": [1.0]})
        with pytest.raises(ValueError):
            _quali_grid_for_round(df, 2026, 1, ["a"])


# --- slice-6: the sprint path is wired, not just implemented ---------------
#
# `sim.race.sprint_inputs_from` can only price sec 3.2's first-lap spike if
# `forecast_weekend` hands it both reliability channels and not just their
# fold. That wiring is two keyword arguments deep inside a function the rest of
# this file does not exercise, so without the tests below it could be deleted
# with the whole suite still green -- which is exactly the regression gap PR
# #10's review flagged on slice-4's own wiring. These are the cheapest fixtures
# that run `forecast_weekend` end to end.

DRIVERS = ["d1", "d2", "d3", "d4"]
TEAMS = ["Alpha", "Alpha", "Beta", "Beta"]


def _sprint_weekend_rounds():
    """Two rounds at one circuit; the second is a sprint weekend. Carries every
    column `build_reliability_data` and `build_overtaking_data` read."""
    rows = []
    for rnd in (1, 2):
        for session in ("Q", "R", "S") if rnd == 2 else ("Q", "R"):
            for i, (drv, team) in enumerate(zip(DRIVERS, TEAMS)):
                rows.append(dict(
                    season=2024, round=rnd, event_name="Bahrain Grand Prix",
                    circuit_type="mixed", session_type=session, abbreviation=drv, team=team,
                    grid_position=float(i + 1), finish_position=float(i + 1), classified=True,
                    status="Accident" if (rnd == 1 and session == "R" and i == 3) else "Finished",
                    dnf_cause="incident" if (rnd == 1 and session == "R" and i == 3) else None,
                    gap_to_winner_median_clean_air_s=0.25 * i, is_wet=False,
                ))
    return pd.DataFrame(rows)


def _fake_fit(driver_rounds, chains=2, draws=4):
    """(idata, data) standing in for a fitted pre-weekend posterior. A plain
    xarray Dataset for the same reason tests/test_conditioning.py uses one: the
    `arviz.from_dict` signature moved between the 0.x and 1.x lines, and
    xarray is all `posterior_pace_draws` touches."""
    from model.pace import CIRCUIT_TYPES

    teams = sorted(set(TEAMS))
    rounds = sorted({(int(s), int(r)) for s, r in
                      zip(driver_rounds["season"], driver_rounds["round"])})
    rng = np.random.default_rng(0)

    def arr(*extra):
        return np.abs(rng.normal(size=(chains, draws, *extra))) + 0.5

    posterior = xr.Dataset(
        {
            "car": (("chain", "draw", "team", "round"), arr(len(teams), len(rounds))),
            "car0": (("chain", "draw", "team"), arr(len(teams))),
            "driver_skill": (("chain", "draw", "driver"), arr(len(DRIVERS))),
            "quali_offset": (("chain", "draw", "driver"), arr(len(DRIVERS))),
            "driver_track": (("chain", "draw", "driver", "circuit_type"),
                              arr(len(DRIVERS), len(CIRCUIT_TYPES))),
            "race_nu": (("chain", "draw"), arr()),
            "race_sigma": (("chain", "draw"), arr()),
            "quali_sigma": (("chain", "draw"), arr()),
        },
        coords={"team": teams, "driver": DRIVERS, "circuit_type": list(CIRCUIT_TYPES),
                 "round": list(range(len(rounds)))},
    )
    data = types.SimpleNamespace(
        n_teams=len(teams), n_drivers=len(DRIVERS), n_rounds=len(rounds),
        team_to_idx={t: i for i, t in enumerate(teams)},
        driver_to_idx={d: i for i, d in enumerate(DRIVERS)},
        round_to_idx={sr: i for i, sr in enumerate(rounds)},
    )
    return types.SimpleNamespace(posterior=posterior), data


class TestForecastWeekendWiresBothReliabilityChannels:
    """slice-6: `forecast_weekend` must pass sec 3.2's two channels through to
    the resolver, or a sprint has nothing to price the first-lap spike from and
    silently falls back to scaling the combined probability flat."""

    CIRCUITS = pd.DataFrame({
        "event_name": ["Bahrain Grand Prix"], "circuit_type": ["mixed"],
        "overtaking_difficulty": [4.5],
    })

    def _run(self, monkeypatch):
        """Forecast the sprint round, capturing the `RaceTrialInputs` the
        resolver was handed."""
        import sim.race
        from model.reliability import build_reliability_data

        driver_rounds = _sprint_weekend_rounds()
        idata, data = _fake_fit(driver_rounds)
        captured = {}
        real = sim.race.sprint_inputs_from

        def spy(inputs, *a, **kw):
            captured["gp"] = inputs
            captured["sprint"] = real(inputs, *a, **kw)
            return captured["sprint"]

        monkeypatch.setattr(sim.race, "sprint_inputs_from", spy)
        gp, sprint = forecast_weekend(
            idata, data, build_reliability_data(driver_rounds), driver_rounds,
            self.CIRCUITS, season=2024, round_=2, n_trials=200, seed=0)
        return captured, gp, sprint

    def test_the_sprint_round_really_is_resolved_as_one(self, monkeypatch):
        captured, gp, sprint = self._run(monkeypatch)
        assert sprint is not None and len(sprint) == len(DRIVERS)
        assert len(gp) == len(DRIVERS)
        assert captured, "sprint_inputs_from was never called -- no sprint was resolved"

    def test_both_channels_reach_the_resolver_and_fold_to_dnf_prob(self, monkeypatch):
        from model.reliability import combined_dnf_prob

        captured, _gp, _sprint = self._run(monkeypatch)
        inputs = captured["gp"]
        assert inputs.mechanical_dnf_prob is not None, "mechanical channel not wired"
        assert inputs.incident_dnf_prob is not None, "incident channel not wired"
        assert inputs.dnf_prob == pytest.approx(
            combined_dnf_prob(inputs.mechanical_dnf_prob, inputs.incident_dnf_prob))

    def test_the_sprint_prices_the_spike_rather_than_scaling_flat(self, monkeypatch):
        """The behavioural end of the wiring: the sprint's DNF probability is
        strictly above the flat distance scaling this path used before slice-6,
        for every driver."""
        from sim.race import SPRINT_DISTANCE_RATIO

        captured, _gp, _sprint = self._run(monkeypatch)
        flat = captured["gp"].dnf_prob * SPRINT_DISTANCE_RATIO
        assert (captured["sprint"].dnf_prob > flat).all()


class TestQualiGridRejectsUntrustworthyData:
    """The helper must raise rather than turn bad quali data into a plausible
    grid whose order came from CSV row order."""

    @staticmethod
    def _q(positions, abbreviations=("a", "b", "c"), rnd=1, season=2026):
        return pd.DataFrame({
            "season": season, "round": rnd, "session_type": "Q",
            "abbreviation": list(abbreviations), "finish_position": list(positions),
        })

    def test_tied_positions_raise(self):
        from cli import _quali_grid_for_round
        with pytest.raises(ValueError, match="tied"):
            _quali_grid_for_round(self._q([1.0, 1.0, 2.0]), 2026, 1, ["a", "b", "c"])

    def test_non_positive_position_raises_rather_than_taking_pole(self):
        from cli import _quali_grid_for_round
        with pytest.raises(ValueError, match="non-positive"):
            _quali_grid_for_round(self._q([0.0, 1.0, 2.0]), 2026, 1, ["a", "b", "c"])

    def test_duplicate_driver_rows_raise(self):
        from cli import _quali_grid_for_round
        df = self._q([1.0, 2.0, 3.0], abbreviations=("a", "b", "b"))
        with pytest.raises(ValueError, match="Duplicate"):
            _quali_grid_for_round(df, 2026, 1, ["a", "b"])

    def test_entrant_with_no_quali_row_raises_and_names_them(self):
        from cli import _quali_grid_for_round
        with pytest.raises(ValueError, match="'c'"):
            _quali_grid_for_round(self._q([1.0, 2.0], abbreviations=("a", "b")), 2026, 1,
                                   ["a", "b", "c"])

    def test_other_rounds_and_seasons_are_ignored(self):
        from cli import _quali_grid_for_round
        df = pd.concat([self._q([1.0, 2.0, 3.0]),
                        self._q([3.0, 2.0, 1.0], rnd=2),
                        self._q([2.0, 3.0, 1.0], season=2025)])
        assert list(_quali_grid_for_round(df, 2026, 1, ["a", "b", "c"])) == [1, 2, 3]


class TestGridFromQualiIsWired:
    """`--grid-from-quali` is two arguments deep (cmd_race -> forecast_weekend),
    so a test on the helper alone would pass with either hop deleted -- the gap
    PR #10's review flagged for slice-4. These run the real call path."""

    CIRCUITS = TestForecastWeekendWiresBothReliabilityChannels.CIRCUITS

    def _forecast(self, monkeypatch, **kwargs):
        import cli
        from model.reliability import build_reliability_data

        calls = []
        for name in ("_quali_grid_for_round", "_real_grid_for_round"):
            real = getattr(cli, name)

            def spy(*a, _real=real, _name=name, **kw):
                calls.append((_name, kw.get("session_type", "R")))
                return _real(*a, **kw)

            monkeypatch.setattr(cli, name, spy)
        driver_rounds = _sprint_weekend_rounds()
        idata, data = _fake_fit(driver_rounds)
        gp, sprint = forecast_weekend(
            idata, data, build_reliability_data(driver_rounds), driver_rounds,
            self.CIRCUITS, season=2024, round_=2, n_trials=200, seed=0, **kwargs)
        return calls, gp, sprint

    def test_flag_routes_the_grand_prix_grid_to_the_quali_classification(self, monkeypatch):
        calls, gp, _ = self._forecast(monkeypatch, mode="post-quali", grid_from_quali=True)
        assert ("_quali_grid_for_round", "R") in calls
        assert ("_real_grid_for_round", "R") not in calls
        assert set(gp["grid_source"]) == {"quali_classification"}

    def test_flag_leaves_the_sprint_grid_on_the_sprint_rows(self, monkeypatch):
        calls, _, sprint = self._forecast(monkeypatch, mode="post-quali", grid_from_quali=True)
        assert ("_real_grid_for_round", "S") in calls
        assert set(sprint["grid_source"]) == {"sprint_grid_position"}

    def test_without_the_flag_the_race_grid_is_used(self, monkeypatch):
        calls, gp, _ = self._forecast(monkeypatch, mode="post-quali")
        assert ("_real_grid_for_round", "R") in calls
        assert ("_quali_grid_for_round", "R") not in calls
        assert set(gp["grid_source"]) == {"race_grid_position"}

    def test_pre_weekend_forecast_is_labelled_simulated(self, monkeypatch):
        calls, gp, _ = self._forecast(monkeypatch, mode="pre")
        assert not [c for c in calls if c[1] == "R"]
        assert set(gp["grid_source"]) == {"simulated"}

    @staticmethod
    def _race_args(**over):
        base = dict(round=2, season=2024, mode="post-quali", fit_dir="fit", out_dir=None,
                    n_trials=10, chains=1, seed=0, grid_from_quali=True)
        base.update(over)
        return types.SimpleNamespace(**base)

    def test_cmd_race_refuses_the_flag_without_post_quali_mode(self, capsys):
        import cli
        with pytest.raises(SystemExit) as exc:
            cli.cmd_race(self._race_args(mode="pre"))
        assert exc.value.code == 2
        assert "--grid-from-quali" in capsys.readouterr().err

    def test_cmd_race_passes_the_flag_through_to_forecast_weekend(self, monkeypatch, tmp_path):
        import cli
        import model.conditioning as conditioning

        seen = {}
        monkeypatch.setattr(cli, "load_fit", lambda d: ("idata", "data", "rel", None))
        monkeypatch.setattr(cli, "_load_driver_rounds", lambda: pd.DataFrame(
            [dict(season=2024, round=2, session_type="R", abbreviation="d1", team="T"),
             dict(season=2024, round=2, session_type="Q", abbreviation="d1", team="T",
                  gap_to_best_s=0.0)]))   # post-quali refuses a quali with no times
        monkeypatch.setattr(cli, "_load_driver_meta", lambda: None)
        monkeypatch.setattr(cli, "_load_circuits", lambda: "circuits")
        record = types.SimpleNamespace(path="warm_start", warm_start_s=1.0, total_s=1.0,
                                       applied_target_s=120.0, regression=False)
        monkeypatch.setattr(conditioning, "condition_on_quali",
                            lambda *a, **kw: ("idata2", "data2", record))
        monkeypatch.setattr(conditioning, "append_record", lambda path, rec: path)

        def fake_forecast(*a, **kw):
            seen.update(kw)
            return pd.DataFrame({"driver": ["d1"]}), None

        monkeypatch.setattr(cli, "forecast_weekend", fake_forecast)
        cli.cmd_race(self._race_args(out_dir=str(tmp_path)))
        assert seen["grid_from_quali"] is True and seen["mode"] == "post-quali"


class TestFutureRound:
    """`gp race --mode pre` for a round that has not run yet: the entry list and
    circuit have to come from somewhere other than the round's own rows."""

    def _history(self):
        rows = []
        for rnd, event in [(1, "Bahrain Grand Prix"), (2, "Las Vegas Grand Prix")]:
            for team, drv in [("Team A", "d1"), ("Team A", "d2"), ("Team B", "d3")]:
                for s in ("Q", "R"):
                    rows.append(dict(season=2026, round=rnd, event_name=event, circuit_type="mixed",
                                      session_type=s, abbreviation=drv, team=team,
                                      grid_position=1.0, finish_position=1.0, points=5.0))
        return pd.DataFrame(rows)

    def _circuits(self):
        return pd.DataFrame({
            "event_name": ["Las Vegas Grand Prix", "Qatar Grand Prix"],
            "circuit_type": ["street", "mixed"], "overtaking_difficulty": [4.0, 3.5],
        })

    def test_known_round_is_returned_untouched(self):
        from cli import with_future_round
        df = self._history()
        out = with_future_round(df, self._circuits(), 2026, 2, schedule_lookup=lambda s, r: None)
        assert out is df

    def test_defaults_to_the_latest_earlier_rounds_entrants(self):
        from cli import with_future_round
        out = with_future_round(self._history(), self._circuits(), 2026, 3,
                                event_name="Qatar Grand Prix", schedule_lookup=lambda s, r: None)
        new = out[out["round"] == 3]
        assert set(new["abbreviation"]) == {"d1", "d2", "d3"}
        assert set(new["session_type"]) == {"Q", "R"}
        assert set(new["event_name"]) == {"Qatar Grand Prix"}
        assert set(new["circuit_type"]) == {"mixed"}

    def test_placeholder_rows_carry_no_outcomes(self):
        from cli import with_future_round
        out = with_future_round(self._history(), self._circuits(), 2026, 3,
                                event_name="Qatar Grand Prix", schedule_lookup=lambda s, r: None)
        new = out[out["round"] == 3]
        assert new["grid_position"].isna().all() and new["finish_position"].isna().all()

    def test_explicit_entry_list_overrides_the_default(self):
        from cli import with_future_round
        entries = pd.DataFrame({"abbreviation": ["d1", "d9"], "team": ["Team A", "Team C"]})
        out = with_future_round(self._history(), self._circuits(), 2026, 3, entry_list=entries,
                                event_name="Qatar Grand Prix", schedule_lookup=lambda s, r: None)
        assert set(out[out["round"] == 3]["abbreviation"]) == {"d1", "d9"}

    def test_event_and_sprint_come_from_the_schedule_when_not_given(self):
        from cli import with_future_round
        out = with_future_round(self._history(), self._circuits(), 2026, 3,
                                schedule_lookup=lambda s, r: ("Qatar Grand Prix", True))
        new = out[out["round"] == 3]
        assert set(new["session_type"]) == {"Q", "S", "R"}
        assert set(new["event_name"]) == {"Qatar Grand Prix"}

    def test_explicit_event_beats_the_schedule(self):
        from cli import with_future_round
        out = with_future_round(self._history(), self._circuits(), 2026, 3,
                                event_name="Las Vegas Grand Prix", sprint=False,
                                schedule_lookup=lambda s, r: ("Qatar Grand Prix", True))
        new = out[out["round"] == 3]
        assert set(new["event_name"]) == {"Las Vegas Grand Prix"}
        assert set(new["session_type"]) == {"Q", "R"}
        assert set(new["circuit_type"]) == {"street"}

    def test_no_event_and_no_schedule_raises(self):
        from cli import with_future_round
        with pytest.raises(ValueError, match="--event"):
            with_future_round(self._history(), self._circuits(), 2026, 3,
                              schedule_lookup=lambda s, r: None)

    def test_event_missing_from_circuits_csv_raises(self):
        from cli import with_future_round
        with pytest.raises(ValueError, match="circuits.csv"):
            with_future_round(self._history(), self._circuits(), 2026, 3,
                              event_name="Mars Grand Prix", schedule_lookup=lambda s, r: None)

    def test_no_earlier_round_and_no_entry_list_raises(self):
        from cli import with_future_round
        with pytest.raises(ValueError, match="--entry-list"):
            with_future_round(self._history(), self._circuits(), 2027, 1,
                              event_name="Qatar Grand Prix", schedule_lookup=lambda s, r: None)

    def test_entry_list_needs_abbreviation_and_team(self):
        from cli import with_future_round
        with pytest.raises(ValueError, match="abbreviation"):
            with_future_round(self._history(), self._circuits(), 2026, 3,
                              entry_list=pd.DataFrame({"driver": ["d1"]}),
                              event_name="Qatar Grand Prix", schedule_lookup=lambda s, r: None)

    def test_strict_lookup_still_rejects_the_future_round(self):
        # the backtest relies on this staying strict
        with pytest.raises(ValueError):
            _entrants_for_round(self._history(), 2026, 3)

    def test_race_parser_takes_the_future_round_flags(self):
        args = build_parser().parse_args(["race", "--round", "21", "--event", "Las Vegas Grand Prix",
                                          "--entry-list", "e.csv", "--sprint"])
        assert args.event == "Las Vegas Grand Prix" and args.entry_list == "e.csv" and args.sprint is True
        assert build_parser().parse_args(["race", "--round", "21"]).sprint is None

    def test_cmd_race_wires_a_future_round_into_pre_mode(self, monkeypatch, tmp_path, capsys):
        import cli
        seen = {}
        monkeypatch.setattr(cli, "load_fit", lambda d: ("idata", "data", "rel", None))
        monkeypatch.setattr(cli, "_load_driver_rounds", self._history)
        monkeypatch.setattr(cli, "_load_circuits", self._circuits)
        monkeypatch.setattr(cli, "_schedule_event", lambda s, r: ("Qatar Grand Prix", False))

        def fake_forecast(idata, data, rel, driver_rounds, circuits, season, round_, **kw):
            seen["rounds"] = set(driver_rounds["round"])
            return pd.DataFrame({"driver": ["d1"]}), None

        monkeypatch.setattr(cli, "forecast_weekend", fake_forecast)
        args = types.SimpleNamespace(round=3, season=2026, mode="pre", fit_dir="fit",
                                     out_dir=str(tmp_path), n_trials=10, chains=1, seed=0,
                                     grid_from_quali=False)
        cli.cmd_race(args)
        assert 3 in seen["rounds"]
        assert "round 2" in capsys.readouterr().err  # says which entry list it assumed

    def test_cmd_race_refuses_post_quali_for_a_round_with_no_data(self, monkeypatch, capsys):
        import cli
        monkeypatch.setattr(cli, "load_fit", lambda d: ("idata", "data", "rel", None))
        monkeypatch.setattr(cli, "_load_driver_rounds", self._history)
        monkeypatch.setattr(cli, "_load_circuits", self._circuits)
        args = types.SimpleNamespace(round=3, season=2026, mode="post-quali", fit_dir="fit",
                                     out_dir=None, n_trials=10, chains=1, seed=0,
                                     grid_from_quali=False)
        with pytest.raises(SystemExit) as exc:
            cli.cmd_race(args)
        assert exc.value.code == 2
        assert "post-quali" in capsys.readouterr().err


    def test_cmd_race_refuses_post_quali_when_the_quali_has_no_times(self, monkeypatch, capsys):
        """jolpica posts the quali order before the times. Rows like that carry no
        gap_to_best_s, which the pace fit drops, so the refit would condition on
        no quali pace and still print a post-quali forecast."""
        import cli
        untimed = pd.DataFrame([dict(season=2026, round=3, session_type="Q", abbreviation=d,
                                     finish_position=float(i), gap_to_best_s=np.nan)
                                for i, d in enumerate(["RUS", "ANT"], start=1)])
        monkeypatch.setattr(cli, "load_fit", lambda d: ("idata", "data", "rel", None))
        monkeypatch.setattr(cli, "_load_driver_rounds", lambda: untimed)
        monkeypatch.setattr(cli, "_load_circuits", self._circuits)
        args = types.SimpleNamespace(round=3, season=2026, mode="post-quali", fit_dir="fit",
                                     out_dir=None, n_trials=10, chains=1, seed=0,
                                     grid_from_quali=True)
        with pytest.raises(SystemExit) as exc:
            cli.cmd_race(args)
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "no quali times" in err and "2026:3" in err


class TestGridFile:
    """`gp race --mode post-quali --grid-file`: an explicit starting grid (e.g. the
    published post-penalty grid) for a race that has not run yet."""

    def test_aligns_positions_to_driver_ids(self):
        from cli import _grid_from_table
        table = pd.DataFrame({"abbreviation": ["b", "c", "a"], "grid_position": [1, 2, 3]})
        assert _grid_from_table(table, ["a", "b", "c"]).tolist() == [3, 1, 2]

    def test_rejects_missing_columns(self):
        from cli import _grid_from_table
        with pytest.raises(ValueError, match="grid_position"):
            _grid_from_table(pd.DataFrame({"abbreviation": ["a"]}), ["a"])

    def test_rejects_an_entrant_with_no_row(self):
        from cli import _grid_from_table
        table = pd.DataFrame({"abbreviation": ["a", "b"], "grid_position": [1, 2]})
        with pytest.raises(ValueError, match="c"):
            _grid_from_table(table, ["a", "b", "c"])

    def test_rejects_a_driver_not_entered(self):
        from cli import _grid_from_table
        table = pd.DataFrame({"abbreviation": ["a", "b", "z"], "grid_position": [1, 2, 3]})
        with pytest.raises(ValueError, match="z"):
            _grid_from_table(table, ["a", "b"])

    def test_rejects_duplicate_drivers_and_tied_positions(self):
        from cli import _grid_from_table
        with pytest.raises(ValueError, match="duplicate"):
            _grid_from_table(pd.DataFrame({"abbreviation": ["a", "a"], "grid_position": [1, 2]}), ["a"])
        with pytest.raises(ValueError, match="tied"):
            _grid_from_table(pd.DataFrame({"abbreviation": ["a", "b"], "grid_position": [1, 1]}),
                             ["a", "b"])

    def test_rejects_positions_that_are_not_a_one_to_n_grid(self):
        from cli import _grid_from_table
        table = pd.DataFrame({"abbreviation": ["a", "b"], "grid_position": [1, 5]})
        with pytest.raises(ValueError, match="1..2"):
            _grid_from_table(table, ["a", "b"])

    def test_parser_and_refusals(self, capsys):
        import cli
        assert build_parser().parse_args(["race", "--round", "21", "--grid-file", "g.csv"]).grid_file == "g.csv"
        base = dict(round=2, season=2024, fit_dir="fit", out_dir=None, n_trials=10, chains=1, seed=0)
        with pytest.raises(SystemExit) as exc:
            cli.cmd_race(types.SimpleNamespace(mode="pre", grid_from_quali=False,
                                               grid_file="g.csv", **base))
        assert exc.value.code == 2 and "--grid-file" in capsys.readouterr().err
        with pytest.raises(SystemExit) as exc:
            cli.cmd_race(types.SimpleNamespace(mode="post-quali", grid_from_quali=True,
                                               grid_file="g.csv", **base))
        assert exc.value.code == 2 and "not both" in capsys.readouterr().err
