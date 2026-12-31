"""Stored portfolios -> decisions, the kill switch and the next portfolio, on PostgreSQL."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from sqlalchemy import Engine, create_engine, select, update

from config import load_settings
from config.settings import Settings
from data_pipeline.ingestion.calendars import SessionCalendar
from feature_engineering.persistence import FeatureRepository
from feature_engineering.tables import feature_values
from monte_carlo.calibration import RETURN_FEATURE, ReturnPanel
from monte_carlo.contracts import RegimeParameters, SimulationConfig
from monte_carlo.simulators import simulate_regime_switching
from portfolio_optimization import cli as portfolio_cli
from portfolio_optimization import service as portfolio_service
from portfolio_optimization.contracts import FloatArray
from portfolio_optimization.estimates import simple_covariance
from portfolio_optimization.service import PortfolioRun, Strategy, run_portfolio
from portfolio_optimization.tables import portfolio_runs
from regime_detection.tables import regime_history
from risk_engine import cli as risk_cli
from risk_engine.artifacts import ResetRecord
from risk_engine.contracts import LimitCheck, Method, RiskDecision, RiskMeasure, Rule
from risk_engine.metrics import monte_carlo_measure, scaled_historical_measure
from risk_engine.persistence import RiskRepository
from risk_engine.service import NotAcceptedError, RiskCheck, check_portfolio, require_accepted
from risk_engine.tables import kill_switch_trips, risk_checks, risk_decisions
from tests.integration.test_stage3_materialization import SESSIONS
from tests.integration.test_stage5_calibration import TWO_STATES, _bar_end, _materialize, _seed
from tests.integration.test_stage5_scenarios import _count, _instruments
from tests.integration.test_stage6_service import _store_returns
from tests.integration.test_stage7_decisions import _save_reset

pytestmark = pytest.mark.database
SETTINGS = load_settings("dev", environ={})
SYMBOLS = ("SPY", "QQQ", "TLT", "IEF", "SHY", "GLD")
SIMULATION = SimulationConfig(n_paths=2_000, n_steps=21, seed=0)


def _strategy(**changes: Any) -> Strategy:
    """Six ETFs without regimes, so that equal weight is always the best portfolio."""

    options = {"regime_effect": "none"} | changes
    return Strategy(
        symbols=SYMBOLS,
        lookback_sessions=160,
        settings=SETTINGS.portfolio_optimization.model_copy(update=options),
        regime_config=TWO_STATES,
        regime_symbol="SPY",
        calendar=None,
        # The short fixture has thin states and few refits; the limits have their own unit tests.
        min_state_sessions=5,
        max_label_drift=10,
    )


def _noise(seed: int, sessions: int = 360, volatility: float = 0.01) -> FloatArray:
    """Row 0 belongs to session 1, so ``returns[n:]`` starts with session ``n + 1``."""

    return np.random.default_rng(seed).normal(0, volatility, (sessions, len(SYMBOLS)))


def _store_all(engine: Engine, returns: FloatArray) -> None:
    sessions = [_bar_end(session) for session in range(1, len(returns) + 1)]
    _store_returns(engine, _instruments(engine, *SYMBOLS), sessions, returns)


def _change_a_return(engine: Engine, instrument_id: int, session: int, value: float) -> None:
    row = feature_values.c
    with engine.begin() as connection:
        connection.execute(
            update(feature_values)
            .where(row.feature_name == RETURN_FEATURE, row.bar_end_at == _bar_end(session))
            .where(row.instrument_id == instrument_id)
            .values(value=float(value))
        )


def _optimize(engine: Engine, strategy: Strategy, session: int) -> PortfolioRun:
    return run_portfolio(
        engine,
        strategy,
        as_of=_bar_end(session),
        is_accepted=RiskRepository(engine).is_accepted,
    )


def _check(engine: Engine, strategy: Strategy, session: int) -> RiskCheck:
    return check_portfolio(
        engine,
        strategy,
        as_of=_bar_end(session),
        settings=SETTINGS.risk_engine,
        simulation=SIMULATION,
    )


def _decide(engine: Engine, strategy: Strategy, session: int) -> RiskDecision:
    """Store the portfolio for ``session`` and judge it."""

    _optimize(engine, strategy, session)
    return _check(engine, strategy, session).record.decision


def _rule(decision: RiskDecision, rule: Rule) -> LimitCheck:
    (found,) = (check for check in decision.checks if check.rule == rule)
    return found


def _measured(measures: tuple[RiskMeasure, ...], method: Method, horizon: int = 1) -> RiskMeasure:
    (found,) = (
        item for item in measures if (item.method, item.horizon_sessions) == (method, horizon)
    )
    return found


def _normal_var(weights: FloatArray, covariance: FloatArray) -> float:
    return NormalDist().inv_cdf(0.99) * float(np.sqrt(weights @ covariance @ weights))


def _broken(decision: RiskDecision) -> list[Rule]:
    return [check.rule for check in decision.breaches]


def test_a_vetoed_portfolio_is_never_bought(
    clean_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """The exit test. Stage 6 may put 50% in one ETF here, and the risk engine allows 25%.

    The strategy wants as little risk as possible. At first all ETFs are alike, and it buys about
    the same of each. SHY is calm from session 171 on and then gets much more.
    """

    returns = _noise(seed=1)
    returns[170:, SYMBOLS.index("SHY")] /= 10
    _store_all(clean_engine, returns)
    strategy = _strategy(expected_returns="zero", max_weight=0.5)

    first = _optimize(clean_engine, strategy, 160).record
    assert _check(clean_engine, strategy, 160).record.decision.outcome == "accepted"
    require_accepted(clean_engine, first.portfolio_key)
    with pytest.raises(ValueError, match="no portfolio of this strategy is stored for 2024-06-19"):
        _check(clean_engine, strategy, 170)

    second = _optimize(clean_engine, strategy, 300).record
    share = float(second.target.weights[SYMBOLS.index("SHY")])
    assert 0.3 < share <= 0.5
    with pytest.raises(NotAcceptedError, match="has not been judged"):
        require_accepted(clean_engine, second.portfolio_key)
    with pytest.raises(ValueError, match="for 2024-10-27 has not been judged"):
        _optimize(clean_engine, strategy, 315)
    result = _check(clean_engine, strategy, 300)
    assert result.created and result.record.decision.outcome == "vetoed"
    settings = result.record.settings_json
    assert settings["risk_engine"]["max_weight"] == 0.25
    assert settings["refit_interval_sessions"] == TWO_STATES.refit_interval_sessions
    assert settings["simulation"] == asdict(SIMULATION)

    # The database and the log both name the limit, the measured value and the reason.
    reason = f"SHY holds {share:.2%}, limit 25.00%"
    checks = risk_checks.c
    with clean_engine.connect() as connection:
        rows = connection.execute(
            select(
                risk_decisions.c.outcome,
                checks.rule,
                checks.subject,
                checks.measured,
                checks.limit_value,
                checks.reason,
            )
            .join(risk_checks, checks.portfolio_key == risk_decisions.c.portfolio_key)
            .where(risk_decisions.c.portfolio_key == second.portfolio_key)
            .where(checks.result == "breached")
        ).all()
    assert [tuple(row) for row in rows] == [
        ("vetoed", "instrument_weight", "SHY", share, 0.25, reason)
    ]
    assert f"risk.vetoed portfolio={second.portfolio_key}" in caplog.text
    assert (
        f"risk.breached rule=instrument_weight subject=SHY measured={share} limit=0.25 "
        f"reason={reason}"
    ) in caplog.text

    with pytest.raises(NotAcceptedError, match=f"was vetoed: {reason}"):
        require_accepted(clean_engine, second.portfolio_key)
    with pytest.raises(ValueError, match="run dates in order"):
        _optimize(clean_engine, strategy, 290)
    third = _optimize(clean_engine, strategy, 315)
    assert third.created and third.previous_as_of == first.as_of
    # Bought in session 161, so prices moved the first portfolio from session 162 on.
    value = first.target.weights * np.exp(returns[161:315].sum(axis=0))
    held = third.record.problem.previous_weights
    assert held is not None
    np.testing.assert_allclose(held, value / value.sum(), rtol=1e-12)
    assert np.abs(held - second.target.weights).max() > 0.1

    # A decision is final, and running a stored date again still changes nothing.
    again = _check(clean_engine, strategy, 300)
    assert not again.created and again.record.decision == result.record.decision
    assert not _optimize(clean_engine, strategy, 300).created
    # Other data give another portfolio, but a vetoed date gets no second try.
    _change_a_return(clean_engine, first.problem.instrument_ids[0], 200, returns[199, 0] + 0.01)
    with pytest.raises(ValueError, match=r"already stored .* made from other data"):
        _optimize(clean_engine, strategy, 300)


def _fall(returns: FloatArray, weights: FloatArray, first: int, last: int) -> FloatArray:
    """Drawdown at the closes ``first`` to ``last`` of weights bought at the close before."""

    value = np.exp(returns[first - 1 : last].cumsum(axis=0)) @ (weights / weights.sum())
    return np.asarray(1 - value / np.maximum.accumulate(np.append(1.0, value))[1:])


def test_a_tripped_kill_switch_blocks_everything_until_a_person_resets_it(
    clean_engine: Engine, caplog: pytest.LogCaptureFixture
) -> None:
    """The second exit test. All ETFs fall by about 0.5% a day from session 166 to 220."""

    returns = _noise(seed=1)
    returns[165:220] = _noise(seed=2, sessions=55, volatility=0.002) - 0.005
    _store_all(clean_engine, returns)
    strategy, risk = _strategy(), RiskRepository(clean_engine)
    first = _optimize(clean_engine, strategy, 160).record
    assert _check(clean_engine, strategy, 160).record.decision.outcome == "accepted"
    # Another strategy buys later and therefore loses less.
    later = _strategy(risk_aversion=4.0)
    bought = _optimize(clean_engine, later, 195).record
    assert _check(clean_engine, later, 195).record.decision.outcome == "accepted"

    # Nothing ran while the value fell. The trip still belongs to the first close above 15%.
    blocked = _decide(clean_engine, strategy, 210)
    assert blocked.outcome == "vetoed" and _broken(blocked) == ["kill_switch"]
    falls = _fall(returns, first.target.weights, 162, 210)
    session = 162 + int(np.argmax(falls > 0.15))
    (trip,) = risk.open_trips(_bar_end(210))
    assert trip.session == _bar_end(session) < _bar_end(205)
    assert trip.trip.drawdown == pytest.approx(falls[session - 162], rel=1e-9)
    assert _rule(blocked, "kill_switch").measured == pytest.approx(falls[-1], rel=1e-9)
    known = tuple(_bar_end(day) for day in range(160, session + 1))
    ids, used = first.problem.instrument_ids, returns[159:session]
    assert trip.data_hash == ReturnPanel(ids, known, used, known[-1]).data_hash

    # Neither the other strategy nor a new one is a way around the switch.
    for other, loss in (
        (later, _fall(returns, bought.target.weights, 197, 210)[-1]),
        (_strategy(risk_aversion=3.0), 0.0),
    ):
        decision = _decide(clean_engine, other, 210)
        assert _broken(decision) == ["kill_switch"]
        assert _rule(decision, "kill_switch").measured == pytest.approx(loss, rel=1e-9)
    assert _broken(_decide(clean_engine, strategy, 212)) == ["kill_switch"]
    assert _count(clean_engine, kill_switch_trips) == 1
    assert caplog.text.count(f"risk.kill_switch_tripped session={trip.session.date()}") == 1

    # After the reset, only the strategy that tripped counts from there.
    _save_reset(clean_engine, ResetRecord(trip, _bar_end(212), "A. Person", "Losses reviewed"))
    after = _decide(clean_engine, strategy, 230)
    assert after.outcome == "accepted"
    drifted = first.target.weights * np.exp(returns[161:212].sum(axis=0))
    falls = _fall(returns, drifted, 213, 230)
    assert _rule(after, "kill_switch").measured == pytest.approx(falls[-1], rel=1e-9)
    falls = _fall(returns, bought.target.weights, 197, 230)
    decision = _decide(clean_engine, later, 230)
    assert _rule(decision, "kill_switch").measured == pytest.approx(falls[-1], rel=1e-9)
    # The old veto stays.
    assert _check(clean_engine, strategy, 212).record.decision.outcome == "vetoed"


def test_drawdown_counts_from_the_first_purchase_however_long_ago(clean_engine: Engine) -> None:
    """Falls of 9% before session 190 and 9% after 310, with 160 sessions of returns to optimize."""

    returns = _noise(seed=3, volatility=0.002)
    returns[170:188] -= 0.005
    returns[310:328] -= 0.005
    _store_all(clean_engine, returns)
    strategy = _strategy()
    assert _decide(clean_engine, strategy, 160).outcome == "accepted"
    assert _decide(clean_engine, strategy, 250).outcome == "accepted"
    last = _decide(clean_engine, strategy, 355)
    assert _broken(last) == ["kill_switch"]
    (trip,) = RiskRepository(clean_engine).open_trips(_bar_end(355))
    assert _bar_end(310) < trip.session <= _bar_end(328)


def test_portfolios_are_judged_in_order(clean_engine: Engine) -> None:
    """Two portfolios from before Stage 7 existed, when nothing was judged."""

    returns = _noise(seed=1, sessions=200)
    _store_all(clean_engine, returns)
    strategy = _strategy()
    with pytest.raises(ValueError, match="no portfolio of this strategy is stored for 2024-06-29"):
        _check(clean_engine, strategy, 180)
    for session in (160, 180):
        run_portfolio(clean_engine, strategy, as_of=_bar_end(session), is_accepted=lambda _: True)
    with pytest.raises(ValueError, match="for 2024-06-29 has not been judged"):
        _optimize(clean_engine, strategy, 200)
    with pytest.raises(ValueError, match="for 2024-06-09 has not been judged"):
        _check(clean_engine, strategy, 180)
    assert _count(clean_engine, risk_decisions) == 0
    assert not _check(clean_engine, strategy, 160).record.decision.held
    assert _check(clean_engine, strategy, 180).record.decision.held
    last = _optimize(clean_engine, strategy, 200)
    assert last.previous_as_of == _bar_end(180)
    held = last.record.problem.previous_weights
    assert held is not None
    measures = _check(clean_engine, strategy, 200).record.decision.held
    past = np.expm1(returns[40:200]) @ held
    assert _measured(measures, "historical").var == pytest.approx(-past.min(), rel=1e-9)


def test_a_date_stored_in_the_meantime_is_noticed(
    clean_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    _store_all(clean_engine, _noise(seed=1, sessions=200))
    strategy, solve = _strategy(), portfolio_service.optimize_mean_variance

    def interrupted(problem: Any) -> Any:
        monkeypatch.undo()
        _optimize(clean_engine, strategy, 180)
        return solve(problem)

    monkeypatch.setattr(portfolio_service, "optimize_mean_variance", interrupted)
    with pytest.raises(ValueError, match="cannot add 2024-07-19, because 2024-06-29"):
        _optimize(clean_engine, strategy, 200)
    assert _count(clean_engine, portfolio_runs) == 1


def test_risk_is_measured_on_what_the_portfolio_was_made_from(clean_engine: Engine) -> None:
    """SPY is calm in sessions 180-209 and stressed from 210 on, and the other ETFs follow it."""

    _seed(clean_engine)
    stored = FeatureRepository(clean_engine).read_as_of(_bar_end(SESSIONS - 1))
    market = np.array([row["value"] for row in stored if row["feature_name"] == RETURN_FEATURE][1:])
    others = np.outer(market, [0.6, 0.3, 0.1, 0.0, 0.2]) + _noise(4, len(market), 0.002)[:, 1:]
    sessions = [_bar_end(session) for session in range(1, SESSIONS)]
    _store_returns(clean_engine, _instruments(clean_engine, *SYMBOLS[1:]), sessions, others)
    strategy = _strategy(regime_effect="covariance", risk_aversion=20.0)

    # Stage 3 is three sessions behind. That it catches up before the check does not matter.
    _materialize(clean_engine, 205)
    calm = _optimize(clean_engine, strategy, 208).record
    assert (calm.regimes.risk_estimate, calm.regimes.signal_age_sessions) == ("normal", 3)
    _materialize(clean_engine, 208)
    decision = _check(clean_engine, strategy, 208).record.decision
    signal = _rule(decision, "regime_signal")
    assert (signal.result, signal.measured) == ("warning", 3)
    assert decision.outcome == "accepted" and not decision.held
    assert _measured(decision.proposed, "parametric", 21).var == pytest.approx(
        _normal_var(calm.target.weights, calm.problem.covariance), rel=1e-9
    )

    # The regimes behind a portfolio are lost, so its risk can only be measured without them.
    _materialize(clean_engine, 215)
    lost = _optimize(clean_engine, strategy, 215).record
    assert (lost.regimes.risk_estimate, lost.regimes.fallback_reason) == ("regime", None)
    with clean_engine.begin() as connection:
        connection.execute(regime_history.delete())
    decision = _check(clean_engine, strategy, 215).record.decision
    assert "input_data" in _broken(decision)
    normal = strategy.calibrate(clean_engine, _bar_end(215)).market.parameters
    assert _measured(decision.proposed, "parametric").var == pytest.approx(
        _normal_var(lost.target.weights, simple_covariance(normal, 1)), rel=1e-9
    )

    # The VaR is above its limit, but the current holdings are riskier.
    _materialize(clean_engine, 216)
    stressed = _optimize(clean_engine, strategy, 216).record
    assert stressed.regimes.risk_estimate == "regime"
    decision = _check(clean_engine, strategy, 216).record.decision
    assert decision.outcome == "accepted_reducing_risk"
    require_accepted(clean_engine, stressed.portfolio_key)
    parameters = strategy.calibrate(clean_engine, _bar_end(216)).parameters
    assert isinstance(parameters, RegimeParameters)
    scenarios = simulate_regime_switching(parameters, SIMULATION)
    covariances = {1: simple_covariance(parameters, 1), 21: stressed.problem.covariance}
    held = stressed.problem.previous_weights
    assert held is not None
    for weights, measures in ((stressed.target.weights, decision.proposed), (held, decision.held)):
        assert len(measures) == 6
        for horizon, covariance in covariances.items():
            assert _measured(measures, "parametric", horizon).var == pytest.approx(
                _normal_var(weights, covariance), rel=1e-9
            )
            simulated = monte_carlo_measure(weights, scenarios, 0.99, horizon_sessions=horizon)
            assert _measured(measures, "monte_carlo", horizon).var == pytest.approx(simulated.var)
        past = np.expm1(np.column_stack([market, others])[56:216]) @ weights
        assert _measured(measures, "historical").var == pytest.approx(-past.min())
        deciding = scaled_historical_measure(past, 0.99, decay=0.94, start_sessions=60)
        assert _measured(measures, "scaled_historical").var == pytest.approx(deciding.var)

    # Stage 3 stops. Its model is from session 189, and the next refit was due 30 sessions later.
    missed = _rule(_decide(clean_engine, strategy, 221), "regime_model")
    assert (missed.result, missed.measured) == ("warning", 1)


def test_changed_data_cost_a_portfolio_but_not_the_strategy(clean_engine: Engine) -> None:
    """A return changes by almost nothing after a portfolio was stored and before it is judged."""

    returns = _noise(seed=1, sessions=200)
    _store_all(clean_engine, returns)
    strategy = _strategy()
    first = _optimize(clean_engine, strategy, 160).record
    assert _check(clean_engine, strategy, 160).record.decision.outcome == "accepted"
    second = _optimize(clean_engine, strategy, 180).record
    changed = second.problem.instrument_ids[1]
    _change_a_return(clean_engine, changed, 100, returns[99, 1] + 1e-9)
    decision = _check(clean_engine, strategy, 180).record.decision
    assert _broken(decision) == ["input_data"]
    with pytest.raises(NotAcceptedError, match="the data changed after the portfolio was stored"):
        require_accepted(clean_engine, second.portfolio_key)

    # The veto is final, even if the old value comes back. The next date goes on as usual.
    _change_a_return(clean_engine, changed, 100, returns[99, 1])
    assert _check(clean_engine, strategy, 180).record.decision == decision
    assert _optimize(clean_engine, strategy, 200).previous_as_of == first.as_of
    assert _check(clean_engine, strategy, 200).record.decision.outcome == "accepted"


def _closes() -> list[datetime]:
    """The closes of the exchange from March to December 4, 2026."""

    calendar = SessionCalendar("XNYS")
    days = calendar.expected_completed_sessions(
        date(2026, 3, 2), date(2026, 12, 5), as_of=calendar.bounds(date(2026, 12, 4))[1]
    )
    return [calendar.bounds(day)[1] for day in days]


def _configure_commands(
    engine: Engine, database_url: str, monkeypatch: pytest.MonkeyPatch, returns: FloatArray
) -> Settings:
    """Store ``returns`` for ``_closes`` and point the commands at them. Returns the settings."""

    _store_returns(engine, _instruments(engine, *SYMBOLS), _closes(), returns)
    loaded = load_settings("dev", environ={"AEGISQUANT_DATABASE_PASSWORD": "unused"})
    settings = loaded.model_copy(
        update={
            "monte_carlo": loaded.monte_carlo.model_copy(
                update={"instruments": SYMBOLS, "lookback_sessions": 160, "n_paths": 1_000}
            ),
            "portfolio_optimization": _strategy().settings,
        }
    )
    for cli in (portfolio_cli, risk_cli):
        monkeypatch.setattr(cli, "load_settings", lambda: settings)
        monkeypatch.setattr(cli, "create_engine", lambda *_, **__: create_engine(database_url))
    return settings


def test_commands_hand_over_from_stage_6_to_stage_7_and_back(
    clean_engine: Engine,
    database_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    returns = _noise(1, len(_closes()))
    settings = _configure_commands(clean_engine, database_url, monkeypatch, returns)
    strict = settings.risk_engine.model_copy(update={"max_weight": 0.1})

    def optimize(as_of: str) -> dict[str, Any]:
        assert portfolio_cli.main(["--as-of", as_of]) == 0
        printed: dict[str, Any] = json.loads(capsys.readouterr().out)
        return printed

    first = optimize("2026-10-30T20:00:00Z")
    with pytest.raises(ValueError, match="for 2026-10-30 has not been judged"):
        optimize("2026-11-20T21:00:00Z")
    assert risk_cli.main(["check", "--as-of", "2026-10-30T20:00:00Z"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert (printed["portfolio_key"], printed["outcome"]) == (first["portfolio_key"], "accepted")

    assert optimize("2026-11-20T21:00:00Z")["previous_as_of"] == first["as_of"]
    with monkeypatch.context() as patch:
        patch.setattr(
            risk_cli, "load_settings", lambda: settings.model_copy(update={"risk_engine": strict})
        )
        assert risk_cli.main(["check", "--as-of", "2026-11-20T21:00:00Z"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "vetoed"
    assert optimize("2026-12-04T21:00:00Z")["previous_as_of"] == first["as_of"]
