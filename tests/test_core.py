import numpy as np
import pandas as pd
from cls import core


def test_total_return_adds_dividend_on_ex_date():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    r = core.total_return(pd.Series([100.0, 99.0], index=idx), pd.Series([1.0], index=idx[1:]))
    assert abs(r.iloc[1]) < 1e-12


def test_rolling_residual_uses_only_past_weeks():
    idx = pd.date_range("2010-01-01", periods=200, freq="W-FRI"); rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)}, index=idx)
    y = 0.5 * X["a"] + rng.normal(0, 0.1, 200)
    r1 = core.rolling_residual(y, X, 104); y2 = y.copy(); y2.iloc[150:] += 100
    r2 = core.rolling_residual(y2, X, 104)
    assert np.allclose(r1.iloc[104:150], r2.iloc[104:150]) and np.isnan(r1.iloc[103])


def test_predictive_finds_planted_lead():
    idx = pd.date_range("2010-01-01", periods=600, freq="W-FRI"); rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=600), index=idx); y = 0.5 * x.shift(1).fillna(0) + rng.normal(0, 0.5, 600)
    assert core.predictive(y, x)["t"] > 5 and abs(core.predictive(x, y)["t"]) < 3


def test_rule_holds_bills_after_signal_for_hold_weeks():
    idx = pd.date_range("2020-01-03", periods=8, freq="W-FRI")
    spy = pd.Series(0.01, index=idx); bill = pd.Series(0.001, index=idx); sig = pd.Series(False, index=idx); sig.iloc[1] = True
    r, out = core.rule_returns(spy, bill, sig, 3, 0)
    assert list(out.values) == [False, False, True, True, True, False, False, False]


def test_par_duration_near_maturity_at_zero_yield():
    assert abs(core.par_duration(0.0, 5) - 5) < 1e-9 and 4.0 < core.par_duration(0.05, 5) < 4.5
