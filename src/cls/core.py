"""Lead-lag tests between high-yield credit and stocks. Every estimate at week t uses only data up to t-1."""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def total_return(close: pd.Series, divs: pd.Series) -> pd.Series:
    """Daily total return: (close + dividend paid on the ex-date) / previous close - 1."""
    d = divs.reindex(close.index).fillna(0.0)
    return (close + d) / close.shift(1) - 1


def weekly(r: pd.Series) -> pd.Series:
    """Compound daily returns into Friday-ending weeks (weeks with no trading days are dropped)."""
    g = (1 + r.dropna()).groupby(pd.Grouper(freq="W-FRI"))
    out = g.prod() - 1
    return out[g.size() > 0]


def par_duration(y: float, n: int) -> float:
    """Modified duration of an n-year semiannual par bond at yield y (decimal)."""
    if y <= 1e-6:
        return float(n)
    return (1 - (1 + y / 2) ** (-2 * n)) / y


def treasury_weekly(yld: pd.Series, n: int) -> pd.Series:
    """Weekly return of a constant-maturity par Treasury: carry minus duration times the yield change."""
    w = yld.groupby(pd.Grouper(freq="W-FRI")).last().dropna()
    y0 = w.shift(1); dy = w - y0
    dur = y0.apply(lambda v: par_duration(v, n) if pd.notna(v) else np.nan)
    return (y0 / 52 - dur * dy).dropna()


def rolling_residual(y: pd.Series, X: pd.DataFrame, window: int) -> pd.Series:
    """Residual of y_t on X_t using coefficients fitted on the `window` weeks ending t-1 (no look-ahead)."""
    out = pd.Series(np.nan, index=y.index)
    Xc = sm.add_constant(X)
    for i in range(window, len(y)):
        b = np.linalg.lstsq(Xc.iloc[i - window:i].values, y.iloc[i - window:i].values, rcond=None)[0]
        out.iloc[i] = y.iloc[i] - Xc.iloc[i].values @ b
    return out


def predictive(y: pd.Series, x: pd.Series, lags: int = 4, controls: pd.DataFrame | None = None) -> dict:
    """Regress y_t on x_{t-1} (plus optional lagged controls); Newey-West t-stat on x."""
    df = pd.concat({"y": y, "x": x.shift(1)}, axis=1)
    if controls is not None:
        df = df.join(controls.shift(1))
    df = df.dropna()
    f = sm.OLS(df["y"], sm.add_constant(df.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"beta": float(f.params["x"]), "t": float(f.tvalues["x"]), "r2": float(f.rsquared), "n": int(f.nobs)}


def divergence_signal(spy: pd.Series, resid: pd.Series, look: int, z: float, window: int) -> pd.Series:
    """True at week t when stocks rose over `look` weeks while the credit residual's `look`-week sum sits below z
    standard deviations of its own trailing `window` history (history ends at t-1)."""
    s4 = spy.rolling(look).apply(lambda a: np.prod(1 + a) - 1, raw=True)
    e4 = resid.rolling(look).sum()
    mu = e4.shift(1).rolling(window, min_periods=window // 2).mean(); sd = e4.shift(1).rolling(window, min_periods=window // 2).std()
    return ((s4 > 0) & ((e4 - mu) / sd < z)).fillna(False)


def forward(r: pd.Series, h: int) -> pd.Series:
    """Compound return over weeks t+1..t+h."""
    return (1 + r).rolling(h).apply(np.prod, raw=True).shift(-h) - 1


def rule_returns(spy: pd.Series, bill: pd.Series, signal: pd.Series, hold: int, cost_bp: float) -> pd.Series:
    """Hold SPY; after a signal at week t, hold bills for weeks t+1..t+hold (extended by new signals). Cost per switch."""
    out_flag = pd.Series(False, index=spy.index); left = 0
    for i in range(len(spy)):
        out_flag.iloc[i] = left > 0
        left = max(left - 1, 0)
        if signal.iloc[i]:
            left = hold
    r = pd.Series(np.where(out_flag, bill.reindex(spy.index).values, spy.values), index=spy.index)
    switches = out_flag.astype(int).diff().abs().fillna(0)
    return r - switches * cost_bp / 1e4, out_flag


def stats(r: pd.Series, bill: pd.Series) -> dict:
    ex = r - bill.reindex(r.index); w = (1 + r).cumprod()
    return {"cagr": float(w.iloc[-1] ** (52 / len(r)) - 1), "vol": float(r.std() * np.sqrt(52)),
            "sharpe": float(ex.mean() / ex.std() * np.sqrt(52)), "max_dd": float((w / w.cummax() - 1).min())}
