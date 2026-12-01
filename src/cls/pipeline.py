"""Run the pre-registered tests; write reports/metrics.json, weekly.csv and figures."""
import json, yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import matplotlib.dates as mdates
from cls import core

cfg = yaml.safe_load(open("configs/default.yaml")); L = cfg["nw_lags"]; C, E = cfg["credit"], cfg["equity"]
NAVY, GOLD, GREY = "#1f3a5f", "#b08d2a", "#9aa5b1"
px = pd.read_parquet("data/px.parquet"); px["d"] = pd.to_datetime(px["d"])
dv = pd.read_parquet("data/divs.parquet"); dv["d"] = pd.to_datetime(dv["d"])
ts = pd.read_parquet("data/tsy.parquet"); ts["d"] = pd.to_datetime(ts["d"]); ts = ts.set_index("d").sort_index()

wk = {}
for s in (C, E):
    c = px[px.symbol == s].set_index("d")["close"].sort_index()
    d = dv[dv.symbol == s].groupby("d")["amount"].sum()
    wk[s] = core.weekly(core.total_return(c, d))
t5 = core.treasury_weekly(ts["y5"].dropna(), cfg["treasury_maturity"])
bill = (ts["y3m"].groupby(pd.Grouper(freq="W-FRI")).last().shift(1) / 52)
W = pd.concat({"hy": wk[C], "spy": wk[E], "t5": t5, "bill": bill}, axis=1).dropna()
W = W[(W.index >= cfg["start"]) & (W.index <= cfg["end"])]
W["resid"] = core.rolling_residual(W["hy"], W[["spy", "t5"]], cfg["beta_window_weeks"])
W.round(6).to_csv("reports/weekly.csv")

def tests(D):
    D2 = D.dropna(subset=["resid"])
    sig = core.divergence_signal(D["spy"], D["resid"], cfg["divergence"]["lookback_weeks"], cfg["divergence"]["z"], cfg["beta_window_weeks"])
    f4 = core.forward(D["spy"], cfg["divergence"]["hold_weeks"])
    df = pd.concat({"f": f4, "s": sig.astype(float)}, axis=1).dropna()
    import statsmodels.api as sm
    h3 = sm.OLS(df["f"], sm.add_constant(df["s"])).fit(cov_type="HAC", cov_kwds={"maxlags": cfg["divergence"]["hold_weeks"]})
    return {"H1": core.predictive(D["spy"], D["hy"], L), "H1_with_spy_lag": core.predictive(D["spy"], D["hy"], L, D[["spy"]].rename(columns={"spy": "spy_lag"})),
            "H2": core.predictive(D2["spy"], D2["resid"], L), "control_spy_leads_hy": core.predictive(D["hy"], D["spy"], L),
            "control_spy_leads_resid": core.predictive(D2["resid"], D2["spy"], L),
            "H3": {"gap_4w": float(h3.params["s"]), "t": float(h3.tvalues["s"]), "n_signal_weeks": int(df["s"].sum()), "n": int(len(df)),
                   "mean_after_signal": float(df.loc[df.s == 1, "f"].mean()), "mean_otherwise": float(df.loc[df.s == 0, "f"].mean())}}, sig

M = {"data": {"weeks": len(W), "first": str(W.index[0].date()), "last": str(W.index[-1].date()), "resid_weeks": int(W["resid"].notna().sum())}}
M["full"], sig = tests(W)
mid = pd.Timestamp(cfg["split"])
M["first_half"], _ = tests(W[W.index <= mid]); M["second_half"], _ = tests(W[W.index > mid])
rule, out = core.rule_returns(W["spy"], W["bill"], sig, cfg["divergence"]["hold_weeks"], cfg["cost_bp_per_switch"])
M["rule"] = {}
for name, idx in [("full", W.index), ("first_half", W.index[W.index <= mid]), ("second_half", W.index[W.index > mid])]:
    M["rule"][name] = {"buy_hold": core.stats(W["spy"].loc[idx], W["bill"]), "divergence_rule": core.stats(rule.loc[idx], W["bill"]),
                       "share_weeks_out": float(out.loc[idx].mean())}
M["corr_same_week_hy_spy"] = float(W["hy"].corr(W["spy"]))
M["verdict"] = {"H1": M["full"]["H1"]["t"] > 2, "H2": M["full"]["H2"]["t"] > 2, "H3": M["full"]["H3"]["t"] < -2,
                "H4": all(M["rule"][h]["divergence_rule"]["sharpe"] > M["rule"][h]["buy_hold"]["sharpe"] for h in ("first_half", "second_half")),
                "control_stocks_lead_credit": M["full"]["control_spy_leads_hy"]["t"] > 2}
json.dump(M, open("reports/metrics.json", "w"), indent=1, default=float)

# Figure 1: lead-lag t-statistics, both directions, both halves
fig, ax = plt.subplots(figsize=(10, 5)); labs = ["High yield → next-week stocks", "Credit-specific HY → next-week stocks", "Stocks → next-week high yield"]
keys = ["H1", "H2", "control_spy_leads_hy"]; x = np.arange(3)
for j, (h, col) in enumerate([("first_half", GREY), ("second_half", NAVY)]):
    ax.bar(x + (j - 0.5) * 0.35, [M[h][k]["t"] for k in keys], 0.35, color=col, label=("2008–2016" if j == 0 else "2017–2026"))
for v in (2, -2): ax.axhline(v, color=GOLD, ls="--", lw=1)
ax.axhline(0, color="black", lw=0.8); ax.set_xticks(x, labs); ax.set_ylabel("Newey-West t-statistic")
ax.set_title("Who leads whom? Weekly lead-lag between high yield (JNK) and the S&P 500 (SPY)"); ax.legend(frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("reports/figures/lead_lag.png", dpi=150)

# Figure 2: growth of $1, buy-and-hold vs divergence rule
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot((1 + W["spy"]).cumprod(), color=NAVY, lw=1.8, label="S&P 500 (SPY), buy and hold")
ax.plot((1 + rule).cumprod(), color=GOLD, lw=1.8, label="Bills during credit-equity divergences, 5 bp a switch")
ax.set_yscale("log"); ax.set_ylabel("Growth of $1 (log scale)"); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_title("Stepping out of stocks when credit weakens into an equity rally, 2008–2026"); ax.legend(frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("reports/figures/rule_growth.png", dpi=150)
print(json.dumps({k: M[k] for k in ["data", "verdict", "corr_same_week_hy_spy"]}, indent=1))
for h in ("full", "first_half", "second_half"):
    print(h, {k: (round(v["beta"], 3), round(v["t"], 2)) if "beta" in v else v for k, v in M[h].items()})
print(json.dumps(M["rule"], indent=1))
