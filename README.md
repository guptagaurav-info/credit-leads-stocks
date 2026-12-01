# Does high yield lead stocks? Credit and equity lead-lag, 2007–2026

Credit desks often say the bond market "sees it first": high-yield bonds weaken before stocks do. The academic evidence points the other way. Kwan (1996) found that stock returns lead bond returns for the same firm, and Downing, Underwood and Xing (2009) found that stocks lead high-yield bonds intraday. This project tests the market-level version of the claim on public data from December 2007 to November 2026, using the largest liquid high-yield ETF an investor can trade daily (JNK) against the S&P 500 (SPY). The design and pass marks were committed before any result (see `configs/default.yaml` and the first commit).

## Results

- **No lead in either direction at a weekly horizon.** Last week's high-yield return did not predict this week's S&P 500 return (Newey-West t = −1.16). A credit-specific return, with stock and Treasury exposure removed using betas from the past two years only, did not either (t = 0.62). The two moved together in the same week (correlation 0.71).
- **The textbook direction appeared once.** In 2008–2016, last week's stock return predicted this week's credit-specific high-yield return (t = 2.82), as the literature found. In 2017–2026 it vanished (t = −0.50).
- **Divergence carried some information recently.** When stocks rose over four weeks while credit-specific high yield fell more than one standard deviation, the S&P 500 returned 0.1% over the next four weeks against 1.0% otherwise across 2008–2026 (gap −0.9 points, t = −1.54, 69 signal weeks). In 2017–2026 the gap was −1.7 points (t = −2.13); in 2008–2016 it was −0.2 points (t = −0.21).
- **The rule did not pass.** Moving to bills for four weeks after each divergence, at 5 bp a switch, matched buy-and-hold on Sharpe over the full period (0.57 vs 0.57). It lagged in 2008–2016 (Sharpe 0.38 vs 0.43) and helped in 2017–2026 (0.79 vs 0.71, worst drawdown −23% vs −32%), so it fails the both-halves test set in advance.

Pre-registered hypotheses: H1 (high yield leads stocks, t > 2) rejected (t = −1.16). H2 (credit-specific high yield leads stocks) rejected (t = 0.62). H3 (stocks underperform after a credit-equity divergence, t < −2) rejected over the full sample (t = −1.54); it passes in 2017–2026 only. H4 (divergence rule beats buy-and-hold on Sharpe in both halves) rejected. Control (stocks lead high yield, t > 2) not found over the full sample (t = 0.19).

![Lead-lag t-statistics](reports/figures/lead_lag.png)

![Divergence rule vs buy and hold](reports/figures/rule_growth.png)

## The commercial case

| Element | What it is |
|---|---|
| Who pays | Multi-asset and credit allocators, risk teams that run cross-asset dashboards, wealth platforms that publish "credit is warning" commentary |
| The problem | Credit-equity divergence is a popular warning sign, but it is rarely measured with stock and rate exposure removed, or tested out of sample |
| The product | A cross-asset divergence monitor: credit-specific high-yield return net of trailing stock and Treasury betas, a weekly divergence flag, and its running out-of-sample record |
| Proof | 991 weeks of JNK and SPY; design fixed in advance; both halves reported; costs included |
| Build vs buy | Days on public ETF and Treasury data; most dashboards compare raw spreads to raw equity moves |
| Pricing logic | Illustrative: in 2017–2026, the four weeks after a divergence returned 1.7 points less than other four-week windows; on a $1bn equity sleeve, cutting exposure by a tenth for each flagged four-week window would have avoided about $1.7m of that shortfall per window; $25–50k a year per team |
| Adoption risk | The signal failed in 2008–2016; it is a risk overlay to monitor, not a timing rule to trade |
| KPI | Weeks flagged; drawdown and return in flagged vs unflagged weeks, updated out of sample |

## Method

1. Data: JNK and SPY daily closes and cash dividends, and US Treasury par yields, from a public mirror (checksum-pinned). HYG is not in the mirror, so JNK stands in for high yield.
2. Weekly total returns, Friday to Friday. The 5-year Treasury return is carry minus modified duration times the yield change; cash earns the 3-month bill yield known at the start of each week.
3. Credit-specific high-yield return: JNK minus its fitted exposure to SPY and the 5-year Treasury, with coefficients estimated on the 104 weeks ending the week before (no look-ahead).
4. Lead-lag: this week's return regressed on last week's, in both directions, Newey-West errors (4 lags), full sample and halves split at the end of 2016.
5. Divergence: stocks up over four weeks while the four-week credit-specific return is more than one standard deviation below its trailing two-year mean. Forward four-week S&P 500 return compared, and a rule that holds bills for four weeks after each signal at 5 bp a switch.

```mermaid
flowchart LR
  A["JNK and SPY daily prices and dividends; Treasury par yields, 2007-2026 (sha256 pinned)"] --> B["Weekly total returns; 5-year Treasury and bill returns from yields"]
  B --> C["Credit-specific high yield: JNK net of trailing stock and Treasury betas (past 104 weeks only)"]
  B --> D["Lead-lag: last week's credit vs this week's stocks, and the reverse"]
  C --> D
  C --> E["Divergence: stocks up over 4 weeks while credit-specific HY falls 1 sd"]
  E --> F["Next 4 weeks of S&P 500; rule moves to bills, 5 bp a switch"]
  D --> G["Verdict, split 2008-2016 vs 2017-2026"]
  F --> G
```

## Run it

```
pip install -r requirements.txt
make ingest   # downloads the public files (~0.5 GB), checks sha256, writes the extracts
make run      # reports/metrics.json, weekly.csv and figures (about a minute)
make test
```

## Limits

- ETF prices, not bond prices: JNK trades at a premium or discount to the value of its bonds, and that gap moves with stocks in stress, which can blur any lead.
- Weekly data cannot see intraday leads, where the literature finds stocks move first.
- The credit-specific return depends on a linear two-factor model with a two-year window.
- 69 divergence weeks over 19 years is a small sample; the 2017–2026 result rests on 37.

## Sources

- Kwan, S. H. (1996). Firm-specific information and the correlation between individual stocks and bonds. *Journal of Financial Economics*, 40(1), 63–80.
- Downing, C., Underwood, S. and Xing, Y. (2009). The relative informational efficiency of stocks and bonds: an intraday analysis. *Journal of Financial and Quantitative Analysis*, 44(5), 1081–1102.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
- JNK, SPY and Treasury par yields: [huggingface.co/datasets/defeatbeta/yahoo-finance-data](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data) (ODC-BY).

## Disclosure

Independent research on public data, not investment advice. Code and text were produced with AI assistance and reviewed by the author.
