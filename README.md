# Inverse-Volatility Multi-Asset Portfolio (Streamlit app)

Companion app to the 2270 Financial Modeling (Nova SBE) investor prospectus of group **Group A**.

The app backtests a portfolio of five ETFs (SPY, EFA, IEF, GLD, VNQ) weighted by the inverse of each
asset's trailing volatility. It compares the portfolio with a 60/40 SPY/AGG benchmark, with an equal-weight
(1/N) portfolio of the same five ETFs and with SPY.

In the sidebar the user changes the weighting rule, the volatility lookback, the rebalancing frequency, the
trading cost, the set of assets and the evaluation period. A button resets the prospectus settings. The app
has five tabs:

- **Performance:** headline figures against the 60/40, interactive cumulative returns, the risk-and-return
  table, alpha, beta and both forms of the information ratio against each benchmark, and a plain-language
  explanation of every measure.
- **Risk:** drawdowns, calendar-year returns, returns in stress episodes (2008, 2011, 2020, 2022) and
  rolling beta and alpha against the 60/40.
- **Your investment:** a Monte Carlo simulation (block bootstrap of historical returns). The user enters an
  amount, monthly contributions and a horizon, and sees the range of outcomes against the 60/40.
- **Allocation:** the allocation for the coming month, the weights over time, turnover and cost drag.
- **Method:** data, timing, formulas and consistency with the notebook.

`strategy.py` holds every calculation. The notebook submitted with the prospectus contains an identical
copy of it, so the app's default settings reproduce the prospectus numbers.

- Deployed app: https://steady-five.streamlit.app
- Data: Yahoo Finance through the `yfinance` API, adjusted close prices, monthly, prices from 2004-12-01
  to 2026-10-31 (portfolio returns Jan 2006 to Oct 2026). Risk-free rate: 13-week T-bill (`^IRX`).
- Fallback: Yahoo Finance sometimes blocks requests from cloud servers. If the download fails, the app
  loads `data/monthly_data.csv`, a saved copy of the same monthly data downloaded through the API, and says
  so in the sidebar. The notebook always downloads from the API.

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. On share.streamlit.io choose *Create app*, pick the repository and branch, and set the main file to `app.py`.

## AI use

The code was written with Claude Code (Anthropic) and checked by the group: the app's default output was
compared number by number with the notebook's Tables 2 and 3, and the notebook cross-checks the
measures against `quantstats`.
