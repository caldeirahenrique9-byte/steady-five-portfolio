"""Steady Five: interactive app for the Inverse-Volatility Multi-Asset Portfolio.

Every calculation comes from strategy.py, the same code as the notebook, so the
default settings reproduce the notebook and the prospectus.
Run locally with:  streamlit run app.py
"""
import os
import pathlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import strategy as S

START, END = "2004-12-01", "2026-11-01"  # same explicit sample as the notebook
SNAPSHOT = pathlib.Path(__file__).parent / "data" / "monthly_data.csv"
SN, BN, EN, PN = "Strategy", "60/40 benchmark", "1/N (same assets)", "SPY"
COL = {SN: "#1f4e79", BN: "#c55a11", EN: "#4f9d3a", PN: "#9a9a9a"}
DEFAULTS = {"scheme": "inverse_vol", "lookback": 12, "freq": "Monthly", "cost": 10,
            "assets": list(S.ASSETS), "period": (2006, 2026)}

st.set_page_config(page_title="Steady Five portfolio", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- data
@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance...")
def load_data():
    """Live data from the Yahoo Finance API; saved snapshot if the API fails."""
    if os.environ.get("USE_SNAPSHOT") != "1":
        try:
            prices = S.download_prices(S.ASSETS + ["AGG", S.RF_TICKER], START, END)
            return S.monthly_data(prices, S.ASSETS + ["AGG"]), "live"
        except Exception:
            pass
    return S.load_snapshot(SNAPSHOT), "snapshot"


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

data, source = load_data()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Assumptions")
    scheme = st.radio("Weighting rule", ["inverse_vol", "equal"], key="scheme",
                      format_func=lambda s: "Inverse volatility" if s == "inverse_vol" else "Equal weights (1/N)")
    lookback = st.slider("Volatility lookback (months)", 3, 36, key="lookback",
                         help="Months of past returns used to estimate each asset's volatility. "
                              "Also sets when the backtest can start.")
    freq = st.selectbox("Rebalancing frequency", ["Monthly", "Quarterly", "Annual"], key="freq")
    rebalance_every = {"Monthly": 1, "Quarterly": 3, "Annual": 12}[freq]
    cost_bps = st.slider("Trading cost (bps per unit of turnover)", 0, 100, key="cost")
    assets = st.multiselect("Assets held", S.ASSETS, key="assets",
                            format_func=lambda a: f"{a}: {S.ASSET_NAMES[a]}")
    period = st.slider("Evaluation period (years)", 2006, 2026, key="period")
    st.button("Reset to prospectus settings", on_click=reset_defaults, width="stretch")
    if source == "live":
        st.success("Data: live from Yahoo Finance (yfinance API).")
    else:
        st.warning("Yahoo Finance did not respond, so the app uses a saved copy of the same "
                   "monthly data (downloaded through the API, Jan 2005 to Oct 2026).")

if len(assets) < 2:
    st.warning("Select at least two assets.")
    st.stop()

# ---------------------------------------------------------------- backtest
strat, weights, bench, rf_all, spy_all = S.run_all(data, lookback, rebalance_every, cost_bps, scheme, assets)
ew = S.run_equal_weight(data, lookback, rebalance_every, cost_bps, assets)
R_all = pd.DataFrame({SN: strat["net"], BN: bench["net"], EN: ew["net"], PN: spy_all})
mask = (R_all.index.year >= period[0]) & (R_all.index.year <= period[1])
R, rf = R_all[mask], rf_all[mask]
if len(R) < 24:
    st.warning("The evaluation period has fewer than 24 months of strategy returns. "
               "Widen the period or shorten the lookback.")
    st.stop()
start_point = R.index[0] - pd.offsets.MonthEnd(1)
perf = {c: S.performance(R[c], rf) for c in R}

pct = lambda x, d=1: f"{x:.{d}%}"
scheme_label = "inverse-volatility" if scheme == "inverse_vol" else "equal-weight (1/N)"

# ---------------------------------------------------------------- header
st.title("Steady Five: Inverse-Volatility Multi-Asset Portfolio")
st.caption(f"Five ETFs ({', '.join(assets)}) with {scheme_label} weights, rebalanced {freq.lower()}, "
           f"{cost_bps} bps trading cost. Evaluation period: {R.index[0]:%b %Y} to {R.index[-1]:%b %Y} "
           f"({len(R)} months). All returns are total returns net of trading costs, in US dollars. "
           "Past performance does not guarantee future results.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Performance", "Risk", "Your investment",
                                        "Allocation", "Method"])

# ================================================================ PERFORMANCE
with tab1:
    s, b = perf[SN], perf[BN]
    k = st.columns(5)
    k[0].metric("Compound annual growth", pct(s["Compound annual growth rate"], 2),
                f"{(s['Compound annual growth rate'] - b['Compound annual growth rate']) * 100:+.2f} pp vs 60/40")
    k[1].metric("Volatility", pct(s["Annualised volatility"], 2),
                f"{(s['Annualised volatility'] - b['Annualised volatility']) * 100:+.2f} pp vs 60/40",
                delta_color="inverse")
    k[2].metric("Sharpe ratio", f"{s['Sharpe ratio']:.2f}",
                f"{s['Sharpe ratio'] - b['Sharpe ratio']:+.2f} vs 60/40")
    k[3].metric("Maximum drawdown", pct(s["Maximum drawdown"]),
                f"{(s['Maximum drawdown'] - b['Maximum drawdown']) * 100:+.1f} pp vs 60/40")
    k[4].metric("Growth of 1", f"{(1 + R[SN]).prod():.2f}",
                f"{(1 + R[SN]).prod() - (1 + R[BN]).prod():+.2f} vs 60/40")

    c1, c2 = st.columns([4, 1])
    c1.subheader("Cumulative net return (all series start at 1)")
    log_y = c2.toggle("Log scale", value=True)
    fig = go.Figure()
    for c in R:
        w = pd.concat([pd.Series([1.0], index=[start_point]), (1 + R[c]).cumprod()])
        fig.add_trace(go.Scatter(x=w.index, y=w.values, name=c, line=dict(color=COL[c], width=2.6 if c == SN else 1.6),
                                 hovertemplate="%{x|%b %Y}: %{y:.2f}"))
    fig.update_layout(height=430, hovermode="x unified", legend=dict(orientation="h", y=1.08),
                      yaxis_type="log" if log_y else "linear", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Risk and return")
    rows = ["Annualised average return", "Annualised volatility", "Sharpe ratio",
            "Compound annual growth rate", "Maximum drawdown"]
    t1 = pd.DataFrame({c: [perf[c][r] for r in rows] for c in R}, index=rows)
    st.dataframe(t1.style.format("{:.2%}", subset=pd.IndexSlice[[r for r in rows if r != "Sharpe ratio"], :])
                 .format("{:.2f}", subset=pd.IndexSlice[["Sharpe ratio"], :]), width="stretch")

    st.subheader("Strategy against each benchmark (regression of excess returns)")
    reg = {}
    for c in [BN, EN, PN]:
        m = S.performance(R[SN], rf, R[c])
        reg[f"vs {c}"] = {
            "Alpha (annualised)": m["Alpha (annualised)"], "t-stat of alpha": m["t-stat of alpha"],
            "Beta (not annualised)": m["Beta"], "Residual volatility": m["Residual volatility"],
            "Information ratio, alpha / sigma(e)": m["Information ratio"],
            "Information ratio, tracking-error form": S.tracking_error_ir(R[SN], R[c]),
        }
    t2 = pd.DataFrame(reg)
    pct_rows = ["Alpha (annualised)", "Residual volatility"]
    st.dataframe(t2.style.format("{:.2f}")
                 .format("{:.2%}", subset=pd.IndexSlice[pct_rows, :]), width="stretch")

    m_b = S.performance(R[SN], rf, R[BN])
    m_e = S.performance(R[SN], rf, R[EN])
    with st.expander("What do these numbers mean for an investor?", expanded=True):
        st.markdown(f"""
- **Average return and growth.** The strategy earned {pct(s['Annualised average return'], 2)} a year on average
  ({pct(s['Compound annual growth rate'], 2)} compounded), against {pct(b['Annualised average return'], 2)} for the 60/40.
  One unit invested at the start became {(1 + R[SN]).prod():.2f}.
- **Volatility.** Returns typically moved {pct(s['Annualised volatility'], 1)} around their average in a year,
  against {pct(b['Annualised volatility'], 1)} for the 60/40. Lower means a smoother ride.
- **Sharpe ratio.** Each unit of risk earned {s['Sharpe ratio']:.2f} units of return above the T-bill,
  against {b['Sharpe ratio']:.2f} for the 60/40. With about {len(R) / 12:.0f} years of data, differences below roughly
  0.2 are within the range that luck alone can produce.
- **Maximum drawdown.** The worst fall from a previous high was {pct(s['Maximum drawdown'])},
  against {pct(b['Maximum drawdown'])} for the 60/40. This is the loss an investor had to sit through.
- **Beta.** When the 60/40 moved 1% above the T-bill, the strategy moved {m_b['Beta']:.2f}% on average.
- **Alpha.** After adjusting for that beta, the strategy earned {pct(m_b['Alpha (annualised)'], 2)} a year more than the
  60/40 (t-statistic {m_b['t-stat of alpha']:.2f}; values below about 2 are not statistically reliable).
- **Versus 1/N of the same assets.** Alpha is {pct(m_e['Alpha (annualised)'], 2)} with beta {m_e['Beta']:.2f}.
  This comparison isolates the weighting rule: same ETFs, different weights.
- **Information ratio.** Alpha per unit of risk not explained by the benchmark: {m_b['Information ratio']:.2f} against
  the 60/40. Values near zero mean the strategy's deviations from the benchmark earned little.
""")

# ================================================================ RISK
with tab2:
    st.subheader("Drawdowns: fall from the previous peak")
    fig = go.Figure()
    for c in R:
        dd = S.drawdowns(R[c])
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=c, line=dict(color=COL[c], width=2 if c == SN else 1.2),
                                 fill="tozeroy" if c == SN else None, hovertemplate="%{x|%b %Y}: %{y:.1%}"))
    fig.update_layout(height=360, hovermode="x unified", yaxis_tickformat=".0%",
                      legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Calendar-year returns")
        yr = R[[SN, BN, EN]].groupby(R.index.year).apply(lambda g: (1 + g).prod() - 1)
        fig = go.Figure([go.Bar(x=yr.index, y=yr[c], name=c, marker_color=COL[c]) for c in yr])
        fig.update_layout(height=360, barmode="group", yaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("Stress episodes (cumulative return)")
        episodes = {"Global financial crisis (Nov 2007 - Feb 2009)": ("2007-11", "2009-02"),
                    "Euro crisis (May - Sep 2011)": ("2011-05", "2011-09"),
                    "Covid crash (Feb - Mar 2020)": ("2020-02", "2020-03"),
                    "Inflation shock (Jan - Dec 2022)": ("2022-01", "2022-12")}
        rows = {}
        for name, (a, z) in episodes.items():
            seg = R_all.loc[a:z]
            if len(seg) and f"{seg.index[0]:%Y-%m}" == a:
                rows[name] = (1 + seg).prod() - 1
        if rows:
            st.dataframe(pd.DataFrame(rows).T[[SN, BN, EN, PN]].style.format("{:.1%}"), width="stretch")
            st.caption("Computed over the full backtest, independent of the evaluation-period slider.")

    st.subheader("Rolling beta and alpha against the 60/40")
    win = st.select_slider("Rolling window (months)", [24, 36, 60], value=36)
    rg = S.rolling_greeks(R[SN], R[BN], rf, win)
    if len(rg):
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Beta", "Alpha (annualised)"))
        fig.add_trace(go.Scatter(x=rg.index, y=rg["beta"], line=dict(color=COL[SN]), name="Beta"), 1, 1)
        fig.add_trace(go.Scatter(x=rg.index, y=rg["alpha"], line=dict(color=COL[BN]), name="Alpha"), 1, 2)
        fig.add_hline(y=1, line_dash="dot", row=1, col=1)
        fig.add_hline(y=0, line_dash="dot", row=1, col=2)
        fig.update_yaxes(tickformat=".0%", row=1, col=2)
        fig.update_layout(height=330, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Each point is an OLS regression of the last {win} months of excess returns. A stable beta "
                   "means the strategy's exposure to the benchmark does not drift; alpha moving around zero means "
                   "no persistent out- or under-performance.")
    else:
        st.info("The evaluation period is too short for this window.")

# ================================================================ YOUR INVESTMENT
with tab3:
    st.subheader("What could happen to your money? (Monte Carlo simulation)")
    c = st.columns(4)
    initial = c[0].number_input("Initial investment", 0, 10_000_000, 10_000, step=1_000)
    monthly = c[1].number_input("Monthly contribution", 0, 100_000, 0, step=50)
    years = c[2].slider("Horizon (years)", 1, 30, 10)
    n_sims = c[3].selectbox("Simulations", [1000, 5000, 10000], index=1)
    if initial == 0 and monthly == 0:
        st.info("Enter an initial investment or a monthly contribution.")
    else:
        n_m = years * 12
        sims = S.block_bootstrap(R[[SN, BN]], n_m, n_sims, block=12, seed=42)
        wS = S.simulate_wealth(sims[:, :, 0], initial, monthly)
        wB = S.simulate_wealth(sims[:, :, 1], initial, monthly)
        x = np.arange(n_m + 1) / 12
        q = lambda w, p: np.percentile(w, p, axis=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[q(wS, 95), q(wS, 5)[::-1]], fill="toself",
                                 fillcolor="rgba(31,78,121,0.12)", line=dict(width=0), name="Strategy: 5th-95th pct."))
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[q(wS, 75), q(wS, 25)[::-1]], fill="toself",
                                 fillcolor="rgba(31,78,121,0.28)", line=dict(width=0), name="Strategy: 25th-75th pct."))
        fig.add_trace(go.Scatter(x=x, y=q(wS, 50), line=dict(color=COL[SN], width=2.5), name="Strategy: median"))
        fig.add_trace(go.Scatter(x=x, y=q(wB, 50), line=dict(color=COL[BN], width=2), name="60/40: median"))
        fig.add_trace(go.Scatter(x=x, y=q(wB, 5), line=dict(color=COL[BN], width=1.5, dash="dash"), name="60/40: 5th pct."))
        fig.add_trace(go.Scatter(x=x, y=initial + monthly * np.arange(n_m + 1), line=dict(color="black", width=1, dash="dot"),
                                 name="Amount invested"))
        fig.update_layout(height=430, xaxis_title="Years", yaxis_title="Portfolio value", hovermode="x unified",
                          legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")

        sumS = S.monte_carlo_summary(wS, initial, monthly)
        sumB = S.monte_carlo_summary(wB, initial, monthly)
        tbl = pd.DataFrame({SN: sumS, BN: sumB})
        money = ["Total invested", "Median final value", "5th percentile", "95th percentile"]
        c1, c2 = st.columns([3, 2])
        c1.dataframe(tbl.style.format("{:,.0f}", subset=pd.IndexSlice[money, :])
                     .format("{:.1%}", subset=pd.IndexSlice[[i for i in tbl.index if i not in money], :]),
                     width="stretch")
        c2.metric("Simulations in which the strategy ends above the 60/40",
                  pct((wS[:, -1] > wB[:, -1]).mean()))
        c2.metric("Bad case (5th percentile) improvement vs 60/40",
                  f"{sumS['5th percentile'] - sumB['5th percentile']:+,.0f}")
        st.caption(f"Method: block bootstrap of the historical monthly net returns in the evaluation period "
                   f"({R.index[0]:%b %Y} to {R.index[-1]:%b %Y}). Each simulated path glues together random 12-month "
                   "blocks of real history, drawn on the same months for both portfolios so they face the same "
                   "markets. Contributions are added at each month-end. The simulation assumes the future looks "
                   "like a reshuffled past; it ignores currency effects, taxes and fees, and it is not a forecast.")

# ================================================================ ALLOCATION
with tab4:
    nxt = S.target_weights(data[assets], scheme, lookback).iloc[-1]
    vol_now = data[assets].iloc[-lookback:].std() * np.sqrt(12)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.subheader(f"Allocation for {data.index[-1] + pd.offsets.MonthEnd(1):%B %Y}")
        st.caption(f"Set at the end of {data.index[-1]:%B %Y} with the last {lookback} months of returns.")
        fig = go.Figure(go.Pie(labels=[f"{a}: {S.ASSET_NAMES[a]}" for a in nxt.index], values=nxt.values, hole=0.5,
                               sort=False, textinfo="percent"))
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame({"Weight": nxt, f"Volatility ({lookback}m, annualised)": vol_now})
                     .style.format("{:.1%}"), width="stretch")
    with c2:
        st.subheader("Weights held each month")
        fig = go.Figure()
        for a in weights.columns:
            fig.add_trace(go.Scatter(x=weights.index, y=weights[a], stackgroup="one", name=a,
                                     hovertemplate="%{x|%b %Y}: %{y:.1%}"))
        fig.update_layout(height=420, yaxis_tickformat=".0%", hovermode="x unified",
                          legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, width="stretch")
        to = strat["turnover"].iloc[1:]
        k = st.columns(3)
        k[0].metric("Average monthly turnover", pct(to.mean()))
        k[1].metric("Annual cost drag", pct((strat["gross"] - strat["net"]).mean() * 12, 2))
        k[2].metric("Largest asset weight ever", pct(weights.max().max(), 0))

# ================================================================ METHOD
with tab5:
    st.markdown(f"""
### How the portfolio and this app work
**Data.** Daily prices from the Yahoo Finance API (`yfinance`), adjusted for splits and distributions
(`auto_adjust=True`), sampled at month-end to give monthly total returns from Jan 2005 to Oct 2026. The risk-free
rate is the 13-week T-bill yield (`^IRX`) observed at the previous month-end, divided by 12. Current source:
**{"live API" if source == "live" else "saved snapshot of the same API data"}**.

**Allocation rule.** At each month-end the weight of asset *i* is proportional to 1 / sigma_i, where sigma_i is
the standard deviation of its last *lookback* monthly returns. Weights set at month-end *t* earn the returns of
month *t+1*, so no decision uses future information. Between rebalancing dates the weights drift with returns.

**Costs.** Turnover is the sum of absolute changes from the drifted to the new weights; each unit of turnover
costs the chosen number of basis points. The 60/40 (SPY/AGG) and the 1/N benchmark are rebalanced on the same
schedule and pay the same costs. SPY is buy-and-hold.

**Measures.** Arithmetic annualisation (mean x 12, standard deviation x sqrt 12). Sharpe ratio = annualised mean
excess return / annualised standard deviation of excess returns. Alpha and beta come from an OLS regression of
monthly excess returns on the benchmark's excess returns; alpha is annualised, beta is not. Information ratio =
alpha / sigma(e); the tracking-error form (mean / sd of the return difference, annualised) is also shown.

**Consistency.** All calculations live in `strategy.py`, which is copied verbatim into the notebook. With the
prospectus settings (inverse volatility, 12 months, monthly, 10 bps, all five assets, 2006-2026) the app
reproduces the notebook's tables.
""")
