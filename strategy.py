"""Core calculations for the Inverse-Volatility Multi-Asset portfolio.

This file is the single source of truth: the Jupyter notebook contains an
identical copy of these functions, and the Streamlit app imports them, so the
app with default settings reproduces the notebook's numbers.
"""
import time

import numpy as np
import pandas as pd
import yfinance as yf

ASSETS = ["SPY", "EFA", "IEF", "GLD", "VNQ"]
ASSET_NAMES = {
    "SPY": "US equities (S&P 500)",
    "EFA": "Developed ex-US equities (MSCI EAFE)",
    "IEF": "US Treasuries 7-10y",
    "GLD": "Gold",
    "VNQ": "US real estate (REITs)",
    "AGG": "US aggregate bonds",
}
BENCH_6040 = {"SPY": 0.60, "AGG": 0.40}
RF_TICKER = "^IRX"  # 13-week US T-bill yield, annualised, in percent


def download_prices(tickers, start, end, retries=3):
    """Daily adjusted close prices from Yahoo Finance (yfinance API).

    auto_adjust=True adjusts prices for splits and distributions (dividends),
    so price changes are total returns. Tickers are downloaded one at a time
    with retries, and every ticker must return data.
    """
    out = {}
    for tk in tickers:
        for attempt in range(retries):
            df = yf.download(tk, start=start, end=end, auto_adjust=True,
                             progress=False, threads=False)
            if df is not None and len(df) > 0:
                close = df["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                out[tk] = close
                break
            time.sleep(2)
        else:
            raise RuntimeError(f"No data returned for {tk}")
    prices = pd.DataFrame(out)
    assert prices.notna().any().all(), "a ticker has no data"
    return prices


def monthly_data(prices, assets):
    """Month-end prices -> monthly simple returns; T-bill yield -> monthly rf.

    The risk-free rate earned during month t is the 13-week T-bill yield
    observed at the end of month t-1 (known at the start of the month),
    divided by 12.
    """
    m = prices.resample("ME").last()
    rets = m[assets].pct_change()
    rf = (m[RF_TICKER] / 100.0 / 12.0).shift(1)
    data = rets.join(rf.rename("RF")).dropna()
    return data


def target_weights(rets, scheme="inverse_vol", lookback=12):
    """Target weights decided at each month-end using data up to that date.

    inverse_vol: w_i = (1/sigma_i) / sum_j (1/sigma_j), sigma_i = standard
    deviation of the asset's last `lookback` monthly returns.
    equal: w_i = 1/N.
    """
    if scheme == "inverse_vol":
        inv = 1.0 / rets.rolling(lookback).std()
        w = inv.div(inv.sum(axis=1), axis=0)
    elif scheme == "equal":
        w = pd.DataFrame(1.0 / rets.shape[1], index=rets.index,
                         columns=rets.columns)
        w.iloc[: lookback - 1] = np.nan  # same start date as inverse_vol
    else:
        raise ValueError(scheme)
    return w


def fixed_weights(rets, weights, lookback=12):
    """Constant target weights (benchmark), same start date as the strategy."""
    w = pd.DataFrame([weights] * len(rets), index=rets.index)[list(weights)]
    w.iloc[: lookback - 1] = np.nan
    return w


def backtest(rets, targets, rebalance_every=1, cost_bps=10.0):
    """Monthly backtest with drifting weights and proportional trading costs.

    Weights decided at month-end t (targets.loc[t]) earn the returns of month
    t+1, so every decision uses only information available at the time.
    Between rebalancing dates the weights drift with relative returns.
    Turnover = sum_i |w_new,i - w_drifted,i| (the initial purchase counts as
    turnover of 1). Net return = gross return - cost_bps/10000 * turnover.
    """
    rets = rets[targets.columns]
    valid = targets.dropna().index
    start_i = rets.index.get_loc(valid[0])
    dates = rets.index
    w_drift = pd.Series(0.0, index=targets.columns)
    rows, weights_held = [], []
    for k, i in enumerate(range(start_i, len(dates) - 1)):
        t, t1 = dates[i], dates[i + 1]
        if k % rebalance_every == 0:
            w_new = targets.loc[t]
        else:
            w_new = w_drift
        turnover = (w_new - w_drift).abs().sum()
        r = rets.loc[t1]
        gross = float((w_new * r).sum())
        net = gross - cost_bps / 10000.0 * turnover
        w_drift = w_new * (1 + r) / (1 + gross)
        rows.append((t1, gross, net, turnover))
        weights_held.append(w_new.rename(t1))
    res = pd.DataFrame(rows, columns=["date", "gross", "net", "turnover"])
    res = res.set_index("date")
    return res, pd.DataFrame(weights_held)


def regress(y, x):
    """OLS of y on a constant and x. Returns alpha, beta, residuals, t(alpha)."""
    X = np.column_stack([np.ones(len(x)), np.asarray(x)])
    yv = np.asarray(y)
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    n, k = X.shape
    s2 = resid @ resid / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return coef[0], coef[1], resid, coef[0] / se[0]


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def performance(r, rf, bench=None):
    """Performance measures from monthly returns.

    Annualisation (arithmetic): mean x 12, standard deviation x sqrt(12).
    Sharpe = annualised mean excess return / annualised sd of excess returns.
    Alpha and beta: OLS of the portfolio's monthly excess return on the
    benchmark's monthly excess return; alpha is annualised (x 12), beta is not.
    Information ratio = annualised alpha / annualised residual sd, alpha/sigma(e).
    """
    ex = r - rf
    out = {
        "Annualised average return": r.mean() * 12,
        "Annualised volatility": r.std() * np.sqrt(12),
        "Sharpe ratio": ex.mean() * 12 / (ex.std() * np.sqrt(12)),
        "Compound annual growth rate": (1 + r).prod() ** (12 / len(r)) - 1,
        "Maximum drawdown": max_drawdown(r),
    }
    if bench is not None:
        a, b, e, t = regress(ex, bench - rf)
        sig_e = e.std(ddof=2) * np.sqrt(12)
        out.update({
            "Alpha (annualised)": a * 12,
            "t-stat of alpha": t,
            "Beta": b,
            "Residual volatility": sig_e,
            "Information ratio": a * 12 / sig_e,
        })
    return out


def run_all(data, lookback=12, rebalance_every=1, cost_bps=10.0,
            scheme="inverse_vol", assets=ASSETS):
    """Strategy and 60/40 benchmark, same dates, rebalancing and costs."""
    strat_t = target_weights(data[assets], scheme, lookback)
    s_res, s_w = backtest(data, strat_t, rebalance_every, cost_bps)
    bench_t = fixed_weights(data, BENCH_6040, lookback)
    b_res, _ = backtest(data, bench_t, rebalance_every, cost_bps)
    rf = data["RF"].loc[s_res.index]
    spy = data["SPY"].loc[s_res.index]
    return s_res, s_w, b_res, rf, spy


# ---------------------------------------------------------------------------
# Extensions: 1/N benchmark, rolling regressions, drawdowns, Monte Carlo
# ---------------------------------------------------------------------------

def run_equal_weight(data, lookback=12, rebalance_every=1, cost_bps=10.0,
                     assets=ASSETS):
    """1/N benchmark on the same assets, dates, rebalancing and costs.

    Comparing the strategy with 1/N of the same ETFs isolates the effect of
    the inverse-volatility weighting rule from the effect of the asset choice
    (DeMiguel, Garlappi and Uppal, 2009: 1/N is hard to beat).
    """
    ew_t = target_weights(data[assets], "equal", lookback)
    ew_res, _ = backtest(data, ew_t, rebalance_every, cost_bps)
    return ew_res


def drawdowns(r):
    """Drawdown from the previous peak of cumulative wealth, each month."""
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def rolling_greeks(r, bench, rf, window=36):
    """Rolling OLS alpha (annualised, x 12) and beta of excess returns.

    Same regression as performance(), estimated on a moving window of
    `window` months: beta = cov(ex, ex_b) / var(ex_b),
    alpha = mean(ex) - beta * mean(ex_b).
    """
    ex, exb = r - rf, bench - rf
    beta = ex.rolling(window).cov(exb) / exb.rolling(window).var()
    alpha = ex.rolling(window).mean() - beta * exb.rolling(window).mean()
    return pd.DataFrame({"alpha": alpha * 12, "beta": beta}).dropna()


def tracking_error_ir(r, bench):
    """Information ratio in its tracking-error form (also shown in class):
    annualised mean of (r - r_b) / annualised sd of (r - r_b)."""
    d = r - bench
    sd = d.std()
    if not sd > 1e-12:  # identical series (e.g. strategy = 1/N)
        return np.nan
    return d.mean() * 12 / (sd * np.sqrt(12))


def block_bootstrap(returns, n_months, n_sims=5000, block=12, seed=42):
    """Joint moving-block bootstrap of monthly returns.

    returns: DataFrame of monthly returns (one column per portfolio).
    Each simulated path glues together random blocks of `block` consecutive
    historical months. Blocks keep short-run dependence (volatility
    clustering, crashes that last several months), and all columns are drawn
    from the same months, so the portfolios face the same simulated markets.
    Returns an array of shape (n_sims, n_months, n_columns).
    """
    rng = np.random.default_rng(seed)
    x = returns.to_numpy()
    T = len(x)
    n_blocks = int(np.ceil(n_months / block))
    starts = rng.integers(0, T - block + 1, size=(n_sims, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_sims, -1)[:, :n_months]
    return x[idx]


def simulate_wealth(sim_returns, initial=10000.0, monthly=0.0):
    """Wealth paths: W_t = W_(t-1) * (1 + r_t) + contribution at month-end.

    sim_returns: array (n_sims, n_months) of monthly returns.
    Returns an array (n_sims, n_months + 1) starting at `initial`.
    """
    n_sims, n_months = sim_returns.shape
    w = np.empty((n_sims, n_months + 1))
    w[:, 0] = initial
    for t in range(n_months):
        w[:, t + 1] = w[:, t] * (1 + sim_returns[:, t]) + monthly
    return w


def monte_carlo_summary(wealth, initial, monthly):
    """Outcome statistics for a set of simulated wealth paths."""
    n_months = wealth.shape[1] - 1
    invested = initial + monthly * n_months
    end = wealth[:, -1]
    peak = np.maximum.accumulate(wealth, axis=1)
    worst_dd = (wealth / peak - 1).min(axis=1)
    return {
        "Total invested": invested,
        "Median final value": float(np.median(end)),
        "5th percentile": float(np.percentile(end, 5)),
        "95th percentile": float(np.percentile(end, 95)),
        "Probability of ending below amount invested": float((end < invested).mean()),
        "Probability of a fall of 20% or more on the way": float((worst_dd <= -0.20).mean()),
    }


def load_snapshot(path):
    """Monthly data saved from monthly_data() (fallback if the API fails)."""
    return pd.read_csv(path, index_col=0, parse_dates=True)
