"""Market option quotes, exact Heston prices, and a Heston fit to those quotes.

Prices are normalised: calls divided by discount factor and forward, strikes divided by forward.
"""
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import least_squares
from scipy.stats import norm

NSE_INDICES = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY"}
NAMES = ("v0", "kappa", "theta", "sigma_v", "rho")
NODES, WEIGHTS = np.polynomial.legendre.leggauss(256)
U, WEIGHTS = 100.0 * (NODES + 1.0), 100.0 * WEIGHTS  # integrate over 0..200


def black_call(m: np.ndarray, years: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    spread = sigma * np.sqrt(years)
    d1 = -np.log(m) / spread + 0.5 * spread
    return norm.cdf(d1) - m * norm.cdf(d1 - spread)


def implied_vol(call: np.ndarray, m: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Black-Scholes volatility by bisection between 0.1% and 500%."""
    low, high = np.full(len(call), 1e-3), np.full(len(call), 5.0)
    for _ in range(50):
        middle = 0.5 * (low + high)
        below = black_call(m, years, middle) < call
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return 0.5 * (low + high)


def heston_call(m: np.ndarray, years: float, v0: float, kappa: float, theta: float,
                sigma_v: float, rho: float) -> np.ndarray:
    """Exact call price for one expiry (Lewis integral, 'little trap' characteristic function)."""
    xi = kappa - rho * sigma_v * 1j * (U - 0.5j)
    d = np.sqrt(xi**2 + sigma_v**2 * (U**2 + 0.25))
    g = (xi - d) / (xi + d)
    decay = np.exp(-d * years)
    log_phi = (
        kappa * theta / sigma_v**2 * ((xi - d) * years - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
        + v0 / sigma_v**2 * (xi - d) * (1.0 - decay) / (1.0 - g * decay)
    )
    waves = np.exp(-1j * np.outer(np.log(m), U) + log_phi).real
    return 1.0 - np.sqrt(m) / np.pi * (waves @ (WEIGHTS / (U**2 + 0.25)))


def heston_vols(quotes: pd.DataFrame, parameters: Dict[str, float]) -> np.ndarray:
    """Implied volatility of the Heston price for every quote."""
    calls = quotes.groupby("years")["m"].transform(
        lambda m: heston_call(m.to_numpy(), m.name, **parameters)).to_numpy()
    return implied_vol(calls, quotes["m"].to_numpy(), quotes["years"].to_numpy())


def fetch_quotes(ticker: str, spot: float, quote_date: pd.Timestamp, risk_free_rate: float) -> pd.DataFrame:
    """Usable out-of-the-money quotes expiring in 20 days to 18 months, with implied volatility."""
    source = yf.Ticker(ticker)
    expiries = [e for e in source.options if 20 <= (pd.Timestamp(e) - quote_date).days <= 550]
    if not expiries:
        hint = "; for Indian stocks use --options with an NSE file, see the README" if ticker.endswith(".NS") else ""
        raise ValueError(f"No listed options found for {ticker}{hint}")

    def load(expiry: str) -> pd.DataFrame:
        chain = source.option_chain(expiry)
        sides = [side.set_index("strike")[["bid", "ask"]] for side in (chain.calls, chain.puts)]
        frame = sides[0].join(sides[1], how="outer", lsuffix="_call", rsuffix="_put")
        frame["years"] = (pd.Timestamp(expiry) - quote_date).days / 365.0
        return frame.reset_index()

    with ThreadPoolExecutor(4) as pool:
        return prepare_quotes(list(pool.map(load, expiries)), spot, risk_free_rate)


def read_nse_file(path: str, ticker: str, risk_free_rate: float) -> Tuple[pd.DataFrame, pd.Timestamp]:
    """Quotes and trading day from an NSE "F&O UDiFF Common Bhavcopy Final" file, zipped or not."""
    symbol = NSE_INDICES.get(ticker, ticker.removesuffix(".NS"))
    table = pd.read_csv(path)
    table = table[(table["TckrSymb"] == symbol) & table["OptnTp"].isin(["CE", "PE"])]
    if table.empty:
        raise ValueError(f"No {symbol} options in {path}")
    day = pd.Timestamp(table["TradDt"].iloc[0])
    # The file has closing prices but no bid and ask, so rarely traded contracts are dropped instead.
    table = table[table["TtlNbOfTxsExctd"] >= 10]
    chains = []
    for expiry, rows in table.groupby("XpryDt"):
        days = (pd.Timestamp(expiry) - day).days
        prices = rows.pivot(index="StrkPric", columns="OptnTp", values="ClsPric").reindex(columns=["CE", "PE"])
        if 20 <= days <= 550:
            chains.append(pd.DataFrame({
                "strike": prices.index, "years": days / 365.0,
                "bid_call": prices["CE"].array, "ask_call": prices["CE"].array,
                "bid_put": prices["PE"].array, "ask_put": prices["PE"].array}))
    return prepare_quotes(chains, float(table["UndrlygPric"].iloc[0]) if chains else 0.0, risk_free_rate), day


def prepare_quotes(chains: list, spot: float, risk_free_rate: float) -> pd.DataFrame:
    result = []
    for chain in chains:
        discount = np.exp(-risk_free_rate * chain["years"].iloc[0])
        for side in ("call", "put"):
            bid, ask = chain[f"bid_{side}"], chain[f"ask_{side}"]
            middle = 0.5 * (bid + ask)
            chain[side] = middle.where((bid > 0.05) & (ask >= bid) & (ask - bid <= 0.25 * middle))
        # Put-call parity near the money gives the forward, so dividends need no estimate.
        # shortcut: ignores early exercise, which is small out of the money; matters for long, high-rate puts.
        near = chain[(chain["strike"] / spot - 1.0).abs() < 0.05]
        forward = float((near["strike"] + (near["call"] - near["put"]) / discount).median())
        if not np.isfinite(forward):
            continue
        m = chain["strike"] / forward
        price = (chain["put"] / (discount * forward) + 1.0 - m).where(m < 1.0, chain["call"] / (discount * forward))
        quotes = pd.DataFrame({"years": chain["years"], "strike": chain["strike"], "m": m, "call": price})
        result.append(quotes[m.between(0.7, 1.4)].dropna())
    if not result:
        raise ValueError("No usable option quotes to work with")
    quotes = pd.concat(result, ignore_index=True)
    quotes["vol"] = implied_vol(quotes["call"].to_numpy(), quotes["m"].to_numpy(), quotes["years"].to_numpy())
    return quotes


def fit_heston(quotes: pd.DataFrame) -> Dict[str, float]:
    """Least-squares fit, with price errors divided by vega so they are volatility errors."""
    m, years, vol = (quotes[name].to_numpy() for name in ("m", "years", "vol"))
    spread = vol * np.sqrt(years)
    vega = np.maximum(np.sqrt(years) * norm.pdf(-np.log(m) / spread + 0.5 * spread), 1e-3)
    expiries = [(t, np.flatnonzero(years == t)) for t in np.unique(years)]

    def errors(x: np.ndarray) -> np.ndarray:
        model = np.empty(len(m))
        for t, rows in expiries:
            model[rows] = heston_call(m[rows], t, *x)
        return (model - quotes["call"].to_numpy()) / vega

    level = float(np.median(vol))**2
    fit = least_squares(errors, x0=[level, 2.0, level, 0.6, -0.6], x_scale=[0.1, 2.0, 0.1, 1.0, 0.5],
                        bounds=([1e-4, 0.05, 1e-4, 0.05, -0.99], [2.0, 15.0, 2.0, 5.0, 0.99]))
    return dict(zip(NAMES, map(float, fit.x)))
