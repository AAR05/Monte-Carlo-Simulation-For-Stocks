"""Does a model fitted to option prices on one day still price options days or weeks later?

Needs a free Alpaca account, with APCA_API_KEY_ID and APCA_API_SECRET_KEY set in the environment.
Only reads market data.   python option_history.py --ticker AAPL
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import pandas as pd
import requests

import heston_options
import MonCarReg as mc

DATA = "https://data.alpaca.markets"
CONTRACTS = "https://paper-api.alpaca.markets/v2/options/contracts"
HORIZONS = (1, 5, 20)  # trading days
MIN_QUOTES = 30


def download(url: str, key: str, **query) -> list:
    """Every page of a request, waiting whenever the free plan's 200 calls a minute run out."""
    headers = {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
               "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}
    pages, waits = [], 0
    while True:
        response = requests.get(url, headers=headers, params=query, timeout=30)
        if response.status_code == 429 and waits < 30:
            waits += 1
            time.sleep(5)
            continue
        response.raise_for_status()
        body = response.json()
        pages.append(body.get(key) or {})
        if not body.get("next_page_token"):
            return pages
        query["page_token"] = body["next_page_token"]


def monthly_expiries(expiries: pd.DatetimeIndex) -> List[pd.Timestamp]:
    """Third Fridays, or the Thursday before when that Friday is a holiday."""
    chosen = []
    for month in expiries.to_period("M").unique():
        friday = pd.date_range(month.start_time, periods=21, freq="D")
        friday = friday[friday.day_of_week == 4][2]
        chosen += [day for day in (friday, friday - pd.Timedelta(days=1)) if day in expiries][:1]
    return chosen


def list_contracts(ticker: str, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    rows = [contract for status in ("inactive", "active")
            for page in download(CONTRACTS, "option_contracts", underlying_symbols=ticker, status=status, limit=10000,
                                 expiration_date_gte=str(first.date()), expiration_date_lte=str(last.date()))
            for contract in page]
    if not rows:
        raise ValueError(f"No listed options found for {ticker}")
    contracts = pd.DataFrame(rows)[["symbol", "expiration_date", "strike_price", "type"]]
    contracts.columns = ["symbol", "expiry", "strike", "side"]
    contracts["expiry"] = pd.to_datetime(contracts["expiry"])
    contracts["strike"] = contracts["strike"].astype(float)
    monthly = monthly_expiries(pd.DatetimeIndex(contracts["expiry"].unique()))
    return contracts[contracts["expiry"].isin(monthly)].drop_duplicates("symbol")


def load_day(ticker: str, day: pd.Timestamp, contracts: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Option quotes for one past day, from trades in the last hour."""
    start = pd.Timestamp(f"{day.date()} 15:00", tz="America/New_York")
    window = dict(timeframe="15Min", start=start.isoformat(), limit=10000,
                  end=(start + pd.Timedelta(minutes=59)).isoformat())
    stock = download(f"{DATA}/v2/stocks/{ticker}/bars", "bars", feed="iex", adjustment="raw", **window)
    stock = {bar["t"]: bar["vw"] for page in stock for bar in page}
    if not stock:  # early close
        return pd.DataFrame()
    spot = list(stock.values())[-1]
    step = next((s for s in (1.0, 2.5, 5.0, 10.0) if s >= 0.01 * spot), 25.0)
    m, days = contracts["strike"] / spot, (contracts["expiry"] - day).dt.days
    out_of_the_money = np.where(contracts["side"] == "call", m > 0.97, m < 1.03)
    wanted = contracts[days.between(20, 365) & m.between(0.75, 1.3) & out_of_the_money
                       & (contracts["strike"] % step == 0)].set_index("symbol")
    trades = [{"symbol": symbol, "stock": stock.get(bar["t"]), "price": bar["vw"]}
              for i in range(0, len(wanted), 100)
              for page in download(f"{DATA}/v1beta1/options/bars", "bars",
                                   symbols=",".join(wanted.index[i:i + 100]), **window)
              for symbol, bars in page.items() for bar in bars]
    if not trades:
        return pd.DataFrame()
    trades = pd.DataFrame(trades).join(wanted, on="symbol").dropna()
    trades["years"] = (trades["expiry"] - day).dt.days / 365.0
    return quotes_from_trades(trades, rate)


def quotes_from_trades(trades: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Implied volatility of each contract's last trade, against the stock price at that same time."""
    result = []
    for years, group in trades.groupby("years"):
        discount = np.exp(-rate * years)
        pairs = group.pivot_table(index=["stock", "strike"], columns="side", values="price", aggfunc="last")
        if not {"call", "put"} <= set(pairs):
            continue
        pairs = pairs.dropna().reset_index()
        if pairs.empty:
            continue
        # Put-call parity gives forward / stock, which covers interest and dividends.
        carry = ((pairs["strike"] + (pairs["call"] - pairs["put"]) / discount) / pairs["stock"]).median()
        group = group.groupby("symbol", sort=False).tail(1)
        forward = group["stock"] * carry
        m, price = group["strike"] / forward, group["price"] / (discount * forward)
        is_call = group["side"] == "call"
        quotes = pd.DataFrame({"years": years, "strike": group["strike"], "m": m,
                               "call": price.where(is_call, price + 1.0 - m)})
        result.append(quotes[(is_call == (m >= 1.0)) & (group["price"] >= 0.10)])
    if not result:
        return pd.DataFrame()
    quotes = pd.concat(result, ignore_index=True)
    quotes["vol"] = heston_options.implied_vol(*(quotes[c].to_numpy() for c in ("call", "m", "years")))
    return quotes[quotes["vol"].between(0.02, 3.0)].reset_index(drop=True)


def curve_terms(quotes: pd.DataFrame) -> np.ndarray:
    root = np.sqrt(quotes["years"].to_numpy())
    k = np.log(quotes["m"].to_numpy()) / root
    return np.column_stack([np.ones_like(k), k, k**2, root, k * root])


def score(origin: pd.DataFrame, later: Dict[int, pd.DataFrame], returns: np.ndarray) -> List[dict]:
    """Root-mean-square volatility error of every method on each later day, using only the origin day."""
    fitted = heston_options.fit_heston(origin)
    curve = np.linalg.lstsq(curve_terms(origin), origin["vol"].to_numpy(), rcond=None)[0]
    garch = {}
    rows = []
    for horizon, quotes in later.items():
        for years in set(quotes["years"]) - set(garch):
            garch[years] = mc.garch_volatility(returns, round(years * 252))
        # Heston's own forecast: variance drifts back to its long-run level.
        v0 = fitted["theta"] + (fitted["v0"] - fitted["theta"]) * np.exp(-fitted["kappa"] * horizon / 252)
        methods = {
            "Historical volatility": returns.std(ddof=1) * np.sqrt(252),
            "GARCH": quotes["years"].map(garch),
            "Average implied volatility": origin["vol"].mean(),
            "Implied volatility curve": curve_terms(quotes) @ curve,
            "Heston, option prices": heston_options.heston_vols(quotes, {**fitted, "v0": v0}),
        }
        rows += [{"horizon": horizon, "method": name, "error": np.sqrt(np.mean((vol - quotes["vol"])**2)) * 100}
                 for name, vol in methods.items()]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", default="AAPL")
    ticker = parser.parse_args().ticker.upper()
    if not (os.environ.get("APCA_API_KEY_ID") and os.environ.get("APCA_API_SECRET_KEY")):
        parser.error("set APCA_API_KEY_ID and APCA_API_SECRET_KEY first (free at alpaca.markets)")

    close = mc.fetch_stock_data(ticker, "10y")["Close"].dropna()
    rates = mc.fetch_stock_data("^IRX", "5y")["Close"].reindex(close.index, method="ffill") / 100
    first = close.index.searchsorted(pd.Timestamp("2024-02-05"))  # Alpaca's option history starts here
    origins = range(first, len(close) - max(HORIZONS), max(HORIZONS))
    needed = sorted({i + h for i in origins for h in (0, *HORIZONS)})
    contracts = list_contracts(ticker, close.index[first], close.index[-1] + pd.Timedelta(days=365))
    print(f"Downloading {len(needed)} past days of {ticker} options; this takes a few minutes")
    with ThreadPoolExecutor(4) as pool:
        days = dict(zip(needed, pool.map(
            lambda i: load_day(ticker, close.index[i], contracts, rates.iloc[i]), needed)))

    days = {i: quotes for i, quotes in days.items() if len(quotes) >= MIN_QUOTES}
    rows = []
    for i in origins:
        later = {h: days[i + h] for h in (0, *HORIZONS) if i + h in days}
        if i in days:
            returns = np.diff(np.log(close.iloc[max(0, i - 1260):i + 1].to_numpy()))
            rows += [{"origin": close.index[i], **row} for row in score(days[i], later, returns)]
    if not rows:
        raise SystemExit(f"Too few {ticker} options trade in the last hour of the day to run this test")
    results = pd.DataFrame(rows)
    print(f"\n{ticker}: {results['origin'].nunique()} start dates, {results['origin'].min():%b %Y} to "
          f"{results['origin'].max():%b %Y}, about {np.median([len(q) for q in days.values()]):.0f} options a day")
    print("Average gap to market implied volatility, in points, by trading days after the fit")
    print("(day 0 is the day each method was fitted on)")
    table = results.pivot_table(index="method", columns="horizon", values="error", sort=False).sort_index(axis=1)
    print(table.round(2).to_string())
    errors = results.pivot(index=["origin", "horizon"], columns="method", values="error")
    difference = (errors["Heston, option prices"] - errors["Implied volatility curve"]).groupby("horizon")
    print("\nHeston minus the curve (negative favours Heston), +/- 2 standard errors:")
    for horizon, gap in difference:
        print(f"   {horizon:>2} days: {gap.mean():+.2f} +/- {2 * gap.sem():.2f}, "
              f"Heston closer on {(gap < 0).mean():.0%} of dates")


if __name__ == "__main__":
    main()
