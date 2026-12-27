"""Pathcast web page: type a ticker, see the range of prices it could reach.   streamlit run app.py"""
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mc_engine
import MonCarReg as mc

HORIZONS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252}
EQUITY_PREMIUM = 0.045
PATHS = 20_000


@st.cache_data(ttl=3600, max_entries=200, show_spinner="Simulating 20,000 possible futures...")
def forecast(ticker: str, steps: int) -> pd.DataFrame:
    """Six months of past prices, then the forecast range for each trading day ahead."""
    data = mc.fetch_stock_data(ticker)
    prices = data["Close"].dropna()
    if len(prices) < 252:
        raise ValueError("less than a year of prices")
    # shortcut: every non-Indian stock uses US rates and SPY, add a row per market when that matters
    if ticker.endswith((".NS", ".BO")):
        market, rate = "^NSEI", 0.065
    else:
        market, rate = "SPY", float(mc.fetch_stock_data("^IRX", "5d")["Close"].iloc[-1]) / 100
    premium = mc.market_beta(data, mc.fetch_stock_data(market)) * EQUITY_PREMIUM
    paths = mc.simulate("gbm", "rust" if mc_engine.load() else "numpy", mc.calibrate("gbm", data, steps),
                        float(prices.iloc[-1]), rate + premium, steps / 252, PATHS, seed=42)
    _, low, middle, high = mc_engine.path_bands(paths)
    ahead = pd.DataFrame({"low": low, "middle": middle, "high": high},
                         index=pd.bdate_range(prices.index[-1], periods=steps + 1))
    return pd.concat([prices.iloc[-126:].to_frame("price"), ahead]).rename_axis("date").reset_index()


def chart(table: pd.DataFrame) -> alt.LayerChart:
    date = alt.X("date:T", title=None)
    number = dict(type="quantitative", format=",.2f")
    past, ahead = table.dropna(subset="price"), table.dropna(subset="middle")
    price = alt.Y("price:Q", title="Price", scale=alt.Scale(zero=False))
    tips = [alt.Tooltip("date:T", title="Date")]
    return alt.layer(
        alt.Chart(ahead).mark_area(color="#2a78d6", opacity=0.2).encode(
            date, alt.Y("low:Q", title="Price", scale=alt.Scale(zero=False)), alt.Y2("high:Q")),
        alt.Chart(past).mark_line(color="#808080").encode(
            date, price, tooltip=tips + [alt.Tooltip("price", title="Price", **number)]),
        alt.Chart(ahead).mark_line(color="#2a78d6", strokeDash=[6, 4]).encode(
            date, alt.Y("middle:Q"), tooltip=tips + [
                alt.Tooltip("high", title="High", **number), alt.Tooltip("middle", title="Middle", **number),
                alt.Tooltip("low", title="Low", **number)]),
    ).properties(height=420)


st.set_page_config(page_title="Pathcast", page_icon=":material/show_chart:")
st.title("Pathcast")
st.write("See the range of prices a stock could reach, from 20,000 simulated futures.")
with st.form("inputs"):
    left, right = st.columns(2)
    ticker = left.text_input("Stock ticker", "AAPL", max_chars=15,
                             help="As on Yahoo Finance. Indian stocks end in .NS, such as RELIANCE.NS").strip().upper()
    horizon = right.selectbox("How far ahead", list(HORIZONS), index=1)
    st.form_submit_button("Show forecast", type="primary")

if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=&-]*", ticker):
    st.error("Enter a ticker such as AAPL or RELIANCE.NS.")
    st.stop()
try:
    table = forecast(ticker, HORIZONS[horizon])
except Exception:  # Yahoo raises many kinds of error; the log has the details
    mc.logging.exception("Forecast failed")
    st.error(f"Could not make a forecast for {ticker}. Check the ticker; it needs at least a year of "
             "prices. If it is right, Yahoo Finance may be busy, so try again in a few minutes.")
    st.stop()

now, end = table["price"].dropna().iloc[-1], table.iloc[-1]
st.subheader(f"{ticker} in {horizon}")
st.write(f"**9 times out of 10, the model expects a price between {end['low']:,.2f} and {end['high']:,.2f}.**")
for column, name, value in zip(st.columns(4), ("Last close", "Low", "Middle", "High"),
                               (now, end["low"], end["middle"], end["high"])):
    column.metric(name, f"{value:,.2f}", None if name == "Last close" else f"{value / now - 1:+.1%}",
                  delta_color="off")
st.altair_chart(chart(table), width="stretch")
st.caption("Grey: past prices. Dashed blue: the middle forecast. Shaded: the range that holds 90% of simulated prices. "
           "Prices are in the stock's own currency.")
with st.expander("How far to trust this"):
    st.markdown(
        "- **It gives a range, not a prediction.** The middle line is mostly an assumption about long-run "
        "stock returns, not a view on this company.\n"
        "- **Track record:** on 12 large US stocks since 2013, one-month ranges held the real price 90.2% of the "
        "time over 2,004 forecasts. Other stocks and longer horizons may do worse.\n"
        "- **It does not know the news.** Results, takeovers and crashes can push prices outside the range.\n"
        "- **Not financial advice.** Prices come from Yahoo Finance and may be delayed.\n\n"
        "[Code and method](https://github.com/AAR05/pathcast)")
