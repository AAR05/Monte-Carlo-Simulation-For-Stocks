import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf


# ============================================================
# 1. DATA PIPELINE
# ============================================================

def get_stock_data(ticker, period="5y"):
    """
    Download historical stock data.
    """

    stock = yf.Ticker(ticker)

    data = stock.history(period=period, auto_adjust=True)

    if data.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    return data


# ============================================================
# 2. PARAMETER ESTIMATION
# ============================================================

def estimate_parameters(data, days=252):
    """
    Calculate:
        s0    = latest stock price
        mu    = annualized historical return
        sigma = annualized volatility
    """

    prices = data["Close"]

    # Current/latest price
    s0 = prices.iloc[-1]

    # Log returns
    log_returns = np.log(prices / prices.shift(1)).dropna()

    # Annualized volatility
    sigma = log_returns.std() * np.sqrt(days)

    # Annualized mean return
    mu = log_returns.mean() * days

    return s0, mu, sigma


# ============================================================
# 3. MONTE CARLO ENGINE
# ============================================================

def sim_paths(s0, mu, sigma, yrs, n, days=252):

    t_steps = int(yrs * days)
    dt = 1 / days

    drift = (mu - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)

    paths = np.zeros((n, t_steps + 1))
    paths[:, 0] = s0

    rng = np.random.default_rng()

    shock = rng.normal(size=(n, t_steps))

    for t in range(1, t_steps + 1):
        paths[:, t] = (
            paths[:, t - 1]
            * np.exp(drift + vol * shock[:, t - 1])
        )

    return paths


# ============================================================
# 4. VISUALIZATION
# ============================================================

def plot_paths(paths, ticker, days=252):

    t_steps = paths.shape[1] - 1
    x = np.arange(t_steps + 1)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.set_xlim(0, t_steps)

    ax.set_ylim(
        np.min(paths) * 0.9,
        np.max(paths) * 1.1
    )

    ax.set_title(
        f"{ticker} Monte Carlo Stock Price Simulation "
        f"({len(paths)} Paths)"
    )

    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Price")

    ax.grid(True, alpha=0.3)

    # Simulated paths
    ax.plot(
        x,
        paths.T,
        alpha=0.15,
        lw=1
    )

    # Mean
    avg = np.mean(paths, axis=0)

    # Standard deviation
    std = np.std(paths, axis=0)

    # Mean ± 2 standard deviations
    ax.fill_between(
        x,
        avg - 2 * std,
        avg + 2 * std,
        alpha=0.15,
        label="Mean ± 2σ"
    )

    # Median
    ax.plot(
        x,
        np.median(paths, axis=0),
        "r--",
        lw=2,
        label="Median"
    )

    ax.legend()

    plt.show()


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

if __name__ == "__main__":

    print("\n--- Monte Carlo Stock Simulator ---\n")

    ticker = input("Enter stock ticker: ").upper()

    yrs = float(
        input("Simulation horizon (years): ")
    )

    n = int(
        input("Number of simulations: ")
    )

    print("\nDownloading market data...")

    data = get_stock_data(
        ticker,
        period="5y"
    )

    s0, mu, sigma = estimate_parameters(data)

    print("\n--- Model Parameters ---")

    print(f"Stock:              {ticker}")
    print(f"Current price:      ${s0:.2f}")
    print(f"Historical return:  {mu:.2%}")
    print(f"Historical volatility: {sigma:.2%}")

    print("\nRunning Monte Carlo simulation...")

    paths = sim_paths(
        s0=s0,
        mu=mu,
        sigma=sigma,
        yrs=yrs,
        n=n
    )

    print("Simulation complete.")

    plot_paths(
        paths,
        ticker
    )