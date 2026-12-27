"""
Monte Carlo Stock Price Simulator with Advanced Features
- Heston Stochastic Volatility
- Empirical Volatility Bands
- Merton Jump Diffusion
- Backtesting Integration (vectorbt)
- Multithreaded Rust engine (src/lib.rs), with NumPy and JAX backends
Dependencies: numpy, pandas, matplotlib, yfinance, scipy, statsmodels; optional: cargo, jax, vectorbt
"""
import argparse
import logging
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
import yfinance as yf
from scipy import stats
from scipy.optimize import least_squares, minimize
from scipy.signal import lfilter
from typing import Dict, Tuple, Optional

import heston_options
import mc_engine

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ──────────────────────────────────────────────────────────────
# 1. DATA PIPELINE
# ──────────────────────────────────────────────────────────────
def fetch_stock_data(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Download historical stock data."""
    try:
        ticker_obj = yf.Ticker(ticker)
        data = ticker_obj.history(period=period, auto_adjust=True)
        if data.empty:
            raise ValueError(f"No data found for ticker: {ticker}")
        # Plain dates, so tickers from exchanges in different time zones line up.
        data.index = data.index.tz_localize(None).normalize()
        logging.info(f"Downloaded {len(data)} trading days for {ticker}")
        return data
    except Exception as e:
        logging.error(f"Failed to fetch data for {ticker}: {e}")
        raise

# ──────────────────────────────────────────────────────────────
# 2. PARAMETER ESTIMATION + REGRESSION
# ──────────────────────────────────────────────────────────────
def estimate_parameters(data: pd.DataFrame, trading_days: int = 252,
                        risk_free_rate: float = 0.05, dividend_yield: float = 0.0) -> Dict:
    """
    Calculate:
        - Historical parameters (μ, σ)
        - Risk-neutral drift
        - Linear regression of log returns over time
    """
    prices = data["Close"].dropna()
    if len(prices) < 3:
        raise ValueError("At least three closing prices are required")
    s0 = float(prices.iloc[-1])
    log_returns = np.log(prices / prices.shift(1)).dropna()
    if log_returns.empty:
        raise ValueError("No valid daily returns are available")
    sigma_hist = float(log_returns.std(ddof=1) * np.sqrt(trading_days))
    # The simulators subtract sigma^2/2 themselves, so add it back to the mean log return.
    mu_hist = float(log_returns.mean() * trading_days + 0.5 * sigma_hist**2)
    time_index = np.arange(len(log_returns))
    slope, intercept, r_value, p_value, std_err = stats.linregress(time_index, log_returns)
    return {
        "s0": s0,
        "mu_hist": mu_hist,
        "sigma_hist": sigma_hist,
        "mu_rn": risk_free_rate - dividend_yield,
        "reg_slope": slope,
        "reg_intercept": intercept,
        "reg_r_squared": r_value**2,
        "reg_p_value": p_value,
        "reg_std_err": std_err,
    }
def market_beta(data: pd.DataFrame, market: pd.DataFrame) -> float:
    """Slope of the asset's daily log returns on the market's; 1.0 without enough overlap."""
    prices = pd.concat([data["Close"], market["Close"]], axis=1, join="inner").dropna()
    if len(prices) > 60:
        covariance = np.cov(np.diff(np.log(prices.to_numpy()), axis=0), rowvar=False)
        return float(covariance[0, 1] / covariance[1, 1])
    logging.warning("Not enough overlapping market data; assuming a beta of 1")
    return 1.0

def garch_volatility(returns: np.ndarray, steps: int, trading_days: int = 252) -> float:
    """Annual volatility expected on average over the next `steps` days, from a GARCH(1,1) fit.

    The long-run variance is fixed at the sample variance, so only the persistence and the
    weight of the latest return are fitted.
    """
    long_run = returns.var()
    squared = (returns - returns.mean())**2 / long_run

    def variances(parameters: np.ndarray) -> np.ndarray:
        persistence, share = parameters
        alpha, beta = persistence * share, persistence * (1.0 - share)
        # h[t+1] = (1 - persistence) + alpha * squared[t] + beta * h[t], starting at h[0] = 1
        shocks = (1.0 - persistence) + alpha * squared
        return np.concatenate([[1.0], lfilter([1.0], [1.0, -beta], shocks, zi=[beta])[0]])

    def negative_log_likelihood(parameters: np.ndarray) -> float:
        h = variances(parameters)[:-1]
        return float(np.mean(np.log(h) + squared / h))

    fit = minimize(negative_log_likelihood, x0=[0.97, 0.08], bounds=[(0.0, 0.999), (0.0, 1.0)])
    persistence, tomorrow = fit.x[0], variances(fit.x)[-1]
    average = 1.0 + (tomorrow - 1.0) * (1.0 - persistence**steps) / (steps * (1.0 - persistence))
    return float(np.sqrt(average * long_run * trading_days))

# ──────────────────────────────────────────────────────────────
# 3. MODEL SIMULATORS (Heston, Jump, GBM)
# ──────────────────────────────────────────────────────────────
def simulate_paths_gbm(s0: float, mu: float, sigma: float, years: float,
                       n_paths: int, trading_days: int = 252,
                       seed: Optional[int] = None) -> np.ndarray:
    """Simulate geometric Brownian motion, including the initial price."""
    steps = max(1, round(years * trading_days))
    dt = 1.0 / trading_days
    rng = np.random.default_rng(seed)
    increments = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.normal(
        size=(n_paths, steps)
    )
    return s0 * np.exp(np.column_stack([np.zeros(n_paths), np.cumsum(increments, axis=1)]))
def calibrate_heston(data: pd.DataFrame, trading_days: int = 252) -> Dict[str, float]:
    """Fit Heston variance parameters to a rolling historical variance proxy."""
    returns = np.log(data["Close"] / data["Close"].shift(1)).dropna()
    if len(returns) < 30:
        raise ValueError("Heston calibration requires at least 30 daily returns")
    variance = (returns.rolling(21).var() * trading_days).dropna().to_numpy()
    current = np.maximum(variance[:-1], 1e-8)
    following = np.maximum(variance[1:], 1e-8)
    dt = 1.0 / trading_days

    def residual(parameters: np.ndarray) -> np.ndarray:
        kappa, theta = parameters
        expected = current + kappa * (theta - current) * dt
        return (following - expected) / np.sqrt(current * dt)

    initial_theta = max(float(np.median(variance)), 1e-4)
    fit = least_squares(
        residual,
        x0=np.array([2.0, initial_theta]),
        bounds=([0.05, 1e-6], [20.0, 5.0]),
        loss="soft_l1",
    )
    kappa, theta = fit.x
    variance_residuals = following - current - kappa * (theta - current) * dt
    sigma_v = float(np.sqrt(np.mean(variance_residuals**2 / (current * dt))))
    variance_changes = np.diff(variance)
    return_shocks = returns.iloc[-len(variance):].to_numpy()[1:]
    rho = float(np.corrcoef(return_shocks, variance_changes)[0, 1])
    if not np.isfinite(rho):
        rho = -0.5
    return {
        "v0": float(variance[-1]),
        "kappa": float(kappa),
        "theta": float(theta),
        "sigma_v": float(sigma_v),
        "rho": float(np.clip(rho, -0.99, 0.99)),
        "calibration_cost": float(fit.cost),
    }

def fit_jumps(data: pd.DataFrame, trading_days: int = 252) -> Dict[str, float]:
    """Split daily returns into diffusion and jumps with an iterated 3-sigma cut."""
    returns = np.log(data["Close"] / data["Close"].shift(1)).dropna().to_numpy()
    normal = np.ones(len(returns), dtype=bool)
    for _ in range(20):
        center, spread = returns[normal].mean(), returns[normal].std(ddof=1)
        updated = np.abs(returns - center) <= 3.0 * spread
        if np.array_equal(updated, normal):
            break
        normal = updated
    daily_variance = float(returns[normal].var(ddof=1))
    jumps = returns[~normal]
    fitted = {"sigma": float(np.sqrt(daily_variance * trading_days)),
              "lambda_jumps": 0.0, "mu_jump": 0.0, "sigma_jump": 0.0}
    if len(jumps) >= 2:
        fitted.update(
            lambda_jumps=len(jumps) * trading_days / len(returns),
            mu_jump=float(jumps.mean()),
            # A jump day also carries ordinary diffusion, so take that part out.
            sigma_jump=float(np.sqrt(max(jumps.var(ddof=1) - daily_variance, 0.0))),
        )
    return fitted

def choose_model() -> str:
    """Show supported simulation models and collect an interactive selection."""
    choices = {"1": "gbm", "2": "heston", "3": "jumps"}
    print("\nChoose a simulation model:")
    print("  1. GBM (constant volatility)")
    print("  2. Heston (calibrated stochastic volatility)")
    print("  3. Merton jump diffusion")
    while True:
        selection = input("Model [1-3]: ").strip().lower()
        if selection in choices:
            return choices[selection]
        if selection in choices.values():
            return selection
        print("Choose 1, 2, 3, gbm, heston, or jumps.")

def simulate_heston(s0: float, v0: float, kappa: float, theta: float,
                    sigma_v: float, rho: float, mu: float,
                    years: float, n_paths: int, trading_days: int = 252,
                    seed: Optional[int] = None) -> np.ndarray:
    """Simulate Heston paths using full-truncation Euler variance steps."""
    steps = max(1, round(years * trading_days))
    dt = 1.0 / trading_days
    rho = float(np.clip(rho, -0.999, 0.999))
    rng = np.random.default_rng(seed)
    prices = np.full(n_paths, s0, dtype=float)
    variance = np.full(n_paths, max(v0, 1e-8), dtype=float)
    paths = np.empty((n_paths, steps + 1), dtype=float)
    paths[:, 0] = s0
    for step in range(steps):
        z_price = rng.normal(size=n_paths)
        z_independent = rng.normal(size=n_paths)
        z_variance = rho * z_price + np.sqrt(1.0 - rho**2) * z_independent
        positive_variance = np.maximum(variance, 0.0)
        variance = (
            variance + kappa * (theta - positive_variance) * dt
            + sigma_v * np.sqrt(positive_variance * dt) * z_variance
        )
        prices *= np.exp(
            (mu - 0.5 * positive_variance) * dt
            + np.sqrt(positive_variance * dt) * z_price
        )
        paths[:, step + 1] = prices
    return paths

def simulate_jump_diffusion(s0: float, mu: float, sigma: float, 
                            lambda_jumps: float, mu_jump: float, sigma_jump: float,
                            years: float, n_paths: int, trading_days: int = 252,
                            seed: Optional[int] = None) -> np.ndarray:
    """
    Simulate stock prices using the Merton Jump Diffusion model.
    """
    t_steps = max(1, round(years * trading_days))
    dt = 1.0 / trading_days
    rng = np.random.default_rng(seed)
    jumps_per_step = rng.poisson(lambda_jumps * dt, size=(n_paths, t_steps))
    jump_shocks = rng.normal(size=(n_paths, t_steps))
    jump_log_returns = jumps_per_step * mu_jump + np.sqrt(jumps_per_step) * sigma_jump * jump_shocks
    jump_compensator = lambda_jumps * (np.exp(mu_jump + 0.5 * sigma_jump**2) - 1.0)
    increments = (
        (mu - jump_compensator - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * rng.normal(size=(n_paths, t_steps))
        + jump_log_returns
    )
    return s0 * np.exp(np.column_stack([np.zeros(n_paths), np.cumsum(increments, axis=1)]))

def simulate_jax(model: str, s0: float, mu: float, sigma: float, years: float,
                 n_paths: int, trading_days: int, seed: int,
                 heston: Optional[Dict[str, float]] = None,
                 jumps: Optional[Dict[str, float]] = None) -> np.ndarray:
    """Run GBM, Heston, or jump diffusion with JAX on its available device."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as exc:
        raise RuntimeError("JAX backend requested, but jax is not installed") from exc

    steps = max(1, round(years * trading_days))
    dt = 1.0 / trading_days
    key = jax.random.PRNGKey(seed)
    if model == "heston":
        parameters = heston or {}
        rho = float(np.clip(parameters["rho"], -0.999, 0.999))
        shocks = jax.random.normal(key, (steps, n_paths, 2))

        @jax.jit
        def evolve_heston(noise):
            def step(carry, shock):
                prices, variance = carry
                z_price = shock[:, 0]
                z_variance = rho * z_price + jnp.sqrt(1.0 - rho**2) * shock[:, 1]
                positive_variance = jnp.maximum(variance, 0.0)
                next_variance = (
                    variance + parameters["kappa"] * (parameters["theta"] - positive_variance) * dt
                    + parameters["sigma_v"] * jnp.sqrt(positive_variance * dt) * z_variance
                )
                next_prices = prices * jnp.exp(
                    (mu - 0.5 * positive_variance) * dt
                    + jnp.sqrt(positive_variance * dt) * z_price
                )
                return (next_prices, next_variance), next_prices

            initial = (jnp.full(n_paths, s0), jnp.full(n_paths, parameters["v0"]))
            _, future = jax.lax.scan(step, initial, noise)
            return jnp.concatenate([jnp.full((n_paths, 1), s0), future.T], axis=1)

        return np.asarray(evolve_heston(shocks))

    if model == "jumps":
        parameters = jumps or {}
        key_diffusion, key_count, key_jump = jax.random.split(key, 3)
        diffusion = jax.random.normal(key_diffusion, (n_paths, steps))
        counts = jax.random.poisson(key_count, parameters["lambda_jumps"] * dt, (n_paths, steps))
        jump_noise = jax.random.normal(key_jump, (n_paths, steps))
        jump_log_returns = counts * parameters["mu_jump"] + jnp.sqrt(counts) * parameters["sigma_jump"] * jump_noise
        correction = parameters["lambda_jumps"] * (
            jnp.exp(parameters["mu_jump"] + 0.5 * parameters["sigma_jump"]**2) - 1.0
        )
        increments = (
            (mu - correction - 0.5 * sigma**2) * dt
            + sigma * jnp.sqrt(dt) * diffusion
            + jump_log_returns
        )
    else:
        shocks = jax.random.normal(key, (n_paths, steps))
        increments = (mu - 0.5 * sigma**2) * dt + sigma * jnp.sqrt(dt) * shocks
    paths = s0 * jnp.exp(jnp.concatenate([
        jnp.zeros((n_paths, 1)), jnp.cumsum(increments, axis=1)
    ], axis=1))
    return np.asarray(paths)

def calibrate(model: str, data: pd.DataFrame, steps: int, volatility: str = "garch") -> Dict[str, float]:
    """Fit the parameters `simulate` needs for a model."""
    if model == "heston":
        fitted = calibrate_heston(data)
        del fitted["calibration_cost"]
        return fitted
    if model == "jumps":
        return fit_jumps(data)
    returns = np.diff(np.log(data["Close"].dropna().to_numpy()))
    if volatility == "garch":
        return {"sigma": garch_volatility(returns, steps)}
    return {"sigma": float(returns.std(ddof=1) * np.sqrt(252))}

def simulate(model: str, backend: str, fitted: Dict[str, float], s0: float, mu: float,
             years: float, n_paths: int, seed: int) -> np.ndarray:
    """Run a calibrated model on the chosen backend."""
    common = {"s0": s0, "mu": mu, "years": years, "n_paths": n_paths, "seed": seed}
    if backend == "jax":
        return simulate_jax(model, **common, sigma=fitted.get("sigma", 0.0), trading_days=252,
                            heston=fitted, jumps=fitted)
    if model == "heston":
        engine = mc_engine.simulate_heston if backend == "rust" else simulate_heston
    elif backend == "rust":
        engine = mc_engine.simulate_jumps
    else:
        engine = simulate_jump_diffusion if model == "jumps" else simulate_paths_gbm
    return engine(**common, **fitted)

def compare_with_options(quotes: pd.DataFrame, data: pd.DataFrame, ticker: str) -> Dict[str, float]:
    """Print how far each volatility model is from the market, and return Heston fitted to it.

    Heston is scored on every other strike after fitting on the rest, then refitted on all.
    """
    held_out = quotes.groupby("years").cumcount() % 2 == 1
    test = quotes[held_out]
    returns = np.diff(np.log(data["Close"].dropna().to_numpy()))
    garch = {years: garch_volatility(returns, round(years * 252)) for years in quotes["years"].unique()}
    models = {
        "Historical volatility": returns.std(ddof=1) * np.sqrt(252),
        "GARCH": test["years"].map(garch),
        "Heston, price history": heston_options.heston_vols(test, calibrate("heston", data, 252)),
        "Heston, option prices": heston_options.heston_vols(test, heston_options.fit_heston(quotes[~held_out])),
    }
    print(f"\n{ticker} option market: {len(quotes)} quotes, {quotes['years'].nunique()} expiries")
    print(f"   Typical gap to market implied volatility, on {len(test)} strikes kept out of the option fit:")
    for name, vol in models.items():
        print(f"   {name + ':':<24}{np.sqrt(np.mean((vol - test['vol'])**2)) * 100:5.2f} points")
    return heston_options.fit_heston(quotes)

def add_drift(paths: np.ndarray, extra: float, trading_days: int = 252) -> np.ndarray:
    """Raise the annual drift of simulated paths; exact because drift only scales prices."""
    return paths * np.exp(extra * np.arange(paths.shape[1]) / trading_days)

# ──────────────────────────────────────────────────────────────
# 4. VISUALIZATION
# ──────────────────────────────────────────────────────────────
def plot_simulation(paths: np.ndarray, ticker: str, 
                   title_suffix: str = "") -> None:
    """Plot simulated price paths and terminal distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Left: Price paths
    ax1 = axes[0]
    x = np.arange(paths.shape[1])
    display_count = min(100, len(paths))
    sample_indices = np.linspace(0, len(paths) - 1, display_count, dtype=int)
    sampled_paths = paths[sample_indices]
    x_coordinates = np.broadcast_to(x, sampled_paths.shape)
    segments = np.stack((x_coordinates, sampled_paths), axis=-1)
    ax1.add_collection(LineCollection(
        segments, colors="steelblue", linewidths=0.8, alpha=0.22,
        label=f"{display_count} sampled paths",
    ))
    ax1.autoscale_view()
    mean_path, lower_band, median_path, upper_band = mc_engine.path_bands(paths)
    ax1.plot(x, mean_path, color="navy", lw=2, label="Mean (all paths)")
    ax1.plot(x, median_path, color="darkorange", lw=1.8, linestyle="--",
             label="Median (all paths)")
    ax1.fill_between(x, lower_band, upper_band, color="steelblue", alpha=0.12,
                     label="5th-95th percentile (all paths)")
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Price")
    ax1.set_title(f"{ticker} Monte Carlo Paths{title_suffix}")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, alpha=0.3)
    
    # Right: Terminal price distribution
    ax2 = axes[1]
    terminal = paths[:, -1]
    ax2.hist(terminal, bins=50, color="steelblue", edgecolor="black", alpha=0.7)
    ax2.axvline(terminal.mean(), color="red", linestyle="--", label=f"Mean: {terminal.mean():.2f}")
    ax2.axvline(np.median(terminal), color="green", linestyle="-.", label="Median")
    ax2.set_xlabel("Terminal Price")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Distribution of Terminal Prices")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, alpha=0.3)
    
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.92, wspace=0.24)
    plt.show()

def plot_smiles(quotes: pd.DataFrame, fitted: Dict[str, float], ticker: str) -> None:
    """Market implied volatility by strike against the fitted Heston curve, for four expiries."""
    expiries = np.unique(quotes["years"])
    chosen = np.unique(expiries[np.linspace(0, len(expiries) - 1, 4, dtype=int)])
    figure, axes = plt.subplots(1, len(chosen), figsize=(16, 4.5), sharey=True, squeeze=False)
    for axis, years in zip(axes[0], chosen):
        smile = quotes[quotes["years"] == years].sort_values("strike")
        axis.scatter(smile["strike"], smile["vol"] * 100, s=14, color="darkorange", label="Market")
        axis.plot(smile["strike"], heston_options.heston_vols(smile, fitted) * 100, color="navy", label="Heston fit")
        axis.set_title(f"{ticker}, {round(years * 365)} days")
        axis.set_xlabel("Strike")
        axis.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Implied volatility (%)")
    axes[0, 0].legend(fontsize=8)
    figure.tight_layout()
    plt.show()

def choose_chart() -> str:
    """Let interactive users choose a historical chart style before simulation."""
    choices = {"1": "line", "2": "candlestick", "3": "both"}
    print("\nChoose a historical chart:")
    print("  1. Line (closing prices)")
    print("  2. Candlestick (OHLC)")
    print("  3. Both")
    while True:
        selection = input("Chart [1-3]: ").strip().lower()
        if selection in choices:
            return choices[selection]
        if selection in choices.values():
            return selection
        print("Choose 1, 2, 3, line, candlestick, or both.")

def prompt_years(default: float = 1.0) -> float:
    while True:
        entered = input(f"Simulation time in years [{default:g}]: ").strip()
        if not entered:
            return default
        try:
            years = float(entered)
        except ValueError:
            years = 0.0
        if years > 0:
            return years
        print("Enter a positive number of years.")

def prompt_path_count(default: int = 50000) -> int:
    while True:
        entered = input(f"Number of simulated paths [{default}]: ").strip()
        if not entered:
            return default
        try:
            path_count = int(entered)
        except ValueError:
            path_count = 0
        if path_count >= 2:
            return path_count
        print("Enter an integer of at least 2 paths.")

def choose_market_factors() -> Tuple[str, ...]:
    presets = {
        "1": ("SPY", "S&P 500 ETF"),
        "2": ("QQQ", "Nasdaq 100 ETF"),
        "3": ("DIA", "Dow Jones ETF"),
        "4": ("IWM", "Russell 2000 ETF"),
        "5": ("^GSPC", "S&P 500 Index"),
        "6": ("^VIX", "Volatility Index"),
        "7": ("^TNX", "10-year Treasury yield index"),
        "8": ("GLD", "Gold ETF"),
    }
    print("\nChoose market or macro regression factors:")
    for number, (symbol, description) in presets.items():
        print(f"  {number}. {symbol} - {description}")
    print("  9. Custom Yahoo Finance ticker(s)")
    print("  0. No factor regression")
    while True:
        selection = input("Factor choice [1; comma-separated for multiple]: ").strip()
        if not selection:
            return ("SPY",)
        if selection.lower() in {"none", "off", "0"}:
            return ()
        tokens = [token.strip() for token in selection.split(",")]
        if tokens == ["9"]:
            custom = input("Custom factor ticker(s), comma-separated: ").strip()
            if custom.lower() in {"none", "off"}:
                return ()
            if custom:
                return tuple(dict.fromkeys(symbol.strip().upper() for symbol in custom.split(",") if symbol.strip()))
            continue
        if all(token in presets for token in tokens):
            return tuple(dict.fromkeys(presets[token][0] for token in tokens))
        if all(token.isdigit() for token in tokens):
            print("Choose listed numbers, or 9 for custom symbols.")
            continue
        return tuple(dict.fromkeys(symbol.strip().upper() for symbol in selection.split(",") if symbol.strip()))

def plot_historical_prices(data: pd.DataFrame, ticker: str,
                           chart_type: str, days: int = 90) -> None:
    """Plot recent closing prices as a line, OHLC candles, or both."""
    required = ("Open", "High", "Low", "Close")
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Candlestick chart requires OHLC columns; missing: {', '.join(missing)}")
    history = data.loc[:, required].dropna().tail(days)
    if history.empty:
        raise ValueError("No complete OHLC rows are available to plot")

    show_line = chart_type in ("line", "both")
    show_candles = chart_type in ("candlestick", "both")
    figure, axes = plt.subplots(
        1, int(show_line) + int(show_candles),
        figsize=(14 if chart_type == "both" else 10, 5),
        squeeze=False,
    )
    axis_index = 0
    positions = np.arange(len(history))
    date_labels = pd.to_datetime(history.index).strftime("%Y-%m-%d")

    if show_line:
        line_axis = axes[0, axis_index]
        line_axis.plot(positions, history["Close"].to_numpy(), color="black", linewidth=1.5)
        line_axis.set_title(f"{ticker} Closing Prices")
        line_axis.set_ylabel("Price")
        line_axis.grid(True, alpha=0.3)
        axis_index += 1

    if show_candles:
        candle_axis = axes[0, axis_index]
        for position, (open_price, high, low, close) in enumerate(
            history.loc[:, required].itertuples(index=False, name=None)
        ):
            color = "#16803c" if close >= open_price else "#c62828"
            candle_axis.vlines(position, low, high, color=color, linewidth=0.8)
            body_bottom = min(open_price, close)
            body_height = max(abs(close - open_price), np.finfo(float).eps)
            candle_axis.add_patch(Rectangle(
                (position - 0.3, body_bottom), 0.6, body_height,
                facecolor=color, edgecolor=color, linewidth=0.8,
            ))
        candle_axis.set_title(f"{ticker} Candlesticks")
        candle_axis.set_ylabel("Price")
        candle_axis.grid(True, alpha=0.3)

    for axis in axes[0, :axis_index]:
        tick_positions = np.arange(0, len(history), max(1, len(history) // 8))
        axis.set_xticks(tick_positions)
        axis.set_xticklabels(date_labels[tick_positions], rotation=35, ha="right")
        axis.set_xlabel("Date")
    figure.tight_layout()
    plt.show()

def plot_regression(log_returns: np.ndarray, params: Dict, ticker: str) -> None:
    """Plot regression of log returns over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    x = np.arange(len(log_returns))
    ax.scatter(x, log_returns, alpha=0.3, s=5, label="Log Returns", color="gray")
    
    slope = params["reg_slope"]
    intercept = params["reg_intercept"]
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept
    
    ax.plot(x_line, y_line, "r--", lw=2, label="Time-trend fit")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Log Return")
    ax.set_title(f"{ticker}: Daily Log Returns and Time Trend (R² = {params['reg_r_squared']:.4f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    print("\nTime-trend regression (separate from the market-factor model):")
    print(f"   Slope:           {params['reg_slope']:.6f}")
    print(f"   Intercept:       {params['reg_intercept']:.6f}")
    print(f"   R²:              {params['reg_r_squared']:.4f}")
    print(f"   p-value:         {params['reg_p_value']:.2e}")
    
    if params["reg_p_value"] < 0.05:
        print("   -> Statistically significant trend detected")
    else:
        print("   -> No significant trend (consistent with GBM's constant drift)")
    
    plt.tight_layout()
    plt.show()

# ──────────────────────────────────────────────────────────────
# 5. BACKTESTING INTEGRATION
# ──────────────────────────────────────────────────────────────
def price_european_options(paths: np.ndarray, strike: float, risk_free_rate: float,
                           years: float) -> Dict[str, float]:
    """Estimate discounted European call and put values from risk-neutral paths."""
    terminal = paths[:, -1]
    growth = terminal / paths[:, 0]
    discount = np.exp(-risk_free_rate * years)
    call_payoff = np.maximum(terminal - strike, 0.0)
    put_payoff = np.maximum(strike - terminal, 0.0)
    call = discount * float(call_payoff.mean())
    put = discount * float(put_payoff.mean())
    return {
        "call": call,
        "put": put,
        "call_standard_error": discount * float(call_payoff.std(ddof=1) / np.sqrt(len(terminal))),
        "put_standard_error": discount * float(put_payoff.std(ddof=1) / np.sqrt(len(terminal))),
        # Pathwise deltas: the terminal price is proportional to spot in every model here.
        "call_delta": discount * float(np.mean(growth * (terminal > strike))),
        "put_delta": -discount * float(np.mean(growth * (terminal < strike))),
    }

def regress_on_factors(data: pd.DataFrame, factor_tickers: Tuple[str, ...],
                       period: str) -> None:
    """Regress asset daily returns on returns for user-selected market factors."""
    if not factor_tickers:
        return
    asset_returns = np.log(data["Close"] / data["Close"].shift(1)).rename("asset")
    factors = []
    for ticker in factor_tickers:
        try:
            factor_data = fetch_stock_data(ticker, period)
            factor_returns = np.log(factor_data["Close"] / factor_data["Close"].shift(1))
            factor_returns.name = ticker.upper()
            factors.append(factor_returns)
        except Exception as exc:
            logging.warning("Skipping factor %s: %s", ticker, exc)
    if not factors:
        return

    aligned = pd.concat([asset_returns, *factors], axis=1).dropna()
    aligned = aligned.replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) <= len(factors) + 2:
        logging.warning("Not enough overlapping data for factor regression")
        return
    import statsmodels.api as sm

    response = aligned["asset"]
    predictors = sm.add_constant(aligned.drop(columns="asset"), has_constant="add")
    maxlags = min(5, len(aligned) - 1)
    result = sm.OLS(response, predictors).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": maxlags},
    )
    intervals = result.conf_int()
    alpha_daily = float(result.params["const"])
    alpha_annual = float(np.expm1(alpha_daily * 252))
    print("\nMarket-factor regression (daily log returns, Newey-West HAC errors):")
    print(f"   Observations: {int(result.nobs)} | HAC lags: {maxlags}")
    print(f"   Daily alpha: {alpha_daily:.6f} | Annualized alpha: {alpha_annual:.2%}")
    print(
        f"   Alpha 95% CI: [{intervals.loc['const', 0]:.6f}, "
        f"{intervals.loc['const', 1]:.6f}] | p-value: {result.pvalues['const']:.4g}"
    )
    for factor in aligned.columns[1:]:
        print(
            f"   {factor} beta: {result.params[factor]:.4f} "
            f"(95% CI {intervals.loc[factor, 0]:.4f} to "
            f"{intervals.loc[factor, 1]:.4f}; p={result.pvalues[factor]:.4g})"
        )
    print(
        f"   R-squared: {result.rsquared:.4f} | "
        f"Adjusted R-squared: {result.rsquared_adj:.4f}"
    )

def walk_forward(data: pd.DataFrame, market: pd.DataFrame, model: str, volatility: str,
                 backend: str, steps: int, risk_free_rate: float, equity_premium: float,
                 seed: int, n_paths: int = 10000, lookback: int = 1260) -> pd.DataFrame:
    """Forecast from past dates with only earlier data, then compare with the real price.

    Windows do not overlap. `score` is the 90% interval score as a fraction of the starting
    price: band width plus a penalty for each miss. Lower is better.
    """
    data = data[data.index >= market.index[0]]
    rows = []
    for origin in range(lookback, len(data) - steps, steps):
        history = data.iloc[origin - lookback:origin + 1]
        s0, actual = float(history["Close"].iloc[-1]), float(data["Close"].iloc[origin + steps])
        drift = risk_free_rate + equity_premium * market_beta(history, market)
        fitted = calibrate(model, history, steps, volatility)
        terminal = simulate(model, backend, fitted, s0, drift, steps / 252, n_paths, seed + origin)[:, -1]
        low, high = np.percentile(terminal, [5, 95])
        miss = max(low - actual, actual - high, 0.0)
        rows.append((history.index[-1], low <= actual <= high, (high - low + 20.0 * miss) / s0))
    return pd.DataFrame(rows, columns=["date", "inside", "score"])

def backtest_paths(paths: np.ndarray, actual_prices: pd.Series, ticker: str) -> None:
    """Optimize a small moving-average strategy grid with vectorbt, when installed."""
    try:
        import vectorbt as vb
    except ImportError:
        logging.warning("vectorbt not installed. Install with: pip install vectorbt")
        return

    close = actual_prices.dropna().astype(float)
    results = []
    for window in (5, 10, 20, 50, 100):
        if len(close) <= window:
            continue
        average = close.rolling(window).mean()
        entries = close > average
        exits = close < average
        portfolio = vb.Portfolio.from_signals(close, entries, exits, fees=0.001)
        results.append((window, float(portfolio.total_return())))
    if not results:
        logging.warning("Not enough prices for vectorbt moving-average optimization")
        return
    best_window, best_return = max(results, key=lambda result: result[1])
    print(f"\n{ticker} vectorbt moving-average search (fee=0.1%):")
    print(f"   Tested windows: {', '.join(str(window) for window, _ in results)}")
    print(f"   Best window: {best_window} days | total return: {best_return:.2%}")

# ──────────────────────────────────────────────────────────────
# 6. MAIN PIPELINE
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Monte Carlo Stock Price Simulator with Advanced Features")
    parser.add_argument("--model", choices=("gbm", "heston", "jumps"),
                        help="Simulation model; omit to choose from the interactive menu")
    parser.add_argument("--chart", choices=("line", "candlestick", "both"),
                        help="Historical chart style; omit to choose interactively")
    parser.add_argument("--strike", type=float, help="Option strike; defaults to current price")
    parser.add_argument("--factors", help="Comma-separated market or macro factor tickers; default: SPY")
    parser.add_argument("--backend", choices=("rust", "numpy", "jax"), default="rust",
                        help="Simulation engine; rust falls back to numpy when it cannot be built")
    parser.add_argument("--volatility", choices=("garch", "historical"), default="garch",
                        help="Volatility estimate for the GBM model")
    parser.add_argument("--market", default="SPY", help="Market index used for beta, e.g. ^NSEI for Indian stocks")
    parser.add_argument("--equity-premium", type=float, default=0.045,
                        help="Assumed annual market return above the risk-free rate")
    parser.add_argument("--options", nargs="?", const="yahoo", metavar="NSE_FILE",
                        help="Compare models with market option prices, and fit Heston to them; "
                             "for Indian stocks, give a daily F&O file downloaded from NSE")
    parser.add_argument("--validate", action="store_true",
                        help="Test past forecasts at this horizon against real prices")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--backtest", action="store_true", help="Optimize moving-average windows with vectorbt")
    parser.add_argument("--ticker", type=str, help="Stock ticker (prompted when omitted)")
    parser.add_argument("--years", type=float, help="Simulation horizon in years")
    parser.add_argument("--n_paths", type=int, help="Number of simulated paths")
    parser.add_argument("--period", type=str, default="5y", help="Historical data lookback")
    parser.add_argument("--risk-free", type=float,
                        help="Annual risk-free rate; default: the current 13-week US Treasury bill yield")
    parser.add_argument("--dividend", type=float, default=0.0, help="Annual dividend yield")
    parser.add_argument("--use_heston", action="store_true", help="Use Heston stochastic volatility")
    parser.add_argument("--use_jumps", action="store_true", help="Use Merton jump diffusion")
    parser.add_argument("--use_gpu", action="store_true", help="Same as --backend jax")
    args = parser.parse_args()
    if not args.ticker:
        if sys.stdin.isatty():
            args.ticker = input("Stock ticker [AAPL]: ").strip().upper() or "AAPL"
        else:
            args.ticker = "AAPL"
            logging.info("No interactive input available; defaulting ticker to AAPL")

    if args.years is None:
        if sys.stdin.isatty():
            args.years = prompt_years()
        else:
            args.years = 1.0
            logging.info("No interactive input available; defaulting simulation time to 1 year")
    if args.n_paths is None:
        if sys.stdin.isatty():
            args.n_paths = prompt_path_count()
        else:
            args.n_paths = 50000
            logging.info("No interactive input available; defaulting to 50000 simulation paths")

    logging.info(f"Running Monte Carlo simulation for {args.ticker}")
    if args.years <= 0 or args.n_paths < 2:
        parser.error("--years must be positive and --n_paths must be at least 2")
    # Discount over the whole number of trading days that is simulated.
    args.years = max(1, round(args.years * 252)) / 252
    legacy_model = "heston" if args.use_heston else "jumps" if args.use_jumps else None
    if args.use_heston and args.use_jumps:
        parser.error("--use_heston and --use_jumps cannot both be selected")
    if args.model and legacy_model and args.model != legacy_model:
        parser.error("--model conflicts with a legacy model flag")
    model = args.model or legacy_model
    if model is None:
        if sys.stdin.isatty():
            model = choose_model()
        else:
            model = "gbm"
            logging.info("No interactive input available; defaulting model to GBM")
    backend = "jax" if args.use_gpu else args.backend
    if backend == "rust" and mc_engine.load() is None:
        backend = "numpy"
    chart_type = args.chart
    if chart_type is None:
        if sys.stdin.isatty():
            chart_type = choose_chart()
        else:
            chart_type = "both"
            logging.info("No interactive input available; showing both line and candlestick charts")
    factor_text = args.factors
    if factor_text is None:
        if sys.stdin.isatty():
            factor_tickers = choose_market_factors()
        else:
            factor_tickers = ("SPY",)
    
    # Fetch & estimate
    data = fetch_stock_data(args.ticker, args.period)
    if args.risk_free is None:
        args.risk_free = float(fetch_stock_data("^IRX", "5d")["Close"].iloc[-1]) / 100
        logging.info(f"Risk-free rate: {args.risk_free:.2%} (13-week US Treasury bill)")
    nse_file = args.options not in (None, "yahoo")
    if nse_file:
        quotes, day = heston_options.read_nse_file(args.options, args.ticker, args.risk_free)
        data = data.loc[:day]  # start from the day of the option prices
        logging.info(f"Using prices up to {data.index[-1]:%d %B %Y}, to match the NSE file")
    params = estimate_parameters(data, 252, args.risk_free, args.dividend)
    
    logging.info(f"S0: ${params['s0']:.2f} | Historical μ: {params['mu_hist']:.2%} | σ: {params['sigma_hist']:.2%} | Risk-neutral μ: {params['mu_rn']:.2%}")
    
    # One simulation serves both views: risk-neutral paths price options, and the same
    # paths with the equity premium added forecast the real-world price.
    steps = round(args.years * 252)
    if args.options:
        if not nse_file:
            quotes = heston_options.fetch_quotes(args.ticker, params["s0"], data.index[-1], args.risk_free)
        option_fit = compare_with_options(quotes, data, args.ticker)
    if args.options and model == "heston":
        fitted = option_fit
    else:
        fitted = calibrate(model, data, steps, args.volatility)
    logging.info(f"Fitted {model}: " + ", ".join(f"{name}={value:.4g}" for name, value in fitted.items()))
    paths = simulate(model, backend, fitted, params["s0"], params["mu_rn"], args.years, args.n_paths, args.seed)
    beta = market_beta(data, fetch_stock_data(args.market, args.period))
    premium = beta * args.equity_premium
    forecast = add_drift(paths, premium)
    low, median, high = np.percentile(forecast[:, -1], [5, 50, 95])
    print(f"\nReal-world forecast after {steps} trading days:")
    print(f"   Drift: {params['mu_rn'] + premium:.2%} a year (risk-free less dividends + "
          f"{beta:.2f} beta x {args.equity_premium:.2%} equity premium)")
    print(f"   Median: ${median:.2f} | 90% range: ${low:.2f} to ${high:.2f}")
    
    # Visualize
    strike = args.strike if args.strike is not None else params["s0"]
    option_values = price_european_options(paths, strike, args.risk_free, args.years)
    print(f"\nRisk-neutral European option estimates (strike ${strike:.2f}):")
    print(f"   Call: ${option_values['call']:.4f} +/- ${option_values['call_standard_error']:.4f} MC standard error")
    print(f"   Put:  ${option_values['put']:.4f} +/- ${option_values['put_standard_error']:.4f} MC standard error")
    print(f"   Deltas: call {option_values['call_delta']:.4f} | put {option_values['put_delta']:.4f}")

    log_returns = np.log(data["Close"] / data["Close"].shift(1)).dropna()
    plot_historical_prices(data, args.ticker, chart_type)
    plot_regression(log_returns.to_numpy(), params, args.ticker)
    if args.options:
        plot_smiles(quotes, option_fit, args.ticker)
    plot_simulation(forecast, args.ticker, f" (real-world {model}, {args.n_paths} paths)")
    if factor_text is not None:
        factor_tickers = () if factor_text.strip().lower() in {"none", "off"} else tuple(
            dict.fromkeys(
                factor.strip().upper()
                for factor in factor_text.split(",")
                if factor.strip()
            )
        )
    regress_on_factors(data, factor_tickers, args.period)
    if args.backtest:
        backtest_paths(paths, data["Close"], args.ticker)
    
    if args.validate:
        result = walk_forward(fetch_stock_data(args.ticker, "max"), fetch_stock_data(args.market, "max"),
                              model, args.volatility, backend, steps, args.risk_free,
                              args.equity_premium, args.seed)
        print(f"\nWalk-forward test ({steps}-day forecasts, each fitted on the previous 5 years):")
        if result.empty:
            print("   Not enough history for this horizon")
        else:
            error = np.sqrt(0.9 * 0.1 / len(result))
            print(f"   Inside the 90% range: {result['inside'].mean():.1%} of {len(result)} forecasts "
                  f"(a correct model gives 90% +/- {2 * error:.1%})")
            print(f"   Interval score: {result['score'].mean():.4f} (lower is better)")
    
    logging.info("Simulation complete.")

if __name__ == "__main__":
    main()