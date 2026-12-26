# Monte Carlo Simulation for Stocks

A Python project that simulates possible future stock-price paths with Monte Carlo methods. It starts from a basic model and grows into a wider quantitative toolset: stochastic volatility, jump diffusion, regression on market factors, option pricing and backtesting.

## Project Status

**Current stage:** full simulator in `MonCarReg.py` (GBM, Heston, Merton jumps, regression, option pricing, backtesting)

**Engine:** multithreaded Rust for path simulation and percentile bands, with NumPy as fallback

**Optional extras:** JAX backend, `vectorbt` backtests

**Not included yet:** live market feed, Alpaca API integration, portfolio simulation, out-of-sample model evaluation

---

## Files

| File | What it does |
| ---- | ------------ |
| `MonteCarloSimulation for stock Prices.py` | Version 1. Manual inputs only: price, return, volatility, horizon and path count. |
| `MonteCarlo with yfinance.py` | Version 2. Downloads history with `yfinance` and derives return and volatility. Simple two-panel plot. |
| `MonCarReg.py` | Main version. All models, regression, option pricing, charts and CLI options. |
| `src/lib.rs` | Rust engine: GBM, jumps, Heston and percentile bands. |
| `mc_engine.py` | Builds the engine on first use and calls it through `ctypes`. |
| `test_mc.py` | Tests against closed-form results and NumPy. Run with `pytest`. |

---

## Quick Start

```bash
pip install numpy pandas matplotlib yfinance scipy statsmodels

# Interactive: asks for ticker, model, chart, factors and horizon
python MonCarReg.py

# Non-interactive
python MonCarReg.py --ticker AAPL --years 2 --n_paths 50000 --model heston --chart both
```

The first run compiles the Rust engine, which needs [Rust](https://rustup.rs). Without it the simulator warns and uses NumPy.

Optional packages:

```bash
pip install vectorbt   # moving-average backtest (--backtest)
pip install jax        # JAX backend (--backend jax)
```

### Command-line options

| Option | Default | Meaning |
| ------ | ------- | ------- |
| `--ticker` | prompted, `AAPL` when not a terminal | Stock ticker |
| `--years` | prompted, `1.0` | Simulation horizon in years |
| `--n_paths` | prompted, `50000` | Number of simulated paths |
| `--period` | `5y` | History lookback for `yfinance` |
| `--model` | prompted | `gbm`, `heston` or `jumps` |
| `--chart` | prompted | `line`, `candlestick` or `both` |
| `--factors` | prompted, `SPY` | Comma-separated factors for the regression, or `none` |
| `--backend` | `rust` | `rust`, `numpy` or `jax`. The same seed gives different paths on each backend. |
| `--strike` | current price | Strike for the option estimate |
| `--risk-free` | `0.05` | Annual risk-free rate |
| `--dividend` | `0.0` | Annual dividend yield |
| `--seed` | `42` | Random seed |
| `--backtest` | off | Run the `vectorbt` moving-average search |

Legacy flags `--use_heston`, `--use_jumps` and `--use_gpu` (same as `--backend jax`) still work.

---

## Models

| Model | Volatility | How it is set |
| ----- | ---------- | ------------- |
| GBM | constant | Historical daily log-return standard deviation, annualised |
| Heston | stochastic | `kappa` and `theta` fitted to a rolling 21-day variance proxy with `scipy.optimize.least_squares`; `sigma_v` from fit residuals; `rho` from return and variance correlations |
| Merton jump diffusion | constant plus jumps | Fitted from history: daily returns beyond an iterated 3-sigma cut count as jumps, the rest set the diffusion volatility. A jump compensator is applied to the drift |

The simulation uses the risk-neutral drift `mu_rn = risk_free_rate - dividend_yield`, so the option prices are discounted expectations.

GBM step:

```text
S(t+dt) = S(t) × exp((μ - ½σ²)dt + σ√dt Z)
```

---

## Performance

50,000 paths × 252 steps on a 16-thread Windows laptop, best of several runs:

| Stage | NumPy | Rust | Speed-up |
| ----- | ----- | ---- | -------- |
| GBM | 532 ms | 15 ms | 35x |
| Heston | 988 ms | 18 ms | 55x |
| Merton jumps | 1674 ms | 12 ms | 135x |
| Median and percentile bands | 862 ms | 20 ms | 43x |

Results depend only on the seed, not on the number of threads.

---

## What a Run Prints

* Model parameters: `S0`, historical `μ`, `σ` and risk-neutral `μ`
* Historical chart: closing line, OHLC candles or both
* Time-trend regression of daily log returns, with slope, R² and p-value
* European call and put estimates, each with a Monte Carlo standard error
* Call and put deltas
* Market-factor regression: daily and annualised alpha, factor betas, HAC p-values and R²
* `vectorbt` result: best moving-average window and its total return, with `--backtest`

Two figures open: the paths (mean, median, 5th-95th percentile band) with a terminal-price histogram, and the regression plots.

---

## Regression

Two separate regressions are reported.

1. **Time trend.** `scipy.stats.linregress` of daily log returns against the trading-day index. This shows if drift is present in the sample.
2. **Market factors.** `statsmodels` OLS of the asset's daily log returns on the returns of chosen factors (default `SPY`; presets also include `QQQ`, `DIA`, `IWM`, `^GSPC`, `^VIX`, `^TNX`, `GLD`, or custom tickers). Newey-West HAC standard errors are used. The output gives alpha, betas and confidence intervals.

The regression reports statistics. It is not yet fed back into the simulation.

---

## Current Limitations

* Heston parameters are calibrated from a rolling variance proxy, not from option prices.
* The 3-sigma jump cut is a simple rule. Fat tails or volatility clusters can be counted as jumps.
* The simulation assumes that historical return and volatility remain useful forward. In real markets they change.
* No live feed, no Alpaca integration, no portfolio simulation, no transaction costs.
* No out-of-sample test of the regression or of the simulated distribution.
* The factor regression is a report only; the expected return is still the historical or risk-neutral mean.

---

## Planned Development

1. Feed the factor regression into the simulation, so expected return comes from the model instead of the sample mean.
2. Add a backtest of the simulated distribution against realised prices.
3. Add an automated data pipeline, then the Alpaca API as the data source.
4. Add portfolio simulation and transaction costs.

---

## Tech Stack

**Current:** Python, Rust, NumPy, Pandas, Matplotlib, SciPy, statsmodels, yfinance

**Optional:** JAX, vectorbt

---

## Disclaimer

This project is for educational and research purposes.

Monte Carlo simulations give hypothetical paths from statistical assumptions and estimated parameters. Do not read them as guaranteed future prices or returns.
