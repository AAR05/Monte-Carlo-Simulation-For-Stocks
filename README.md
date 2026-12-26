# Monte Carlo Simulation for Stocks

Simulates where a stock price could go, prices options on it, and checks its own forecasts against history. Python for data, statistics and charts; Rust for the simulation.

**Since 2013, its 90% ranges for one-month forecasts caught the real price 90.2% of the time** (2,004 forecasts on 12 large US stocks, GBM with GARCH volatility). [Method and caveats](#does-the-forecast-hold-up)

![Simulated AAPL prices over the next three months, with the 5th-95th percentile range, and the distribution of final prices](docs/forecast.png)

*AAPL, three months ahead, 50,000 paths, run on 26 December 2026.*

---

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
| `--volatility` | `garch` | `garch` or `historical`, for the GBM model |
| `--market` | `SPY` | Index used for beta, for example `^NSEI` for Indian stocks |
| `--equity-premium` | `0.045` | Assumed annual market return above the risk-free rate |
| `--validate` | off | Test past forecasts at this horizon against real prices |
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
| GBM | constant | Average volatility a GARCH(1,1) fit expects over the horizon, or the historical standard deviation with `--volatility historical` |
| Heston | stochastic | `kappa` and `theta` fitted to a rolling 21-day variance proxy with `scipy.optimize.least_squares`; `sigma_v` from fit residuals; `rho` from return and variance correlations |
| Merton jump diffusion | constant plus jumps | Fitted from history: daily returns beyond an iterated 3-sigma cut count as jumps, the rest set the diffusion volatility. A jump compensator is applied to the drift |

One simulation gives two views:

* **Option prices** use the risk-neutral drift `risk_free_rate - dividend_yield`.
* **The forecast and its chart** use the real-world drift `risk_free_rate - dividend_yield + beta × equity_premium`, with beta taken from the regression on `--market`. Set `--risk-free` and `--equity-premium` to suit the market.

GBM step:

```text
S(t+dt) = S(t) × exp((μ - ½σ²)dt + σ√dt Z)
```

---

## Does the Forecast Hold Up?

`--validate` stands at past dates, fits the model on the previous five years only, and checks whether the real price later fell inside the 90% range.

Pooled results for 12 large US stocks since 1998 (risk-free 3%, premium 4.5%, windows that do not overlap). The score is the interval score: band width plus a penalty for misses, so lower is better.

| Horizon | Volatility | Forecasts | Inside 90% range, before 2013 / after | Score, before 2013 / after |
| ------- | ---------- | --------- | ------------------------------------- | -------------------------- |
| 21 days | historical | 4152 | 91.7% / 90.7% | 0.436 / 0.350 |
| 21 days | GARCH | 4152 | 91.7% / 90.2% | 0.385 / 0.334 |
| 252 days | historical | 336 | 91.1% / 89.7% | 2.151 / 1.256 |
| 252 days | GARCH | 336 | 92.8% / 89.7% | 2.033 / 1.247 |

* At 21 days GARCH's better score is statistically clear in both periods. At one year there are only 28 separate dates, so the evidence is weak.
* An exponentially weighted volatility was also tried. It scored slightly better than GARCH before 2013, which was the planned selection rule, but worse after, when its 21-day coverage fell to 87%. GARCH was kept for that reason.
* The stocks are companies that survived to today, which flatters every row.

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
* Real-world forecast: drift, median and 90% range
* Walk-forward test of past forecasts, with `--validate`
* Market-factor regression: daily and annualised alpha, factor betas, HAC p-values and R²
* `vectorbt` result: best moving-average window and its total return, with `--backtest`

Two figures open: the paths (mean, median, 5th-95th percentile band) with a terminal-price histogram, and the regression plots.

---

## Regression

Two separate regressions are reported.

1. **Time trend.** `scipy.stats.linregress` of daily log returns against the trading-day index. This shows if drift is present in the sample.
2. **Market factors.** `statsmodels` OLS of the asset's daily log returns on the returns of chosen factors (default `SPY`; presets also include `QQQ`, `DIA`, `IWM`, `^GSPC`, `^VIX`, `^TNX`, `GLD`, or custom tickers). Newey-West HAC standard errors are used. The output gives alpha, betas and confidence intervals.

The factor regression is a report. The forecast drift uses its own single-factor beta against `--market`.

---

## Current Limitations

* Heston parameters are calibrated from a rolling variance proxy, not from option prices.
* The 3-sigma jump cut is a simple rule. Fat tails or volatility clusters can be counted as jumps.
* The simulation assumes that historical return and volatility remain useful forward. In real markets they change.
* No live feed, no Alpaca integration, no portfolio simulation, no transaction costs.
* The equity premium is an assumption, not an estimate.
* The moving-average backtest picks its best window on the same data it reports, so its return is flattering.

---

## Planned Development

1. Calibrate Heston to option prices.
2. Add an automated data pipeline, then the Alpaca API as the data source.
3. Add portfolio simulation and transaction costs.

---

## Tech Stack

**Current:** Python, Rust, NumPy, Pandas, Matplotlib, SciPy, statsmodels, yfinance

**Optional:** JAX, vectorbt

---

## Disclaimer

This project is for educational and research purposes.

Monte Carlo simulations give hypothetical paths from statistical assumptions and estimated parameters. Do not read them as guaranteed future prices or returns.
