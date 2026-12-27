# Pathcast: Monte Carlo Simulation for Stocks

[![tests](https://github.com/AAR05/pathcast/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/AAR05/pathcast/actions/workflows/tests.yml)

Simulates where a stock price could go, prices options on it, and checks its own forecasts against history. Python for data, statistics and charts; Rust for the simulation.

**Since 2013, its 90% ranges for one-month forecasts caught the real price 90.2% of the time** (2,004 forecasts on 12 large US stocks, GBM with GARCH volatility). [Method and caveats](#does-the-forecast-hold-up)

![Simulated AAPL prices over the next three months, with the 5th-95th percentile range, and the distribution of final prices](docs/forecast.png)

*AAPL, three months ahead, 50,000 paths, run on 26 December 2026.*

---

## Project Status

**Current stage:** full simulator in `MonCarReg.py` (GBM, Heston, Merton jumps, regression, option pricing, backtesting)

**Engine:** multithreaded Rust for path simulation and percentile bands, with NumPy as fallback

**Option market:** `--options` measures each model against live option prices and fits Heston to them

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
| `heston_options.py` | Option quotes, implied volatility, exact Heston prices and the fit to the market. |
| `app.py` | The web page. Uses GBM with GARCH, the model behind the 90.2% result above. |
| `option_history.py` | Tests option fits on later days, using past option trades from Alpaca. |
| `test_mc.py` | Tests against closed-form results and NumPy. Run with `pytest`. |

---

## Quick Start

```bash
pip install -r requirements.txt

# Web page: type a ticker, see the forecast
streamlit run app.py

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
| `--options [NSE_FILE]` | off | Compare models with market option prices; with `--model heston`, simulate with the fit to them |
| `--validate` | off | Test past forecasts at this horizon against real prices |
| `--strike` | current price | Strike for the option estimate |
| `--risk-free` | 13-week US T-bill yield | Annual risk-free rate. Set it yourself for non-US stocks. |
| `--dividend` | `0.0` | Annual dividend yield |
| `--seed` | `42` | Random seed |
| `--backtest` | off | Run the `vectorbt` moving-average search |

Legacy flags `--use_heston`, `--use_jumps` and `--use_gpu` (same as `--backend jax`) still work.

---

## Models

| Model | Volatility | How it is set |
| ----- | ---------- | ------------- |
| GBM | constant | Average volatility a GARCH(1,1) fit expects over the horizon, or the historical standard deviation with `--volatility historical` |
| Heston | stochastic | `kappa` and `theta` fitted to a rolling 21-day variance proxy with `scipy.optimize.least_squares`; `sigma_v` from fit residuals; `rho` from return and variance correlations. With `--options`, all five parameters are fitted to option prices instead |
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

## Does It Match the Option Market?

`--options` turns option quotes into implied volatilities and measures how far each model is from them. Heston is priced with its exact formula, fitted on every other strike, and scored on the strikes left out.

Typical (root-mean-square) gap in volatility points, closing quotes of 24 December 2026:

| Model | AAPL | SPY | JPM | KO |
| ----- | ---- | --- | --- | -- |
| Historical volatility | 4.15 | 6.86 | 3.80 | 4.84 |
| GARCH | 3.78 | 6.77 | 3.96 | 5.38 |
| Heston, fitted to price history | 5.18 | 6.55 | 4.99 | 6.65 |
| **Heston, fitted to option prices** | **0.95** | **0.94** | **0.76** | **0.67** |

![Implied volatility by strike for AAPL at four expiries, market quotes against the fitted Heston curve](docs/smile.png)

* This is one day of quotes. The held-out strikes sit between fitted ones, so it shows the model has the right shape. The next section tests later days.
* Only the last row has seen option prices. Historical volatility and GARCH estimate how much the stock moves; option prices also include a premium for risk. A gap is not proof of a mispriced option.
* Uses out-of-the-money quotes from 20 days to 18 months and ignores early exercise.
* The simulator takes daily steps, so prices far from the current price at very short expiries differ slightly from the exact formula.

### Indian stocks

Yahoo has no Indian option prices, and NSE does not allow automated downloads, so download its daily file yourself:

1. Open NSE's [All Reports: Derivatives](https://www.nseindia.com/all-reports-derivatives) page and download **F&O - UDiFF Common Bhavcopy Final (zip)**.
2. Pass the file to `--options`. Use `^NSEI` for NIFTY and `^NSEBANK` for BANKNIFTY:

```bash
python MonCarReg.py --ticker RELIANCE.NS --market ^NSEI --risk-free 0.065 --model heston --years 0.25 --options BhavCopy_NSE_FO_0_0_0_20261224_F_0000.csv.zip
```

The file has closing prices rather than bid and ask, so only contracts with at least 10 trades that day are used. Single stocks usually have only two usable expiries, so their Heston fit is less certain than for NIFTY. Check NSE's terms before sharing its data or using it commercially.

### Does the fit last?

`python option_history.py --ticker AAPL` fits each method to one past day of option prices, freezes it, and scores it 1, 5 and 20 trading days later. It repeats this about every 20 trading days from February 2024. Average gap in volatility points, run on 26 December 2026:

| Method | AAPL 1 / 5 / 20 days | SPY 1 / 5 / 20 days | JPM 1 / 5 / 20 days |
| ------ | -------------------- | ------------------- | ------------------- |
| Historical volatility | 5.82 / 5.92 / 5.79 | 7.22 / 7.43 / 7.19 | 6.37 / 6.69 / 6.36 |
| GARCH | 5.71 / 5.92 / 5.88 | 7.55 / 7.86 / 7.82 | 5.56 / 6.37 / 6.23 |
| Average implied volatility | 3.92 / 4.34 / 4.51 | 6.55 / 6.81 / 6.78 | 4.30 / 4.97 / 5.35 |
| Implied volatility curve | 0.97 / 1.82 / 2.52 | 1.01 / 1.69 / 2.00 | 1.24 / 2.07 / 3.37 |
| Heston, option prices | 1.04 / 1.85 / 2.28 | 0.89 / 1.55 / 1.93 | 1.23 / 1.92 / 2.75 |

* The Heston fit lasts far better than the methods that ignore option prices, but its error roughly doubles within 20 trading days, so refit often.
* The implied volatility curve is a five-number regression with no model behind it. Heston is about level with it: slightly worse on AAPL after 1 day, slightly better on SPY after 1 and 5 days and on JPM after 20. The other gaps are within the noise.
* It scores option pricing given the stock price on the later day. It does not predict the stock.
* Based on 36 start dates for AAPL and SPY and 29 for JPM, using monthly expiries and trades from the last hour of the day. KO trades too few options to test. A stock that has split since February 2024 may lose its earlier dates.
* Needs a free [Alpaca](https://alpaca.markets) account, with `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` set as environment variables. A run takes about 4 minutes.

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

* Without `--options`, Heston is calibrated from a rolling variance proxy, which fits the option market poorly. `--validate` always uses this version, because Yahoo has no past option prices.
* The 3-sigma jump cut is a simple rule. Fat tails or volatility clusters can be counted as jumps.
* The simulation assumes that historical return and volatility remain useful forward. In real markets they change.
* No live feed, no Alpaca integration, no portfolio simulation, no transaction costs.
* The equity premium is an assumption, not an estimate.
* The moving-average backtest picks its best window on the same data it reports, so its return is flattering.

---

## Planned Development

1. Add an automated data pipeline, then the Alpaca API as the data source.
2. Add portfolio simulation and transaction costs.

---

## Tech Stack

**Current:** Python, Rust, NumPy, Pandas, Matplotlib, SciPy, statsmodels, yfinance

**Optional:** JAX, vectorbt

---

## Disclaimer

This project is for educational and research purposes.

Monte Carlo simulations give hypothetical paths from statistical assumptions and estimated parameters. Do not read them as guaranteed future prices or returns.
