import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest, norm
from streamlit.testing.v1 import AppTest

import heston_options
import mc_engine
import MonCarReg as mc
import option_history

BASE = dict(s0=100.0, mu=0.05, years=1.0, n_paths=50_000, seed=7)
JUMPS = dict(sigma=0.2, lambda_jumps=5.0, mu_jump=-0.03, sigma_jump=0.05)
HESTON = dict(v0=0.09, kappa=1.0, theta=0.06, sigma_v=0.8, rho=-0.7)  # variance often hits zero

needs_rust = pytest.mark.skipif(mc_engine.load() is None, reason="cargo not available")
CASES = [
    pytest.param(mc_engine.simulate_jumps, dict(sigma=0.3), id="rust-gbm", marks=needs_rust),
    pytest.param(mc_engine.simulate_jumps, JUMPS, id="rust-jumps", marks=needs_rust),
    pytest.param(mc_engine.simulate_heston, HESTON, id="rust-heston", marks=needs_rust),
    pytest.param(mc.simulate_paths_gbm, dict(sigma=0.3), id="numpy-gbm"),
    pytest.param(mc.simulate_jump_diffusion, JUMPS, id="numpy-jumps"),
    pytest.param(mc.simulate_heston, HESTON, id="numpy-heston"),
]


def expected_log_variance(params):
    """Exact Var[log S_T] over one year for jumps/GBM; None for Heston."""
    if "v0" in params:
        return None
    jump = params.get("lambda_jumps", 0) * (params.get("mu_jump", 0)**2 + params.get("sigma_jump", 0)**2)
    return params["sigma"]**2 + jump


@pytest.mark.parametrize("simulate, params", CASES)
def test_terminal_distribution(simulate, params):
    paths = simulate(**BASE, **params)
    assert paths.shape == (50_000, 253) and np.all(paths[:, 0] == 100.0)
    terminal = paths[:, -1]
    error = terminal.std() / np.sqrt(len(terminal))
    assert abs(terminal.mean() - 100 * np.exp(0.05)) < 4 * error
    variance = expected_log_variance(params)
    if variance:
        assert np.log(terminal / 100).var() == pytest.approx(variance, rel=0.03)
    np.testing.assert_array_equal(paths, simulate(**BASE, **params))


@needs_rust
def test_rust_normals_and_streams():
    increments = np.diff(np.log(mc_engine.simulate_jumps(**BASE, sigma=0.3)), axis=1)
    z = (increments - (0.05 - 0.045) / 252) / (0.3 / np.sqrt(252))
    assert kstest(z[:4000].ravel(), "norm").pvalue > 1e-4
    assert (np.abs(z) > 3.442619855899).mean() == pytest.approx(2 * norm.sf(3.442619855899), rel=0.03)
    # Neighbouring steps, paths and seeds must be uncorrelated.
    other = np.diff(np.log(mc_engine.simulate_jumps(**{**BASE, "seed": 8}, sigma=0.3)), axis=1)
    for a, b in ((z[:, 1:], z[:, :-1]), (z[1:], z[:-1]), (z, other)):
        assert abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) < 5 / np.sqrt(a.size)


@needs_rust
def test_heston_engines_agree():
    prices = [mc.price_european_options(f(**BASE, **HESTON), 100, 0.05, 1.0)
              for f in (mc_engine.simulate_heston, mc.simulate_heston)]
    error = np.hypot(prices[0]["call_standard_error"], prices[1]["call_standard_error"])
    assert abs(prices[0]["call"] - prices[1]["call"]) < 4 * error


def test_option_price_and_delta_match_black_scholes():
    option = mc.price_european_options(mc.simulate_paths_gbm(**BASE, sigma=0.3), 110, 0.05, 1.0)
    d1 = (np.log(100 / 110) + 0.05 + 0.045) / 0.3
    call = 100 * norm.cdf(d1) - 110 * np.exp(-0.05) * norm.cdf(d1 - 0.3)
    assert abs(option["call"] - call) < 4 * option["call_standard_error"]
    assert option["call_delta"] == pytest.approx(norm.cdf(d1), abs=0.01)
    assert option["put_delta"] == pytest.approx(norm.cdf(d1) - 1, abs=0.01)


@needs_rust
@pytest.mark.parametrize("n_paths", [2, 3, 21, 5000])
def test_bands_match_numpy(n_paths):
    paths = np.random.default_rng(0).lognormal(size=(n_paths, 19))
    expected = np.vstack([paths.mean(axis=0), np.percentile(paths, [5, 50, 95], axis=0)])
    np.testing.assert_allclose(mc_engine.path_bands(paths), expected, rtol=1e-12)


def test_fit_jumps_recovers_parameters():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.2 / np.sqrt(252), 50_000)
    jump_days = rng.random(50_000) < 5 / 252
    returns[jump_days] += rng.normal(-0.10, 0.03, jump_days.sum())
    fitted = mc.fit_jumps(pd.DataFrame({"Close": 100 * np.exp(np.cumsum(returns))}))
    assert fitted["sigma"] == pytest.approx(0.2, rel=0.03)
    assert fitted["lambda_jumps"] == pytest.approx(5, rel=0.2)
    total = fitted["sigma"]**2 + fitted["lambda_jumps"] * (fitted["mu_jump"]**2 + fitted["sigma_jump"]**2)
    assert total == pytest.approx(returns.var() * 252, rel=0.05)


def frame(log_returns):
    dates = pd.bdate_range("2000-01-03", periods=len(log_returns) + 1)
    return pd.DataFrame({"Close": 100 * np.exp(np.concatenate([[0], np.cumsum(log_returns)]))}, index=dates)


def test_garch_matches_true_expected_volatility():
    rng = np.random.default_rng(3)
    alpha, beta, long_run = 0.10, 0.85, 0.2**2 / 252
    returns, variance = np.empty(20_000), long_run
    for i in range(len(returns)):
        returns[i] = rng.normal(0, np.sqrt(variance))
        variance = long_run * (1 - alpha - beta) + alpha * returns[i]**2 + beta * variance
    expected, h = [], variance
    for _ in range(21):
        expected.append(h)
        h = long_run + (alpha + beta) * (h - long_run)
    assert mc.garch_volatility(returns, 21) == pytest.approx(np.sqrt(np.mean(expected) * 252), rel=0.05)


def test_beta_and_added_drift():
    rng = np.random.default_rng(4)
    market = rng.normal(0, 0.01, 5000)
    stock = 1.4 * market + rng.normal(0, 0.01, 5000)
    assert mc.market_beta(frame(stock), frame(market)) == pytest.approx(1.4, abs=0.05)
    direct = mc.simulate_paths_gbm(**{**BASE, "mu": 0.11}, sigma=0.3)
    np.testing.assert_allclose(mc.add_drift(mc.simulate_paths_gbm(**BASE, sigma=0.3), 0.06), direct)


def test_walk_forward_coverage_and_no_lookahead():
    rng = np.random.default_rng(5)
    data = frame(rng.normal(0.0003, 0.012, 9000))
    args = ("gbm", "historical", "numpy", 21, 0.03, 0.045, 1)
    result = mc.walk_forward(data, data, *args, n_paths=1000)
    assert result["inside"].mean() == pytest.approx(0.9, abs=0.05)
    # A crash on the last scored day may change only the last forecast's outcome.
    crashed = data.copy()
    crashed.iloc[1260 + 21 * len(result)] *= 0.2
    changed = mc.walk_forward(crashed, crashed, *args, n_paths=1000)
    pd.testing.assert_frame_equal(changed.iloc[:-1], result.iloc[:-1])
    assert not changed["inside"].iloc[-1]


TRUE_HESTON = dict(v0=0.05, kappa=3.0, theta=0.08, sigma_v=0.9, rho=-0.6)


def test_exact_heston_price():
    m = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    # With almost no volatility of variance, Heston is Black-Scholes.
    calm = heston_options.heston_call(m, 0.5, v0=0.04, kappa=2.0, theta=0.04, sigma_v=1e-3, rho=0.0)
    np.testing.assert_allclose(calm, heston_options.black_call(m, 0.5, 0.2), atol=1e-5)
    np.testing.assert_allclose(heston_options.implied_vol(calm, m, np.full(5, 0.5)), 0.2, atol=1e-3)
    terminal = mc.simulate_heston(1.0, **TRUE_HESTON, mu=0.0, years=1.0, n_paths=100_000, seed=3)[:, -1]
    payoffs = np.maximum(terminal[:, None] - m, 0.0)
    error = payoffs.std(axis=0) / np.sqrt(len(terminal))
    exact = heston_options.heston_call(m, 1.0, **TRUE_HESTON)
    assert np.all(np.abs(payoffs.mean(axis=0) - exact) < 4 * error + 3e-4)  # plus daily-step bias


def test_fit_recovers_heston_from_raw_quotes():
    spot, rate, dividend, chains = 200.0, 0.04, 0.02, []
    for years in (0.1, 0.25, 0.5, 1.0):
        strikes = np.arange(140.0, 281.0, 5.0)
        forward, discount = spot * np.exp((rate - dividend) * years), np.exp(-rate * years)
        call = discount * forward * heston_options.heston_call(strikes / forward, years, **TRUE_HESTON)
        put = call - discount * (forward - strikes)
        chains.append(pd.DataFrame({"strike": strikes, "years": years, "bid_call": call * 0.99, "ask_call": call * 1.01,
                                    "bid_put": put * 0.99, "ask_put": put * 1.01}))
    chains[0].loc[3, ["bid_put", "ask_put"]] = [0.0, 9.0]  # a one-sided quote must be ignored
    quotes = heston_options.prepare_quotes(chains, spot, rate)
    assert not ((quotes["years"] == 0.1) & (quotes["strike"] == 155.0)).any()
    fitted = heston_options.fit_heston(quotes)
    for name, value in TRUE_HESTON.items():
        assert fitted[name] == pytest.approx(value, rel=0.05), name


def test_option_history_recovers_volatility_from_trades():
    rows = []
    for years in (0.1, 0.5):
        for stock in (199.0, 201.0):  # the stock moves between trades
            forward, discount = stock * np.exp(0.02 * years), np.exp(-0.04 * years)
            for strike in np.arange(160.0, 241.0, 5.0):
                call = discount * forward * float(heston_options.black_call(strike / forward, years, 0.3))
                for side, price in (("call", call), ("put", call - discount * (forward - strike))):
                    rows.append({"symbol": f"{years}{side}{strike}", "side": side, "strike": strike,
                                 "years": years, "stock": stock, "price": price})
    quotes = option_history.quotes_from_trades(pd.DataFrame(rows), 0.04)
    assert len(quotes) > 20 and not quotes.duplicated(["years", "strike"]).any()
    np.testing.assert_allclose(quotes["vol"], 0.3, atol=1e-6)


def test_monthly_expiries_handle_good_friday():
    listed = pd.DatetimeIndex(["2025-03-14", "2025-03-21", "2025-04-11", "2025-04-17", "2025-04-25"])
    assert option_history.monthly_expiries(listed) == [pd.Timestamp("2025-03-21"), pd.Timestamp("2025-04-17")]


def nse_file(path, symbol="RELIANCE", spot=1200.0):
    rows = []
    for expiry in ("2026-12-29", "2027-01-25", "2027-02-23"):
        years = (pd.Timestamp(expiry) - pd.Timestamp("2026-12-24")).days / 365
        forward, discount = spot * np.exp(0.06 * years), np.exp(-0.065 * years)
        for strike in np.arange(900.0, 1561.0, 20.0):
            call = discount * forward * float(heston_options.heston_call(
                np.array([strike / forward]), years, **TRUE_HESTON)[0])
            for side, price in (("CE", call), ("PE", call - discount * (forward - strike))):
                rows.append((symbol, expiry, strike, side, price, 50))
        rows.append((symbol, expiry, np.nan, np.nan, forward, 5000))  # the future
        rows.append((symbol, expiry, 1190.0, "CE", 999.0, 2))  # too few trades to trust
        rows.append(("OTHER", expiry, 1200.0, "CE", 1.0, 50))
    table = pd.DataFrame(rows, columns=["TckrSymb", "XpryDt", "StrkPric", "OptnTp", "ClsPric", "TtlNbOfTxsExctd"])
    table.assign(TradDt="2026-12-24", UndrlygPric=spot).to_csv(path, index=False)
    return str(path)


def test_nse_file_gives_model_volatilities(tmp_path):
    quotes, day = heston_options.read_nse_file(nse_file(tmp_path / "day.csv.zip"), "RELIANCE.NS", 0.065)
    assert day == pd.Timestamp("2026-12-24")
    assert quotes["years"].nunique() == 2 and 1190.0 not in set(quotes["strike"])  # the 5-day expiry is too short
    np.testing.assert_allclose(quotes["vol"], heston_options.heston_vols(quotes, TRUE_HESTON), atol=1e-3)
    nifty, _ = heston_options.read_nse_file(nse_file(tmp_path / "index.csv", "NIFTY", 1200.0), "^NSEI", 0.065)
    assert len(nifty) == len(quotes)
    with pytest.raises(ValueError, match="No TCS options"):
        heston_options.read_nse_file(str(tmp_path / "day.csv.zip"), "TCS.NS", 0.065)


def test_web_page(monkeypatch):
    prices = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 600)))},
                          index=pd.bdate_range("2024-01-01", periods=600))

    def fetch(ticker, period="5y"):
        if ticker == "NOPE":
            raise ValueError("No data")
        return prices.iloc[:100] if ticker == "NEW" else prices

    monkeypatch.setattr(mc, "fetch_stock_data", fetch)
    page = AppTest.from_file("app.py", default_timeout=60).run()
    assert not page.exception and not page.error
    last, low, middle, high = (float(metric.value.replace(",", "")) for metric in page.metric)
    assert last == pytest.approx(prices["Close"].iloc[-1], abs=0.01) and low < middle < high
    for ticker in ("NOPE", "NEW", "<b>", ""):
        page.text_input[0].set_value(ticker)
        page.button[0].click().run()
        assert not page.exception and len(page.error) == 1 and not page.metric, ticker
