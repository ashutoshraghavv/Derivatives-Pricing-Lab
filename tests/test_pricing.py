"""
Unit tests for Derivative Pricing Lab core modules.

Run with:  python -m pytest tests/ -v
"""

from __future__ import annotations

import numpy as np
import pytest

from src.utils import MarketParams, validate_market_params
from src.gbm import simulate_gbm, terminal_stats, time_grid
from src.black_scholes import black_scholes, bs_price
from src.monte_carlo import monte_carlo_price
from src.greeks import compute_greeks


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def atm_params() -> MarketParams:
    """At-the-money European option parameters."""
    return MarketParams(S=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0)


@pytest.fixture
def itm_call_params() -> MarketParams:
    return MarketParams(S=110.0, K=100.0, r=0.05, sigma=0.20, T=1.0)


# ---------------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_params(self, atm_params: MarketParams) -> None:
        validate_market_params(atm_params)  # should not raise

    def test_negative_stock_raises(self) -> None:
        with pytest.raises(ValueError, match="Stock price"):
            validate_market_params(MarketParams(S=-1, K=100, r=0.05, sigma=0.2, T=1))

    def test_zero_vol_raises(self) -> None:
        with pytest.raises(ValueError, match="Volatility"):
            validate_market_params(MarketParams(S=100, K=100, r=0.05, sigma=0, T=1))


# ---------------------------------------------------------------------------
# GBM
# ---------------------------------------------------------------------------

class TestGBM:
    def test_shape(self) -> None:
        paths = simulate_gbm(100.0, 0.05, 0.2, 1.0, 252, 1000, seed=0)
        assert paths.shape == (253, 1000)

    def test_initial_price(self) -> None:
        paths = simulate_gbm(42.0, 0.05, 0.2, 1.0, 10, 50, seed=0)
        np.testing.assert_allclose(paths[0, :], 42.0)

    def test_positive_prices(self) -> None:
        paths = simulate_gbm(100.0, 0.05, 0.5, 2.0, 500, 500, seed=1)
        assert np.all(paths > 0)

    def test_time_grid(self) -> None:
        t = time_grid(1.0, 4)
        np.testing.assert_allclose(t, [0.0, 0.25, 0.50, 0.75, 1.0])

    def test_terminal_stats_keys(self) -> None:
        paths = simulate_gbm(100.0, 0.05, 0.2, 1.0, 50, 100, seed=0)
        stats = terminal_stats(paths)
        assert set(stats.keys()) == {"mean", "median", "std", "p5", "p95", "min", "max"}


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------

class TestBlackScholes:
    def test_put_call_parity(self, atm_params: MarketParams) -> None:
        res = black_scholes(atm_params)
        # C − P = S − K·e^{−rT}
        lhs = res.call_price - res.put_price
        rhs = atm_params.S - atm_params.K * np.exp(-atm_params.r * atm_params.T)
        np.testing.assert_allclose(lhs, rhs, atol=1e-10)

    def test_atm_call_price_range(self, atm_params: MarketParams) -> None:
        res = black_scholes(atm_params)
        # ATM call with these params should be roughly 10.45
        assert 10.0 < res.call_price < 11.0

    def test_intrinsic_itm(self, itm_call_params: MarketParams) -> None:
        res = black_scholes(itm_call_params)
        assert res.call_intrinsic == pytest.approx(10.0)

    def test_time_value_positive(self, atm_params: MarketParams) -> None:
        res = black_scholes(atm_params)
        assert res.call_time_value > 0
        assert res.put_time_value > 0

    def test_bs_price_convenience(self, atm_params: MarketParams) -> None:
        assert bs_price(atm_params, "call") == black_scholes(atm_params).call_price


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

class TestMonteCarlo:
    def test_mc_converges_to_bs(self, atm_params: MarketParams) -> None:
        bs = bs_price(atm_params, "call")
        mc = monte_carlo_price(atm_params, "call", n_sims=200_000, seed=42)
        # Within 1 % of BS price
        assert abs(mc.price - bs) / bs < 0.01

    def test_put_positive(self, atm_params: MarketParams) -> None:
        mc = monte_carlo_price(atm_params, "put", n_sims=50_000, seed=0)
        assert mc.price > 0

    def test_convergence_length(self, atm_params: MarketParams) -> None:
        n = 10_000
        mc = monte_carlo_price(atm_params, "call", n_sims=n, seed=0)
        assert len(mc.convergence_prices) == n


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

class TestGreeks:
    def test_call_delta_range(self, atm_params: MarketParams) -> None:
        g = compute_greeks(atm_params, "call")
        assert 0.0 < g.delta < 1.0

    def test_put_delta_range(self, atm_params: MarketParams) -> None:
        g = compute_greeks(atm_params, "put")
        assert -1.0 < g.delta < 0.0

    def test_gamma_positive(self, atm_params: MarketParams) -> None:
        g = compute_greeks(atm_params, "call")
        assert g.gamma > 0

    def test_vega_positive(self, atm_params: MarketParams) -> None:
        g = compute_greeks(atm_params, "call")
        assert g.vega > 0

    def test_call_theta_negative(self, atm_params: MarketParams) -> None:
        g = compute_greeks(atm_params, "call")
        assert g.theta < 0

    def test_call_put_delta_relationship(self, atm_params: MarketParams) -> None:
        gc = compute_greeks(atm_params, "call")
        gp = compute_greeks(atm_params, "put")
        # Δ_call − Δ_put = 1
        np.testing.assert_allclose(gc.delta - gp.delta, 1.0, atol=1e-10)

    def test_gamma_same_for_call_put(self, atm_params: MarketParams) -> None:
        gc = compute_greeks(atm_params, "call")
        gp = compute_greeks(atm_params, "put")
        np.testing.assert_allclose(gc.gamma, gp.gamma, atol=1e-10)
