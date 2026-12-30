"""
Option Greeks — analytical sensitivities of Black-Scholes prices.

All Greeks are derived from the closed-form Black-Scholes formula:

    Delta  = ∂V/∂S
    Gamma  = ∂²V/∂S²
    Vega   = ∂V/∂σ      (per 1 % move → divided by 100)
    Theta  = ∂V/∂t      (per calendar day → divided by 365)
    Rho    = ∂V/∂r      (per 1 % move → divided by 100)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from src.utils import MarketParams, OptionType, validate_market_params


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GreeksResult:
    """Holds all five first-order Greeks for a given option.

    Attributes:
        delta: Rate of change of option price w.r.t. underlying.
        gamma: Rate of change of delta w.r.t. underlying.
        vega: Sensitivity to a 1-percentage-point change in volatility.
        theta: Daily time decay (negative for long options).
        rho: Sensitivity to a 1-percentage-point change in rates.
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _d1_d2(S: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return float(d1), float(d2)


# ---------------------------------------------------------------------------
# Greeks calculation
# ---------------------------------------------------------------------------

def compute_greeks(params: MarketParams, option_type: OptionType) -> GreeksResult:
    """Compute analytical Greeks for a European option.

    Parameters
    ----------
    params : MarketParams
        Market parameters.
    option_type : {'call', 'put'}
        Option type.

    Returns
    -------
    GreeksResult
    """
    validate_market_params(params)

    S, K, r, sigma, T = params.S, params.K, params.r, params.sigma, params.T
    d1, d2 = _d1_d2(S, K, r, sigma, T)
    sqrt_T = np.sqrt(T)
    discount = np.exp(-r * T)
    pdf_d1 = float(norm.pdf(d1))

    # --- Gamma (same for call and put) ---
    gamma = pdf_d1 / (S * sigma * sqrt_T)

    # --- Vega (same for call and put), per 1 % move ---
    vega = S * pdf_d1 * sqrt_T / 100.0

    if option_type == "call":
        delta = float(norm.cdf(d1))
        theta = (
            -(S * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * discount * float(norm.cdf(d2))
        ) / 365.0
        rho = K * T * discount * float(norm.cdf(d2)) / 100.0
    else:
        delta = float(norm.cdf(d1)) - 1.0
        theta = (
            -(S * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * discount * float(norm.cdf(-d2))
        ) / 365.0
        rho = -K * T * discount * float(norm.cdf(-d2)) / 100.0

    return GreeksResult(
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
    )


# ---------------------------------------------------------------------------
# Vectorised Greeks for charting
# ---------------------------------------------------------------------------

def greeks_vs_spot(
    params: MarketParams,
    option_type: OptionType,
    spot_range: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Compute Delta and Gamma across a range of spot prices.

    Parameters
    ----------
    params : MarketParams
        Base parameters (S is overridden by the sweep).
    option_type : {'call', 'put'}
    spot_range : ndarray | None
        Spot prices to sweep.  Defaults to ± 50 % around ``params.S``.

    Returns
    -------
    dict with keys ``'spot'``, ``'delta'``, ``'gamma'``.
    """
    if spot_range is None:
        spot_range = np.linspace(params.S * 0.5, params.S * 1.5, 200)

    deltas = np.empty_like(spot_range)
    gammas = np.empty_like(spot_range)

    for i, s in enumerate(spot_range):
        p = MarketParams(S=float(s), K=params.K, r=params.r, sigma=params.sigma, T=params.T)
        g = compute_greeks(p, option_type)
        deltas[i] = g.delta
        gammas[i] = g.gamma

    return {"spot": spot_range, "delta": deltas, "gamma": gammas}


def vega_vs_vol(
    params: MarketParams,
    option_type: OptionType,
    vol_range: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Compute Vega across a range of volatilities.

    Parameters
    ----------
    params : MarketParams
        Base parameters (σ is overridden by the sweep).
    option_type : {'call', 'put'}
    vol_range : ndarray | None
        Volatilities to sweep.  Defaults to 5 %–100 %.

    Returns
    -------
    dict with keys ``'vol'``, ``'vega'``.
    """
    if vol_range is None:
        vol_range = np.linspace(0.05, 1.00, 200)

    vegas = np.empty_like(vol_range)
    for i, v in enumerate(vol_range):
        p = MarketParams(S=params.S, K=params.K, r=params.r, sigma=float(v), T=params.T)
        g = compute_greeks(p, option_type)
        vegas[i] = g.vega

    return {"vol": vol_range, "vega": vegas}
