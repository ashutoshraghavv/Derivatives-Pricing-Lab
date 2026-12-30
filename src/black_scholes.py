"""
Black-Scholes analytical pricing engine for European options.

Implements the closed-form solution derived under risk-neutral valuation:

    C = S · N(d₁) − K · e^{−rT} · N(d₂)
    P = K · e^{−rT} · N(−d₂) − S · N(−d₁)

where

    d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
    d₂ = d₁ − σ√T
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from src.utils import MarketParams, OptionType, validate_market_params


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BSResult:
    """Holds the full output of a Black-Scholes calculation.

    Attributes:
        d1, d2: Standard BS intermediates.
        call_price, put_price: Analytical option values.
        call_intrinsic, put_intrinsic: max(S−K, 0) and max(K−S, 0).
        call_time_value, put_time_value: Option price minus intrinsic.
    """

    d1: float
    d2: float
    call_price: float
    put_price: float
    call_intrinsic: float
    put_intrinsic: float
    call_time_value: float
    put_time_value: float


# ---------------------------------------------------------------------------
# Core pricing
# ---------------------------------------------------------------------------

def _d1_d2(S: float, K: float, r: float, sigma: float, T: float) -> tuple[float, float]:
    """Compute d₁ and d₂."""
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return float(d1), float(d2)


def black_scholes(params: MarketParams) -> BSResult:
    """Price European call and put using Black-Scholes.

    Parameters
    ----------
    params : MarketParams
        Market parameters (S, K, r, σ, T).

    Returns
    -------
    BSResult
        Full pricing result including intermediates and decomposition.

    Raises
    ------
    ValueError
        If any parameter is out of valid range.
    """
    validate_market_params(params)

    S, K, r, sigma, T = params.S, params.K, params.r, params.sigma, params.T

    d1, d2 = _d1_d2(S, K, r, sigma, T)
    discount = np.exp(-r * T)

    call_price = float(S * norm.cdf(d1) - K * discount * norm.cdf(d2))
    put_price = float(K * discount * norm.cdf(-d2) - S * norm.cdf(-d1))

    call_intrinsic = max(S - K, 0.0)
    put_intrinsic = max(K - S, 0.0)

    return BSResult(
        d1=d1,
        d2=d2,
        call_price=call_price,
        put_price=put_price,
        call_intrinsic=call_intrinsic,
        put_intrinsic=put_intrinsic,
        call_time_value=call_price - call_intrinsic,
        put_time_value=put_price - put_intrinsic,
    )


def bs_price(params: MarketParams, option_type: OptionType) -> float:
    """Convenience wrapper returning a single price.

    Parameters
    ----------
    params : MarketParams
    option_type : {'call', 'put'}

    Returns
    -------
    float
    """
    result = black_scholes(params)
    return result.call_price if option_type == "call" else result.put_price
