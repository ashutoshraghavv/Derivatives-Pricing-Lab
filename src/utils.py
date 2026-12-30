"""
Utility helpers for the Derivative Pricing Lab.

Provides input validation and shared formatting functions used across
all pricing modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MarketParams:
    """Immutable container for market parameters.

    Attributes:
        S: Current stock price.
        K: Strike price.
        r: Annualised risk-free rate (continuous compounding).
        sigma: Annualised volatility.
        T: Time to maturity in years.
    """

    S: float
    K: float
    r: float
    sigma: float
    T: float


OptionType = Literal["call", "put"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_positive(value: float, name: str) -> None:
    """Raise *ValueError* if *value* is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value}")


def validate_non_negative(value: float, name: str) -> None:
    """Raise *ValueError* if *value* is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def validate_market_params(params: MarketParams) -> None:
    """Run standard checks on a :class:`MarketParams` instance."""
    validate_positive(params.S, "Stock price (S)")
    validate_positive(params.K, "Strike price (K)")
    validate_non_negative(params.r, "Risk-free rate (r)")
    validate_positive(params.sigma, "Volatility (σ)")
    validate_positive(params.T, "Time to maturity (T)")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_pct(value: float, decimals: int = 2) -> str:
    """Format a decimal as a percentage string, e.g. 0.05 → '5.00 %'."""
    return f"{value * 100:.{decimals}f} %"


def fmt_currency(value: float, decimals: int = 2, symbol: str = "$") -> str:
    """Format a float as a currency string."""
    return f"{symbol}{value:,.{decimals}f}"
