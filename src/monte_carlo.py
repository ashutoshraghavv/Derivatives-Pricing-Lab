"""
Monte Carlo option pricing engine.

Uses risk-neutral GBM simulation to price European options via:

    V = e^{−rT} · E^Q[ payoff(S_T) ]

The expectation is approximated by the sample mean of discounted payoffs
across a large number of simulated terminal stock prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.utils import MarketParams, OptionType, validate_market_params


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MCResult:
    """Holds the full output of a Monte Carlo pricing run.

    Attributes:
        price: Discounted mean payoff (option value).
        std_error: Standard error of the mean payoff estimate.
        payoffs: Raw (undiscounted) payoff for each path.
        terminal_prices: Simulated terminal stock prices.
        convergence_prices: Running mean price after each batch of paths.
    """

    price: float
    std_error: float
    payoffs: NDArray[np.float64]
    terminal_prices: NDArray[np.float64]
    convergence_prices: NDArray[np.float64]


# ---------------------------------------------------------------------------
# Core pricing
# ---------------------------------------------------------------------------

def monte_carlo_price(
    params: MarketParams,
    option_type: OptionType,
    n_sims: int = 100_000,
    n_steps: int = 252,
    *,
    seed: int | None = 42,
) -> MCResult:
    """Price a European option via Monte Carlo simulation.

    Parameters
    ----------
    params : MarketParams
        Market parameters (S, K, r, σ, T).
    option_type : {'call', 'put'}
        Type of European option.
    n_sims : int
        Number of simulated paths.
    n_steps : int
        Unused parameter kept for signature compatibility with path multi-step samplers.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    MCResult
        Full pricing result with diagnostics.
    """
    validate_market_params(params)

    rng = np.random.default_rng(seed)

    # Exact log-normal terminal price distribution under Q-measure
    drift = (params.r - 0.5 * params.sigma ** 2) * params.T
    vol_sqrt_T = params.sigma * np.sqrt(params.T)

    Z = rng.standard_normal(n_sims)
    terminal: NDArray[np.float64] = params.S * np.exp(drift + vol_sqrt_T * Z)

    # Compute payoffs
    if option_type == "call":
        payoffs = np.maximum(terminal - params.K, 0.0)
    else:
        payoffs = np.maximum(params.K - terminal, 0.0)

    discount = np.exp(-params.r * params.T)
    discounted = payoffs * discount

    price = float(np.mean(discounted))
    std_error = float(np.std(discounted, ddof=1) / np.sqrt(n_sims))

    # Convergence: running mean over cumulative paths
    cumulative_mean = np.cumsum(discounted) / np.arange(1, n_sims + 1)

    return MCResult(
        price=price,
        std_error=std_error,
        payoffs=payoffs,
        terminal_prices=terminal,
        convergence_prices=cumulative_mean,
    )
