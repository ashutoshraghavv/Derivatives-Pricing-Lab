"""
Geometric Brownian Motion (GBM) simulator.

Provides functions to generate discretised sample paths of a stock price
process under the real-world (P) or risk-neutral (Q) measure using the
exact log-normal solution of the GBM SDE:

    dS = μ S dt + σ S dW

The exact solution at each time step is:

    S(t+Δt) = S(t) · exp[(μ − σ²/2)Δt + σ √Δt · Z]

where Z ~ N(0, 1).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.utils import validate_positive


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def simulate_gbm(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_sims: int,
    *,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate stock price paths under Geometric Brownian Motion.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    mu : float
        Drift rate (annualised).  Use the risk-free rate for the Q-measure.
    sigma : float
        Volatility (annualised).
    T : float
        Time horizon in years.
    n_steps : int
        Number of discrete time steps.
    n_sims : int
        Number of independent paths to generate.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    paths : ndarray of shape ``(n_steps + 1, n_sims)``
        Simulated price paths.  ``paths[0, :]`` is ``S0`` for every path.
    """
    validate_positive(S0, "S0")
    validate_positive(sigma, "sigma")
    validate_positive(T, "T")
    if n_steps < 1:
        raise ValueError(f"n_steps must be ≥ 1, got {n_steps}")
    if n_sims < 1:
        raise ValueError(f"n_sims must be ≥ 1, got {n_sims}")

    rng = np.random.default_rng(seed)

    dt = T / n_steps
    # Pre-compute the deterministic component once
    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Draw all random increments at once: shape (n_steps, n_sims)
    Z = rng.standard_normal((n_steps, n_sims))

    # Log-returns for each step
    log_returns = drift + diffusion * Z  # (n_steps, n_sims)

    # Cumulative sum of log-returns, then exponentiate
    log_paths = np.cumsum(log_returns, axis=0)  # (n_steps, n_sims)

    # Prepend row of zeros (log(S0/S0) = 0)
    log_paths = np.vstack([np.zeros((1, n_sims)), log_paths])

    paths: NDArray[np.float64] = S0 * np.exp(log_paths)
    return paths


def time_grid(T: float, n_steps: int) -> NDArray[np.float64]:
    """Return the evenly spaced time grid ``[0, dt, 2·dt, …, T]``.

    Parameters
    ----------
    T : float
        Time horizon in years.
    n_steps : int
        Number of discrete time steps.

    Returns
    -------
    ndarray of shape ``(n_steps + 1,)``
    """
    return np.linspace(0.0, T, n_steps + 1)


# ---------------------------------------------------------------------------
# Summary statistics on terminal prices
# ---------------------------------------------------------------------------

def terminal_stats(paths: NDArray[np.float64]) -> dict[str, float]:
    """Compute summary statistics for terminal (final row) prices.

    Returns a dict with keys:
    ``mean``, ``median``, ``std``, ``p5``, ``p95``, ``min``, ``max``.
    """
    terminal = paths[-1, :]
    return {
        "mean": float(np.mean(terminal)),
        "median": float(np.median(terminal)),
        "std": float(np.std(terminal, ddof=1)),
        "p5": float(np.percentile(terminal, 5)),
        "p95": float(np.percentile(terminal, 95)),
        "min": float(np.min(terminal)),
        "max": float(np.max(terminal)),
    }
