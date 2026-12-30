"""
Visualization module — Institutional Dark Terminal Plotly Chart Builders.

All chart-generation logic lives here, keeping the Streamlit UI layer
(app.py) free of Plotly construction details. Every function returns a
fully-configured ``go.Figure`` matching Bloomberg / TradingView / Aladdin dark aesthetics.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from scipy.stats import gaussian_kde

from src.greeks import compute_greeks
from src.monte_carlo import MCResult
from src.utils import MarketParams, OptionType


# ═══════════════════════════════════════════════════════════════════════════
# Institutional Dark Terminal Theme Settings
# ═══════════════════════════════════════════════════════════════════════════

C_BG_PLOT = "#0d1b2e"         # Dark charcoal panel background
C_TEXT_MAIN = "#f8fafc"       # Bright white font
C_TEXT_MUTED = "#94a3b8"      # Slate secondary font
C_GRID = "rgba(255, 255, 255, 0.06)" # Subtle dark gridline

C_CYAN = "#00e5ff"            # Primary terminal cyan
C_BLUE = "#3b82f6"            # Professional accent blue
C_AMBER = "#f59e0b"           # Warning / Median gold
C_EMERALD = "#10b981"         # Benchmark / Call green
C_ROSE = "#f43f5e"            # Put / Red highlight
C_PURPLE = "#a855f7"          # Gamma purple

C_BAND_OUTER = "rgba(59, 130, 246, 0.12)"
C_BAND_INNER = "rgba(0, 229, 255, 0.22)"

_BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=C_BG_PLOT,
    font=dict(family="Inter, -apple-system, sans-serif", size=11, color=C_TEXT_MUTED),
    margin=dict(l=48, r=20, t=36, b=36),
    hoverlabel=dict(
        bgcolor="#1e293b",
        bordercolor="#334155",
        font_size=12,
        font_color="#f8fafc",
    ),
    xaxis=dict(
        gridcolor=C_GRID,
        zeroline=False,
        linecolor="#1e293b",
        linewidth=1,
        tickfont=dict(size=10, color=C_TEXT_MUTED),
        title_font=dict(size=11, color=C_TEXT_MAIN),
    ),
    yaxis=dict(
        gridcolor=C_GRID,
        zeroline=False,
        linecolor="#1e293b",
        linewidth=1,
        tickfont=dict(size=10, color=C_TEXT_MUTED),
        title_font=dict(size=11, color=C_TEXT_MAIN),
    ),
    title_font=dict(size=13, color=C_TEXT_MAIN),
    legend=dict(
        font=dict(size=10, color=C_TEXT_MUTED),
        bgcolor="rgba(13, 27, 46, 0.8)",
        bordercolor="#1e293b",
        borderwidth=1,
    ),
    showlegend=True,
)


def _fig(**layout_overrides: object) -> go.Figure:
    """Create a new Figure with the institutional layout applied."""
    fig = go.Figure()
    fig.update_layout(**{**_BASE_LAYOUT, **layout_overrides})
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Module 1 — GBM charts
# ═══════════════════════════════════════════════════════════════════════════

def gbm_confidence_band_chart(
    t_grid: NDArray[np.float64],
    paths: NDArray[np.float64],
    S0: float,
) -> go.Figure:
    """GBM simulation displayed as confidence bands with dark terminal styling."""
    median = np.median(paths, axis=1)
    p5 = np.percentile(paths, 5, axis=1)
    p25 = np.percentile(paths, 25, axis=1)
    p75 = np.percentile(paths, 75, axis=1)
    p95 = np.percentile(paths, 95, axis=1)

    fig = _fig(
        title="Price Evolution Simulation  —  Quantile Bands",
        xaxis_title="Time (years)",
        yaxis_title="Price ($)",
        showlegend=True,
        height=380,
    )

    # Outer band: 5–95 %
    fig.add_trace(go.Scatter(
        x=t_grid, y=p95,
        mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=t_grid, y=p5,
        mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=C_BAND_OUTER,
        name="5th–95th Percentile",
    ))

    # Inner band: 25–75 %
    fig.add_trace(go.Scatter(
        x=t_grid, y=p75,
        mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=t_grid, y=p25,
        mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor=C_BAND_INNER,
        name="25th–75th Percentile",
    ))

    # Median path
    fig.add_trace(go.Scatter(
        x=t_grid, y=median,
        mode="lines",
        line=dict(color=C_CYAN, width=2),
        name="Median Trajectory",
        hovertemplate="t = %{x:.2f}y<br>Median = $%{y:.2f}<extra></extra>",
    ))

    # Annotations
    fig.add_annotation(
        x=t_grid[0], y=S0,
        text=f"S₀ = ${S0:,.2f}",
        showarrow=True, arrowhead=2, arrowcolor=C_TEXT_MUTED,
        font=dict(size=10, color=C_TEXT_MUTED),
        ax=-40, ay=-25,
    )
    terminal_median = float(median[-1])
    fig.add_annotation(
        x=t_grid[-1], y=terminal_median,
        text=f"Median S_T = ${terminal_median:,.2f}",
        showarrow=True, arrowhead=2, arrowcolor=C_CYAN,
        font=dict(size=10, color=C_CYAN),
        ax=10, ay=-30,
    )

    fig.update_layout(
        legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"),
    )
    return fig


def terminal_distribution_chart(
    terminal_prices: NDArray[np.float64],
    stats: dict[str, float],
) -> go.Figure:
    """Terminal price histogram with KDE density overlay."""
    fig = _fig(
        title="Terminal Price Distribution",
        xaxis_title="Terminal Price ($)",
        yaxis_title="Probability Density",
        height=380,
        showlegend=True,
    )

    fig.add_trace(go.Histogram(
        x=terminal_prices,
        nbinsx=60,
        histnorm="probability density",
        marker=dict(
            color="rgba(59, 130, 246, 0.35)",
            line=dict(color="rgba(59, 130, 246, 0.8)", width=0.5),
        ),
        name="Distribution",
        hovertemplate="Price ≈ $%{x:.1f}<br>Density = %{y:.4f}<extra></extra>",
    ))

    # KDE overlay
    try:
        kde = gaussian_kde(terminal_prices)
        x_kde = np.linspace(float(np.min(terminal_prices)), float(np.max(terminal_prices)), 300)
        y_kde = kde(x_kde)
        fig.add_trace(go.Scatter(
            x=x_kde, y=y_kde,
            mode="lines",
            line=dict(color=C_CYAN, width=2),
            name="KDE Density",
        ))
    except Exception:
        pass

    # Statistical markers
    fig.add_vline(x=stats["mean"], line=dict(color=C_AMBER, width=1.5, dash="dash"),
                  annotation_text=f"Mean = ${stats['mean']:,.2f}", annotation_font=dict(size=9, color=C_AMBER), annotation_position="top")
    fig.add_vline(x=stats["median"], line=dict(color=C_CYAN, width=1.5, dash="solid"),
                  annotation_text=f"Median = ${stats['median']:,.2f}", annotation_font=dict(size=9, color=C_CYAN), annotation_position="bottom")
    fig.add_vline(x=stats["p5"], line=dict(color=C_ROSE, width=1, dash="dot"),
                  annotation_text="P5", annotation_font=dict(size=9, color=C_ROSE))
    fig.add_vline(x=stats["p95"], line=dict(color=C_EMERALD, width=1, dash="dot"),
                  annotation_text="P95", annotation_font=dict(size=9, color=C_EMERALD))

    fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Module 2 — Black-Scholes charts
# ═══════════════════════════════════════════════════════════════════════════

def bs_price_curve_chart(
    spot_range: NDArray[np.float64],
    call_prices: list[float],
    put_prices: list[float],
    K: float,
    S: float,
) -> go.Figure:
    """Black-Scholes price curves for Call / Put vs Intrinsic values."""
    fig = _fig(
        title="Option Price Profile vs Spot Price",
        xaxis_title="Underlying Spot Price ($)",
        yaxis_title="Option Valuation ($)",
        height=380,
    )

    # Call & Put
    fig.add_trace(go.Scatter(
        x=spot_range, y=call_prices,
        mode="lines", name="Call Value",
        line=dict(color=C_EMERALD, width=2),
        hovertemplate="S = $%{x:.1f}<br>Call = $%{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=spot_range, y=put_prices,
        mode="lines", name="Put Value",
        line=dict(color=C_ROSE, width=2),
        hovertemplate="S = $%{x:.1f}<br>Put = $%{y:.4f}<extra></extra>",
    ))

    # Intrinsic lines
    fig.add_trace(go.Scatter(
        x=spot_range, y=np.maximum(spot_range - K, 0),
        mode="lines", name="Call Intrinsic",
        line=dict(color=C_EMERALD, width=1, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=spot_range, y=np.maximum(K - spot_range, 0),
        mode="lines", name="Put Intrinsic",
        line=dict(color=C_ROSE, width=1, dash="dot"),
    ))

    # Current spot line
    fig.add_vline(
        x=S, line=dict(color=C_AMBER, width=1.5, dash="dash"),
        annotation_text=f"Current S = ${S:,.0f}",
        annotation_font=dict(size=10, color=C_AMBER),
    )

    fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Module 3 — Monte Carlo charts
# ═══════════════════════════════════════════════════════════════════════════

def mc_payoff_distribution_chart(
    mc_result: MCResult,
    option_label: str,
) -> go.Figure:
    """Payoff distribution histogram."""
    payoffs = mc_result.payoffs
    mean_pf = float(np.mean(payoffs))
    median_pf = float(np.median(payoffs))

    fig = _fig(
        title=f"{option_label} Simulated Payoff Distribution",
        xaxis_title="Payoff at Expiry ($)",
        yaxis_title="Frequency",
        height=360,
    )

    fig.add_trace(go.Histogram(
        x=payoffs,
        nbinsx=70,
        marker=dict(
            color="rgba(0, 229, 255, 0.3)",
            line=dict(color="rgba(0, 229, 255, 0.8)", width=0.5),
        ),
        name="Payoffs",
        hovertemplate="Payoff ≈ $%{x:.2f}<br>Count = %{y}<extra></extra>",
    ))

    fig.add_vline(x=mean_pf, line=dict(color=C_AMBER, width=1.5, dash="dash"),
                  annotation_text=f"Mean = ${mean_pf:.2f}",
                  annotation_font=dict(size=9, color=C_AMBER))
    fig.add_vline(x=median_pf, line=dict(color=C_CYAN, width=1.5, dash="solid"),
                  annotation_text=f"Median = ${median_pf:.2f}",
                  annotation_font=dict(size=9, color=C_CYAN),
                  annotation_position="bottom")

    fig.update_layout(showlegend=False)
    return fig


def mc_convergence_chart(
    mc_result: MCResult,
    bs_benchmark: float,
    n_sims: int,
) -> go.Figure:
    """Monte Carlo convergence plot showing running estimate vs BS benchmark."""
    step = max(1, n_sims // 2000)
    idx = np.arange(0, n_sims, step)
    conv = mc_result.convergence_prices[idx]
    x_idx = idx + 1
    final_mc = mc_result.price

    fig = _fig(
        title="Monte Carlo Price Convergence Trajectory",
        xaxis_title="Number of Simulations (N)",
        yaxis_title="Estimated Option Price ($)",
        height=360,
    )

    fig.add_trace(go.Scatter(
        x=x_idx, y=conv,
        mode="lines",
        line=dict(color=C_CYAN, width=1.5),
        name="Running MC Estimate",
        hovertemplate="N = %{x:,}<br>MC Price = $%{y:.4f}<extra></extra>",
    ))

    fig.add_hline(
        y=bs_benchmark,
        line=dict(color=C_EMERALD, width=1.5, dash="dash"),
        annotation_text=f"Black-Scholes Benchmark = ${bs_benchmark:.4f}",
        annotation_font=dict(size=10, color=C_EMERALD),
    )

    fig.add_hline(
        y=final_mc,
        line=dict(color=C_AMBER, width=1, dash="dot"),
        annotation_text=f"Final MC = ${final_mc:.4f}",
        annotation_font=dict(size=9, color=C_AMBER),
        annotation_position="bottom right",
    )

    fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0.5, xanchor="center"))
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# Module 4 — Greeks charts & Sensitivity Matrix
# ═══════════════════════════════════════════════════════════════════════════

def _greek_profile_chart(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    title: str,
    x_label: str,
    y_label: str,
    current_x: float,
    current_y: float,
    color: str = C_CYAN,
    strike: float | None = None,
) -> go.Figure:
    """Reusable dark terminal Greek sensitivity profile chart."""
    fig = _fig(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=320,
        showlegend=False,
    )

    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor="rgba(0, 229, 255, 0.06)",
        hovertemplate=f"{x_label} = %{{x:.2f}}<br>{y_label} = %{{y:.6f}}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=[current_x], y=[current_y],
        mode="markers",
        marker=dict(color=C_ROSE, size=8, symbol="circle", line=dict(color="#ffffff", width=1.5)),
        hovertemplate=f"Current {y_label}: {current_y:.6f}<extra></extra>",
    ))

    if strike is not None:
        fig.add_vline(
            x=strike, line=dict(color=C_TEXT_MUTED, width=1, dash="dot"),
            annotation_text=f"K = ${strike:,.0f}", annotation_font=dict(size=9, color=C_TEXT_MUTED),
        )

    return fig


def delta_profile_chart(
    spot: NDArray[np.float64],
    delta: NDArray[np.float64],
    S: float,
    current_delta: float,
    K: float,
) -> go.Figure:
    return _greek_profile_chart(
        spot, delta, title="Delta (Δ) Sensitivity Profile", x_label="Spot Price ($)", y_label="Delta",
        current_x=S, current_y=current_delta, color=C_EMERALD, strike=K,
    )


def gamma_profile_chart(
    spot: NDArray[np.float64],
    gamma: NDArray[np.float64],
    S: float,
    current_gamma: float,
    K: float,
) -> go.Figure:
    return _greek_profile_chart(
        spot, gamma, title="Gamma (Γ) Convexity Profile", x_label="Spot Price ($)", y_label="Gamma",
        current_x=S, current_y=current_gamma, color=C_PURPLE, strike=K,
    )


def vega_profile_chart(
    vol: NDArray[np.float64],
    vega: NDArray[np.float64],
    current_vol: float,
    current_vega: float,
) -> go.Figure:
    return _greek_profile_chart(
        vol * 100, vega, title="Vega (ν) Volatility Profile", x_label="Volatility (%)", y_label="Vega",
        current_x=current_vol * 100, current_y=current_vega, color=C_BLUE,
    )


def greeks_sensitivity_matrix_chart(
    params: MarketParams,
    option_type: OptionType,
) -> go.Figure:
    """Sensitivity Heatmap: Option Delta across Spot Prices & Volatilities."""
    spots = np.linspace(params.S * 0.7, params.S * 1.3, 11)
    vols = np.linspace(max(0.05, params.sigma * 0.5), min(1.0, params.sigma * 1.5), 11)

    z_delta = np.zeros((len(vols), len(spots)))
    for j, v in enumerate(vols):
        for i, s in enumerate(spots):
            p = MarketParams(S=float(s), K=params.K, r=params.r, sigma=float(v), T=params.T)
            z_delta[j, i] = compute_greeks(p, option_type).delta

    fig = _fig(
        title="Risk Surface: Delta (Δ) Matrix across Spot & Volatility",
        xaxis_title="Underlying Spot Price ($)",
        yaxis_title="Volatility (σ %)",
        height=360,
    )

    fig.add_trace(go.Heatmap(
        z=z_delta,
        x=spots,
        y=vols * 100,
        colorscale="Blues",
        hovertemplate="Spot = $%{x:.1f}<br>Vol = %{y:.1f}%<br>Delta = %{z:.4f}<extra></extra>",
        colorbar=dict(title="Delta", tickfont=dict(size=10, color=C_TEXT_MUTED)),
    ))

    return fig
