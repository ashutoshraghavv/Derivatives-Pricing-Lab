<div align="center">

# Derivative Pricing Lab

**Quantitative research for option valuation, stochastic simulation and risk analysis.**

A modular Python application for exploring European option pricing, risk-neutral asset dynamics, Monte Carlo estimation and option sensitivities.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NumPy](https://img.shields.io/badge/Numerics-NumPy-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Plotly](https://img.shields.io/badge/Charts-Plotly-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/python/)

</div>

---

## Overview

Derivative Pricing Lab is an interactive quantitative finance application for studying the valuation and risk characteristics of European options.

The application brings together analytical pricing, stochastic modelling and simulation-based estimation in one interface. Users can change market assumptions and simulation settings, observe how valuations respond, and examine the behaviour of the underlying models through interactive charts and diagnostic tables.

The project is structured to separate the Streamlit presentation layer from the numerical methods implemented in reusable Python modules.

![Derivative Pricing Lab dashboard](assets/screenshots/dashboard.png)

*Dashboard overview: option valuation, simulated terminal-price distribution and hedge sensitivity.*

## Analytical workspaces

| Workspace | What it covers |
|---|---|
| **Dashboard** | Consolidated option valuations and risk measures, with an option-price profile, simulated terminal-price distribution and delta sensitivity chart. |
| **Stochastic Price Dynamics (GBM)** | Simulated asset-price paths, percentile bands, terminal-price distribution and summary statistics. |
| **Black–Scholes Valuation** | European call and put prices, \(d_1\) and \(d_2\), intrinsic/time-value decomposition, pricing curves, model assumptions and put–call parity. |
| **Monte Carlo Simulation** | Risk-neutral option valuation, simulated payoff distribution, convergence behaviour, standard error and confidence-interval diagnostics. |
| **Sensitivity & Risk Measures** | Delta, Gamma, Vega, Theta and Rho, including a sensitivity heatmap and profiles across spot price and volatility. |

### Application screenshots

The following screenshots are intended to show the main analytical workspaces. Save them in `assets/screenshots/` using these exact filenames.

<details>
<summary>Stochastic Price Dynamics (GBM)</summary>

![GBM workspace](assets/screenshots/gbm.png)
</details>

<details>
<summary>Black–Scholes Valuation</summary>

![Black–Scholes workspace](assets/screenshots/black-scholes.png)
</details>

<details>
<summary>Monte Carlo Simulation</summary>

![Monte Carlo workspace](assets/screenshots/monte-carlo.png)
</details>

<details>
<summary>Sensitivity & Risk Measures</summary>

![Greeks workspace](assets/screenshots/greeks.png)
</details>

### Key capabilities

- **Interactive market inputs:** update spot price, strike, volatility, risk-free rate and time to maturity.
- **Simulation controls:** choose the number of simulations and the number of time steps used by the GBM path simulator.
- **Analytical and numerical comparison:** compare Monte Carlo estimates with the Black–Scholes benchmark.
- **Risk interpretation:** inspect the first- and second-order sensitivities of option values.
- **Reproducible calculations:** simulation routines accept random seeds; the application uses a fixed seed for its displayed simulations.
- **Modular design:** pricing, simulation, validation and chart-building logic are kept outside the main Streamlit interface.

## Model methodology

This section summarises the mathematical methods implemented in the project. The application is intended as an educational and analytical tool; the assumptions and limitations below should be kept in mind when interpreting outputs.

### 1. Geometric Brownian Motion

The underlying asset price is modelled using the stochastic differential equation:

\[
dS_t = \mu S_t\,dt + \sigma S_t\,dW_t
\]

The exact lognormal solution over a time increment \(\Delta t\) is:

\[
S_{t+\Delta t}
=
S_t\exp\left[
\left(\mu-\frac{1}{2}\sigma^2\right)\Delta t
+\sigma\sqrt{\Delta t}\,Z
\right],
\qquad Z\sim N(0,1)
\]

The GBM workspace uses the risk-free rate as the drift, corresponding to risk-neutral dynamics:

\[
\mu = r
\]

It generates multiple sample paths and summarises the distribution of terminal prices using the mean, median, standard deviation and selected percentiles.

### 2. Black–Scholes pricing

The analytical engine calculates prices for European call and put options under the standard Black–Scholes assumptions.

For a non-dividend-paying underlying:

\[
C = S_0N(d_1)-Ke^{-rT}N(d_2)
\]

\[
P = Ke^{-rT}N(-d_2)-S_0N(-d_1)
\]

where:

\[
d_1 =
\frac{\ln(S_0/K)+(r+\frac{1}{2}\sigma^2)T}
{\sigma\sqrt{T}},
\qquad
d_2=d_1-\sigma\sqrt{T}
\]

The application also separates each option price into intrinsic value and time value, plots option values against the underlying spot price, and checks put–call parity:

\[
C-P=S_0-Ke^{-rT}
\]

### 3. Monte Carlo option pricing

The Monte Carlo engine estimates the value of a European option by simulating terminal underlying prices under the risk-neutral measure and discounting the resulting payoffs.

For a call option:

\[
C_0=e^{-rT}\mathbb{E}^{\mathbb Q}
\left[\max(S_T-K,0)\right]
\]

The expectation is approximated by the sample mean of discounted simulated payoffs:

\[
\widehat{C}_0 =
\frac{e^{-rT}}{N}
\sum_{i=1}^{N}\max(S_T^{(i)}-K,0)
\]

The implementation calculates the standard error of the estimate and tracks the running mean to visualise convergence. The Monte Carlo engine samples the exact lognormal terminal distribution; it does not need to generate a full time-step path for this European-option payoff.

### 4. Option Greeks

The Greeks quantify how the Black–Scholes option value responds to changes in model inputs:

| Greek | Sensitivity | Interpretation |
|---|---|---|
| **Delta (\(\Delta\))** | \(\partial V/\partial S\) | First-order sensitivity to the underlying spot price. |
| **Gamma (\(\Gamma\))** | \(\partial^2 V/\partial S^2\) | Sensitivity of Delta to changes in the underlying price. |
| **Vega (\(\nu\))** | \(\partial V/\partial \sigma\) | Sensitivity to volatility. |
| **Theta (\(\Theta\))** | Time sensitivity | Change in option value as time passes. |
| **Rho (\(\rho\))** | \(\partial V/\partial r\) | Sensitivity to the risk-free interest rate. |

In the implementation, Vega and Rho are expressed per one-percentage-point change, while Theta is expressed per calendar day.

The Greeks workspace visualises the sensitivity of Delta and Gamma across spot prices, Vega across volatility levels, and a two-dimensional sensitivity matrix.

## Interactive parameters

The horizontal control bar applies a common set of market assumptions across the workspaces.

| Parameter | Description | Available range / choices | Default |
|---|---|---:|---:|
| Spot (\(S\)) | Current underlying price | 1–10,000 | 100 |
| Strike (\(K\)) | Option strike price | 1–10,000 | 100 |
| Volatility (\(\sigma\)) | Annualised volatility | 1%–150% | 20% |
| Rate (\(r\)) | Continuously compounded risk-free rate | 0%–20% | 5% |
| Tenor (\(T\)) | Time to maturity, in years | 0.01–5 years | 1 year |
| Simulations | Number of Monte Carlo / GBM simulations | 1,000; 5,000; 10,000; 50,000; 100,000 | 10,000 |
| Steps | Number of time steps for GBM paths | 50; 100; 252; 500 | 252 |

The **Steps** setting controls the discretisation of the GBM path simulation. The Monte Carlo pricing engine instead samples terminal prices directly from the risk-neutral lognormal distribution.

All displayed prices use a dollar-denominated presentation convention; the application does not currently provide currency conversion or live market data.

## Technology stack

| Component | Technology | Role |
|---|---|---|
| Application interface | Streamlit | Interactive web application and controls |
| Numerical computing | NumPy | Vectorised calculations and random simulation |
| Data handling | pandas | Tabular valuation and diagnostic outputs |
| Statistical functions | SciPy | Normal distribution functions and statistical calculations |
| Visualisation | Plotly | Interactive charts and sensitivity visualisations |
| Testing | pytest | Unit tests for core numerical functionality |

## Project architecture

```text
derivative-pricing-lab/
│
├── app.py                       # Streamlit application and presentation layer
├── requirements.txt             # Runtime dependencies
├── README.md
│
├── .streamlit/
│   └── config.toml              # Streamlit theme configuration
│
├── assets/
│   ├── dpl-icon.png             # Application favicon
│   └── screenshots/             # README application screenshots
│
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Market parameters, validation and formatting
│   ├── gbm.py                   # Geometric Brownian Motion simulation
│   ├── black_scholes.py         # Analytical European option pricing
│   ├── monte_carlo.py           # Risk-neutral Monte Carlo pricing
│   ├── greeks.py                # Analytical Greeks and sensitivity profiles
│   └── visualizations.py        # Plotly chart builders and styling
│
└── tests/
    ├── __init__.py
    └── test_pricing.py          # Unit tests for numerical modules
```

## Installation and setup

### Prerequisites

- Python 3.10 or later
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/ashutoshraghavv/Derivatives-Pricing-Lab.git
cd Derivatives-Pricing-Lab
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts in the current terminal session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Streamlit will start the application locally. Open the URL shown in the terminal (typically `http://localhost:8501`).

## Running the tests

The test suite uses `pytest`. Install it if it is not already available in your environment:

```bash
pip install pytest
```

Run the tests from the project root:

```bash
python -m pytest tests/ -v
```

The current tests cover input validation, GBM path generation and summary statistics, Black–Scholes pricing and put–call parity, Monte Carlo convergence, and relationships between option Greeks.

## Modelling assumptions and scope

The current implementation focuses on standard European options and deliberately uses a compact set of assumptions:

- The underlying follows Geometric Brownian Motion.
- The risk-free rate and volatility are constant over the option's life.
- The Black–Scholes implementation assumes a non-dividend-paying underlying.
- The options are European-style and are exercised only at maturity.
- The model assumes frictionless markets and continuous trading.
- The application uses risk-neutral drift for its GBM and Monte Carlo pricing demonstrations.
- The current interface presents call-option Greeks and a European call Monte Carlo comparison, while the underlying pricing functions support both calls and puts.

These assumptions make the models useful for learning, experimentation and model comparison, but they do not capture every feature of traded options or real-world markets. Outputs should not be interpreted as investment recommendations or executable market quotes.


## References

- Hull, J. C. — *Options, Futures, and Other Derivatives*.
- Glasserman, P. — *Monte Carlo Methods in Financial Engineering*.
- ActEd — *CM2: Financial Engineering and Loss Reserving*.

---

<div align="center">

**Derivative Pricing Lab**

*An independent project exploring quantitative finance, financial engineering and actuarial modelling.*

</div>
