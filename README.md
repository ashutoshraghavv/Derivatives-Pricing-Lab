# 📈 Derivative Pricing Lab

A professional quantitative finance dashboard for simulating stock prices, pricing European options, and analysing option sensitivities — built as a portfolio project for actuarial science (CM2).

---

## ✨ Features

| Module | Description |
|--------|-------------|
| **GBM Simulator** | Simulate stock price paths using Geometric Brownian Motion with interactive charts and terminal price statistics |
| **Black-Scholes Engine** | Closed-form European call/put pricing with value decomposition and put-call parity verification |
| **Monte Carlo Pricing** | Risk-neutral simulation pricing with convergence diagnostics and comparison to analytical prices |
| **Greeks Dashboard** | Analytical Delta, Gamma, Vega, Theta, and Rho with interactive sensitivity charts |

### Key Highlights

- **Bloomberg-inspired UI** — dark professional theme with KPI cards, smooth gradients, and interactive Plotly charts
- **Clean architecture** — business logic fully separated from the Streamlit presentation layer
- **Fully tested** — unit tests covering put-call parity, MC convergence, Greek relationships, and validation
- **Type-hinted & documented** — production-quality Python with dataclasses, docstrings, and type annotations

---

## 📁 Project Structure

```
derivative-pricing-lab/
├── app.py                  # Streamlit application (UI layer)
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── src/                    # Core pricing modules
│   ├── __init__.py
│   ├── utils.py            # Shared data classes, validators, formatters
│   ├── gbm.py              # Geometric Brownian Motion simulator
│   ├── black_scholes.py    # Black-Scholes analytical pricing engine
│   ├── monte_carlo.py      # Monte Carlo option pricing engine
│   └── greeks.py           # Analytical Greeks calculation
│
├── assets/                 # Static assets (screenshots, images)
│   └── .gitkeep
│
└── tests/                  # Unit tests
    ├── __init__.py
    └── test_pricing.py     # Comprehensive pricing tests
```

---

## 🚀 Installation

### Prerequisites

- **Python 3.12+** (or 3.10+ should also work)
- **pip** package manager

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/derivative-pricing-lab.git
cd derivative-pricing-lab

# 2. Create a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
streamlit run app.py
```

The dashboard will open automatically at **http://localhost:8501**.

---

## 📖 Usage

### Sidebar Controls

All market parameters and simulation settings are configured in the sidebar:

| Parameter | Range | Default |
|-----------|-------|---------|
| Stock Price (S) | $1 – $10,000 | $100 |
| Strike Price (K) | $1 – $10,000 | $100 |
| Volatility (σ) | 1% – 150% | 20% |
| Risk-Free Rate (r) | 0% – 20% | 5% |
| Time to Maturity (T) | 0.01 – 5 years | 1 year |
| Simulations | 100 – 100,000 | 10,000 |
| Time Steps | 50 – 1,000 | 252 |

### Tabs

1. **🎲 GBM Simulator** — View simulated stock price paths and terminal price distribution
2. **📐 Black-Scholes** — See analytical option prices, intrinsic/time value decomposition, and price curves
3. **🎯 Monte Carlo** — Compare MC simulation estimates with BS analytical prices
4. **📊 Greeks** — Explore option sensitivities with summary table and interactive charts

---

## 🧪 Running Tests

```bash
# Install pytest (if not already installed)
pip install pytest

# Run all tests
python -m pytest tests/ -v
```

---

## 📸 Screenshots

> *Add screenshots of each tab here after running the application.*

| Tab | Screenshot |
|-----|-----------|
| GBM Simulator | *screenshot placeholder* |
| Black-Scholes | *screenshot placeholder* |
| Monte Carlo | *screenshot placeholder* |
| Greeks Dashboard | *screenshot placeholder* |

---

## 🔮 Future Enhancements

Potential additions for Version 2+:

- **Implied Volatility Calculator** — Newton-Raphson solver for market-implied vol
- **Volatility Surface** — 3D surface plot across strikes and maturities
- **American Options** — Binomial tree and Longstaff-Schwartz methods
- **Delta Hedging Simulator** — Interactive P&L simulation of delta-neutral strategies
- **Value at Risk (VaR)** — Historical and parametric VaR calculations
- **Portfolio Greeks** — Aggregate risk for multi-leg option strategies
- **Live Market Data** — Integration with Yahoo Finance or Bloomberg API
- **PDF Report Export** — Generate professional pricing reports

---

## 📚 Mathematical References

- Hull, J.C. — *Options, Futures, and Other Derivatives*
- Glasserman, P. — *Monte Carlo Methods in Financial Engineering*
- IFoA CM2 — *Financial Engineering and Loss Reserving* syllabus

---

## 📄 Licence

This project is released under the MIT Licence.

---

<p align="center">
  Built with ❤️ for actuarial science students studying CM2.
</p>
