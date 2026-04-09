# Computational Finance Homework 4

Implementation of yield curve modeling and interest rate derivative pricing using three different affine term structure models.

## Homework Tasks

1. Download the Treasury par curve in Python. Calculate the zero curve and the forward curve from the par curve
2. Treasury STRIPS are bonds that are sold at a discount to their face value. The investor does not receive interest payments but is repaid the full face value when the bonds mature. That is, they mature at par. Simulate the price path of the following Treasury STRIP using at least 3 models: ![Strip](docs/image.png) Price a call option on the STRIP (K=100 (par), maturity date=1/1/2027)

## Overview

This project demonstrates understanding of:

- **Yield curve bootstrapping** from Treasury par yields
- **Affine term structure models** (Vasicek, CIR, Hull-White)
- **Model calibration** to market data using optimization
- **Monte Carlo simulation** for interest rate paths
- **Bond option pricing** via Monte Carlo discounting

## Quick Start

All scripts are self-contained and run end-to-end (bootstrap → calibrate → simulate → plot):

```bash
python3 src/hw.py          # HW1: yield curve bootstrap from FRED (requires live internet)
python3 src/vasicek.py     # HW3 Vasicek: calibrate, simulate STRIP paths, Monte Carlo option pricing
python3 src/CIR.py         # HW3 CIR: same workflow with CIR model
python3 src/Hull-White.py  # HW3 Hull-White: same workflow with Hull-White (arbitrage-free)
```

All scripts generate PNG visualizations saved to the `outputs/` directory.

## Project Structure

### HW1: Yield Curve Construction (`hw.py`)

Downloads live US Treasury par yields from FRED via `pandas_datareader`, bootstraps a zero curve, and derives an instantaneous forward curve via cubic spline on `g(T) = z(T)*T`.

**Bootstrap method:**
- Short end (T ≤ 6M): direct log conversion `z(T) = ln(1 + c*T) / T`
- Long end (T > 6M): sequential solution from par bond equation using cubic spline interpolation of known zeros

**Output:** `outputs/yield_curves.png` — par curve, zero curve, and instantaneous forward curve

### HW3: Interest Rate Model Pricing

Three models implemented with identical workflow: bootstrap → calibrate → simulate → price European call option on a STRIP.

#### Common Workflow

1. **Bootstrap** — convert par yields to continuously-compounded zero rates
2. **Model functions** — affine bond pricing: `P(r, τ) = exp(A(τ) - B(τ)*r)`
3. **Calibration** — fit model parameters to market zero curve
4. **Path simulation** — Euler-Maruyama discretization of short rate SDE
5. **Monte Carlo pricing** — 100k paths, price European call on STRIP (CUSIP 912803GP2, mat 02/15/2053, option expiry 01/01/2027)

#### Model Specifics

**Vasicek** (`vasicek.py`)
- Mean-reverting Ornstein-Uhlenbeck process: `dr = a(b - r)dt + σ dW`
- Calibrate `(a, b, σ, r0)` via SSE minimization
- Outputs: `outputs/hw3_vasicek_strip_paths.png`, `outputs/hw3_vasicek_expiry_mc_table.png`, `outputs/hw3_vasicek.png`

**CIR** (`CIR.py`)
- Cox-Ingersoll-Ross process: `dr = a(b - r)dt + σ√r dW`
- Enforces non-negativity via `max(r, 0)` floor in discretization
- Validates Feller condition `2ab/σ² ≥ 1` for guarantee of strictly positive rates
- Calibrate `(a, b, σ, r0)` via SSE minimization
- Outputs: `outputs/hw3_cir_strip_paths.png`, `outputs/hw3_cir_expiry_mc_table.png`, `outputs/hw3_cir.png`

**Hull-White** (`Hull-White.py`)
- Arbitrage-free model: `dr = (β(t) - αr)dt + σ dW`
- Time-dependent drift `β(t)` derived from market forward curve (eq 4.64), guarantees exact fit
- No calibration needed — fits market curve by construction
- Uses market curve spline for bond pricing
- Outputs: `outputs/hw3_hw_strip_paths.png`, `outputs/hw3_hw_expiry_mc_table.png`, `outputs/hw3_hw.png`

**Option Pricing Parameters:**
- Two strike cases: K = $100 (par) and K = current STRIP price (ATM)
- 100,000 Monte Carlo paths
- Discount factor: `exp(-∫r dt)` over option life
- Results include call price, standard error, 95% confidence interval, and probability ITM

## Dependencies

```
numpy
pandas
scipy
matplotlib
pandas_datareader  (only for hw.py)
```

Install via:
```bash
pip install numpy pandas scipy matplotlib pandas_datareader
```

## Key Implementation Details

### Bootstrap Zero Curve

Semi-annual coupon schedule. Uses cubic spline interpolation for unknown zero rates (long end), direct log conversion for short end.

### Affine Models

All three models use the general form:
- Bond price: `P(t, T) = exp(A(t,T) - B(t,T)*r_t)`
- Zero rate: `z(T) = (B(T)*r_0 - A(T)) / T`

Model-specific `A` and `B` coefficients differ based on model dynamics.

### Monte Carlo

- Paths: 100,000
- Time steps: ceil(T_option * 252) (daily discretization)
- Random seed: 123 (reproducible results)
- Discount: Analytical integral `exp(-∫r dt)` computed via Riemann sum

## Results

Each model outputs:
1. **STRIP price paths** — 20 sample paths showing bond price evolution
2. **Expiry distribution** — histogram of STRIP prices at option expiry with strike lines
3. **Option pricing table** — call prices, probabilities ITM, standard errors, confidence intervals for both strikes
4. **Dashboard** — 2×2 plot showing rate paths, bond price paths, expiry distribution, and model calibration

## Course Context

This work demonstrates the application of computational finance concepts from a quantitative fixed income course, specifically:
- Continuous-time interest rate models
- Affine term structure theory
- Numerical methods (bootstrapping, optimization, Monte Carlo)
- Bond and derivative pricing
