"""
Homework 1 — Session 4: Yield Curve Modeling
Download Treasury par curve → bootstrap zero curve → derive forward curve.

All rates are continuously compounded.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import pandas_datareader as pdr

# =========================================================================
# DATA — swap in live FRED data on your machine
# =========================================================================
def get_par_curve_from_fred():
    """Download from FRED via pandas_datareader. Use on your local machine."""
    

    cols = ['DGS1MO','DGS3MO','DGS6MO','DGS1','DGS2','DGS3',
            'DGS5','DGS7','DGS10','DGS20','DGS30']
    treasury = pdr.DataReader(cols, 'fred', start='2021-09-01').dropna()
    curve_date = treasury.index[-4]
    par_yields = treasury.loc[curve_date, cols].values / 100.0
    return par_yields, curve_date





# =========================================================================
# BOOTSTRAP: par yields → zero rates (continuously compounded)
# =========================================================================
def bootstrap_zero_curve(maturities, par_yields):
    """
    Bootstrap continuously compounded zero rates from par yields.
    
    Short end (T <= 6M): direct conversion z(T) = ln(1 + c*T) / T
    Long end  (T > 6M):  solve sequentially from the par bond equation:
        1 = sum_{i<n} (c/2)*exp(-z(t_i)*t_i) + (c/2 + 1)*exp(-z(T)*T)
    """
    n = len(maturities)
    zero_rates = np.zeros(n)
    known_T, known_z = [], []

    for i in range(n):
        T, c = maturities[i], par_yields[i]

        if T <= 0.5 + 1e-9:
            z = np.log(1 + c * T) / T
            zero_rates[i] = z
            known_T.append(T); known_z.append(z)
            continue

        # Semi-annual coupon schedule
        coupon_times = np.arange(0.5, T + 1e-9, 0.5)
        if len(coupon_times) == 0 or abs(coupon_times[-1] - T) > 0.01:
            coupon_times = np.append(coupon_times, T)
        sc = c / 2.0

        # Interpolate known zero rates
        if len(known_T) >= 2:
            z_interp = CubicSpline(known_T, known_z, bc_type='natural')
        else:
            z_interp = lambda t, _T=known_T[:], _z=known_z[:]: np.interp(t, _T, _z)

        # PV of intermediate coupons
        pv = sum(sc * np.exp(-float(z_interp(tj)) * tj) 
                 for tj in coupon_times if tj < T - 1e-9)

        # Solve for z(T)
        z = -np.log((1.0 - pv) / (sc + 1.0)) / T
        zero_rates[i] = z
        known_T.append(T); known_z.append(z)

    return zero_rates


# =========================================================================
# FORWARD CURVE from zero rates
# =========================================================================
def build_forward_curve(maturities, zero_rates, fine_grid):
    """
    Compute the instantaneous forward curve f(0,T) from zero rates.
    
    Key idea: define g(T) = z(T)*T = -ln P(0,T).
    Then f(0,T) = g'(T) by equation (4.4).
    
    We fit a cubic spline to g(T) with clamped boundary conditions:
      - g'(0) = r_0 (the short rate)
      - g'(30) = discrete forward over the last interval
    This prevents endpoint artifacts.
    """
    gT = zero_rates * maturities

    # Add origin: g(0) = 0
    T_pts = np.concatenate([[0], maturities])
    g_pts = np.concatenate([[0], gT])

    # Boundary slopes
    r0 = zero_rates[0]
    fwd_last = (gT[-1] - gT[-2]) / (maturities[-1] - maturities[-2])

    g_spline = CubicSpline(T_pts, g_pts, bc_type=((1, r0), (1, fwd_last)))

    z_fine = g_spline(fine_grid) / fine_grid   # zero curve on fine grid
    f_fine = g_spline(fine_grid, 1)             # forward = g'(T)
    f_market = g_spline(maturities, 1)          # forward at market points

    return z_fine, f_fine, f_market, g_spline


def compute_discrete_forwards(maturities, zero_rates):
    """
    Discrete forward rates between adjacent market maturities.
    f(0, T1, T2) = [z(T2)*T2 - z(T1)*T1] / (T2 - T1)
    This is equation (4.9) from the lecture.
    """
    gT = zero_rates * maturities
    fwds = []
    for i in range(len(maturities) - 1):
        T1, T2 = maturities[i], maturities[i+1]
        fwds.append((gT[i+1] - gT[i]) / (T2 - T1))
    return fwds


# =========================================================================
# MAIN
# =========================================================================
if __name__ == "__main__":

    par_maturities = np.array([1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 20, 30])
    par_labels = ['1M','3M','6M','1Y','2Y','3Y','5Y','7Y','10Y','20Y','30Y']

    # Get data
    par_yields, curve_date = get_par_curve_from_fred()
    print(f"Curve date: {curve_date.strftime('%Y-%m-%d')}\n")

    # Step 1: Bootstrap zero curve
    market_zeros = bootstrap_zero_curve(par_maturities, par_yields)

    # Step 2: Build smooth forward curve
    fine = np.linspace(0.08, 30, 500)
    z_fine, f_fine, f_market, g_spline = build_forward_curve(
        par_maturities, market_zeros, fine)

    # Step 3: Discrete forwards
    disc_fwd = compute_discrete_forwards(par_maturities, market_zeros)

    # Step function arrays for plotting
    step_T, step_f = [], []
    for i in range(len(par_maturities) - 1):
        step_T.extend([par_maturities[i], par_maturities[i+1]])
        step_f.extend([disc_fwd[i], disc_fwd[i]])

    # =====================================================================
    # Print
    # =====================================================================
    print("=" * 62)
    print(f"{'Maturity':>10} {'Par Yield':>12} {'Zero Rate':>12} {'Fwd Rate':>12}")
    print("-" * 62)
    for lbl, T, c, z, f in zip(par_labels, par_maturities, par_yields,
                                market_zeros, f_market):
        print(f"{lbl:>10} {c*100:>11.4f}% {z*100:>11.4f}% {f*100:>11.4f}%")
    print("=" * 62)

    print("\nDiscrete forward rates:")
    for i in range(len(par_maturities) - 1):
        print(f"  [{par_labels[i]:>3s} -> {par_labels[i+1]:>3s}]  {disc_fwd[i]*100:.4f}%")

    # =====================================================================
    # Plot
    # =====================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    par_sp = CubicSpline(par_maturities, par_yields, bc_type='natural')
    ax.plot(fine, par_sp(fine)*100, '--', color='#1f77b4', lw=1, alpha=0.4)
    ax.plot(par_maturities, par_yields*100, 'o', color='#1f77b4', ms=8,
            label='Par curve (market)', zorder=5)
    ax.plot(par_maturities, market_zeros*100, 's', color='#2ca02c', ms=7,
            label='Zero rates (bootstrapped)', zorder=5)
    ax.plot(fine, z_fine*100, '-', color='#2ca02c', lw=2.5,
            label='Zero curve (spline)')
    ax.plot(fine, f_fine*100, '-', color='#d62728', lw=2,
            label='Instantaneous forward')
    # ax.plot(step_T, np.array(step_f)*100, '-', color='#ff7f0e', lw=1.5,
    #         alpha=0.6, label='Discrete forwards')
    ax.set_xlabel("Maturity (years)", fontsize=12)
    ax.set_ylabel("Rate (%)", fontsize=12)
    ax.set_title(
        f"US Treasury Yield Curves — {curve_date.strftime('%Y-%m-%d')}",
        fontsize=14, fontweight='bold')
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 31)

    plt.tight_layout()
    plt.savefig('yield_curves.png', dpi=150, bbox_inches='tight')
    print("\nSaved: yield_curves.png")