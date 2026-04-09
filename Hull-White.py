"""
HW3 — Hull-White Model: Simulate STRIP price paths + price call option via Monte Carlo

STRIP: CUSIP 912803GP2, maturity 02/15/2053, face = $100
Option: European call, expiry 01/01/2027
  - Case 1: K = $100 (literal par strike)
  - Case 2: K = current STRIP price (ATM)
Curve date: 2026-03-31

Hull-White is arbitrage-free: dr = (beta(t) - alpha*r)dt + sigma*dW
beta(t) is derived from the market curve (eq 4.64), guaranteeing exact fit.
"""

import numpy as np
from datetime import date
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

# =========================================================================
# 1. BOOTSTRAP ZERO CURVE FROM HW1
# =========================================================================
par_maturities = np.array([1/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 20, 30])
par_yields = np.array([3.74, 3.70, 3.72, 3.68, 3.79, 3.81, 3.92, 4.11, 4.30, 4.88, 4.88]) / 100.0
par_labels = ['1M','3M','6M','1Y','2Y','3Y','5Y','7Y','10Y','20Y','30Y']

def bootstrap_zero_curve(maturities, par_yields):
    n = len(maturities)
    zero_rates = np.zeros(n)
    known_T, known_z = [], []
    for i in range(n):
        T, c = maturities[i], par_yields[i]
        if T <= 0.5 + 1e-9:
            z = np.log(1 + c * T) / T
            zero_rates[i] = z; known_T.append(T); known_z.append(z)
            continue
        coupon_times = np.arange(0.5, T + 1e-9, 0.5)
        if len(coupon_times) == 0 or abs(coupon_times[-1] - T) > 0.01:
            coupon_times = np.append(coupon_times, T)
        sc = c / 2.0
        if len(known_T) >= 2:
            z_interp = CubicSpline(known_T, known_z, bc_type='natural')
        else:
            z_interp = lambda t, _T=known_T[:], _z=known_z[:]: np.interp(t, _T, _z)
        pv = sum(sc * np.exp(-float(z_interp(tj)) * tj)
                 for tj in coupon_times if tj < T - 1e-9)
        z = -np.log((1.0 - pv) / (sc + 1.0)) / T
        zero_rates[i] = z; known_T.append(T); known_z.append(z)
    return zero_rates

market_zeros = bootstrap_zero_curve(par_maturities, par_yields)

# =========================================================================
# 2. MARKET CURVE INFRASTRUCTURE
# =========================================================================
gT_mkt = market_zeros * par_maturities
r0_mkt = market_zeros[0]
fwd_last = (gT_mkt[-1] - gT_mkt[-2]) / (par_maturities[-1] - par_maturities[-2])
T_knots = np.concatenate([[0], par_maturities])
g_knots = np.concatenate([[0], gT_mkt])
g_mkt_spline = CubicSpline(T_knots, g_knots, bc_type=((1, r0_mkt), (1, fwd_last)))

def P_market(T):
    T = float(T)
    return 1.0 if T < 1e-10 else float(np.exp(-g_mkt_spline(T)))

def f_market(T):
    return float(g_mkt_spline(T, 1))

def f_market_deriv(T):
    return float(g_mkt_spline(T, 2))

# =========================================================================
# 3. HULL-WHITE FUNCTIONS
# =========================================================================
def hw_B(alpha, tau):
    return (1 - np.exp(-alpha * tau)) / alpha

def hw_beta(alpha, sigma, T):
    """Time-dependent drift from eq (4.64)."""
    T = float(T)
    return sigma**2 / 2 * (1 - np.exp(-2 * alpha * T)) + f_market_deriv(T) + alpha * f_market(T)

def hw_A(alpha, sigma, t, T):
    """
    Hull-White A(t,T) ensuring exact market fit (Brigo & Mercurio formula):
    A(t,T) = ln(P_mkt(0,T)/P_mkt(0,t)) + B(tau)*f(0,t)
             - (sigma^2/(4*alpha))*B(tau)^2*(1 - exp(-2*alpha*t))
    """
    t, T = float(t), float(T)
    tau = T - t
    B = hw_B(alpha, tau)
    f0t = f_market(t) if t > 1e-10 else r0_mkt
    P0T = P_market(T)
    P0t = P_market(t) if t > 1e-10 else 1.0
    log_ratio = np.log(P0T / P0t)
    vol_adj = (sigma**2 / (4 * alpha)) * B**2 * (1 - np.exp(-2 * alpha * t))
    return log_ratio + B * f0t - vol_adj

def hw_price(alpha, sigma, r, t, T):
    """Hull-White bond price P(t,T,r) per unit face."""
    tau = T - t
    B = hw_B(alpha, tau)
    A = hw_A(alpha, sigma, t, T)
    return np.exp(A - B * r)

def hw_zero_rate(alpha, sigma, T):
    """Model zero rate at t=0 (matches market exactly)."""
    T = float(T)
    B = hw_B(alpha, T)
    A = hw_A(alpha, sigma, 0, T)
    return (B * r0_mkt - A) / T

# =========================================================================
# 4. PARAMETERS
# =========================================================================
alpha = 0.074211   # mean reversion speed (same as Vasicek calibration)
sigma = 0.001      # 0.10% volatility (matching Vasicek calibration)

print("Hull-White parameters:")
print(f"  alpha = {alpha:.6f}")
print(f"  sigma = {sigma*100:.2f}%")
print(f"  r0    = {r0_mkt*100:.4f}% (from market curve)\n")

print("Market fit verification:")
print(f"{'Maturity':>10} {'Market':>10} {'HW Model':>10} {'Err(bp)':>10}")
for lbl, T, zm in zip(par_labels, par_maturities, market_zeros):
    zhw = hw_zero_rate(alpha, sigma, T)
    print(f"{lbl:>10} {zm*100:>9.4f}% {zhw*100:>9.4f}% {(zhw-zm)*10000:>+9.4f}")

# =========================================================================
# 5. DATES
# =========================================================================
d_curve = date(2026, 3, 31)
d_strip = date(2053, 2, 15)
d_option = date(2027, 1, 1)
T_strip = (d_strip - d_curve).days / 365.25
T_option = (d_option - d_curve).days / 365.25
P_now = P_market(T_strip)

print(f"\nT_strip  = {T_strip:.4f} yrs")
print(f"T_option = {T_option:.4f} yrs")
print(f"Current STRIP price = ${P_now*100:.4f} (per $100 face)")

# =========================================================================
# 6. SIMULATE PRICE PATHS
# =========================================================================
N_plot = 20
N_steps_plot = 500
dt_plot = T_strip / N_steps_plot
t_grid = np.linspace(0, T_strip, N_steps_plot + 1)

np.random.seed(42)
r_paths = np.zeros((N_plot, N_steps_plot + 1))
r_paths[:, 0] = r0_mkt

for j in range(N_steps_plot):
    beta_j = hw_beta(alpha, sigma, t_grid[j])
    Z = np.random.randn(N_plot)
    r_paths[:, j+1] = r_paths[:, j] + (beta_j - alpha * r_paths[:, j]) * dt_plot + sigma * np.sqrt(dt_plot) * Z

P_paths = np.zeros_like(r_paths)
for j in range(N_steps_plot + 1):
    tau = T_strip - t_grid[j]
    if tau < 1e-10:
        P_paths[:, j] = 100.0
    else:
        P_paths[:, j] = hw_price(alpha, sigma, r_paths[:, j], t_grid[j], T_strip) * 100

# =========================================================================
# 7. MONTE CARLO OPTION PRICING — BOTH STRIKES
# =========================================================================
N_paths = 100000
N_steps_mc = max(int(np.ceil(T_option * 252)), 50)
dt_mc = T_option / N_steps_mc

np.random.seed(123)
r_mc = np.zeros((N_paths, N_steps_mc + 1))
r_mc[:, 0] = r0_mkt
integral_r = np.zeros(N_paths)

for j in range(N_steps_mc):
    beta_j = hw_beta(alpha, sigma, j * dt_mc)
    Z = np.random.randn(N_paths)
    r_mc[:, j+1] = r_mc[:, j] + (beta_j - alpha * r_mc[:, j]) * dt_mc + sigma * np.sqrt(dt_mc) * Z
    integral_r += r_mc[:, j] * dt_mc

P_at_option = hw_price(alpha, sigma, r_mc[:, -1], T_option, T_strip) * 100
discount = np.exp(-integral_r)

K1 = 100.0
payoff1 = np.maximum(P_at_option - K1, 0)
call1 = np.mean(discount * payoff1)
se1 = np.std(discount * payoff1) / np.sqrt(N_paths)

K2 = P_now * 100
payoff2 = np.maximum(P_at_option - K2, 0)
call2 = np.mean(discount * payoff2)
se2 = np.std(discount * payoff2) / np.sqrt(N_paths)

mean_P_exp = np.mean(P_at_option)
prob_itm1 = np.mean(payoff1 > 0)
prob_itm2 = np.mean(payoff2 > 0)
ci_lo2 = call2 - 1.96 * se2
ci_hi2 = call2 + 1.96 * se2

print(f"\n{'='*60}")
print(f"  MONTE CARLO CALL OPTION PRICING (Hull-White)")
print(f"  STRIP: CUSIP 912803GP2, mat 02/15/2053")
print(f"  Option expiry: 01/01/2027  |  Paths: {N_paths:,}")
print(f"{'='*60}")
print(f"  Current STRIP price:       ${P_now*100:.4f}")
print(f"  Avg STRIP price at expiry: ${mean_P_exp:.4f}")
print(f"{'='*60}")
print(f"  CASE 1: K = $100.00 (par)")
print(f"    Prob ITM:    {prob_itm1*100:.4f}%")
print(f"    Call price:  ${call1:.6f}")
print(f"    Std error:   ${se1:.6f}")
print(f"{'='*60}")
print(f"  CASE 2: K = ${K2:.4f} (ATM = current price)")
print(f"    Prob ITM:    {prob_itm2*100:.2f}%")
print(f"    Call price:  ${call2:.4f}")
print(f"    Std error:   ${se2:.4f}")
print(f"    95% CI:      [${ci_lo2:.4f}, ${ci_hi2:.4f}]")
print(f"{'='*60}")

# =========================================================================
# 8. PLOTS
# =========================================================================
# --- Standalone: STRIP price paths ---
fig_strip, ax_strip = plt.subplots(figsize=(10, 5.5))
for i in range(N_plot):
    ax_strip.plot(t_grid, P_paths[i], lw=0.7, alpha=0.6)
ax_strip.axhline(100, color='k', ls='--', lw=1, label='Par ($100)')
ax_strip.set_xlabel("Time (years)")
ax_strip.set_ylabel("STRIP price ($)")
ax_strip.set_title("Simulated STRIP price paths (face = $100) — Hull-White")
ax_strip.legend(fontsize=9); ax_strip.grid(True, alpha=0.3)
fig_strip.tight_layout()
fig_strip.savefig('hw3_hw_strip_paths.png', dpi=150, bbox_inches='tight')
plt.close(fig_strip)
print("Saved: hw3_hw_strip_paths.png")

# --- Standalone: expiry distribution + MC table ---
fig_exp = plt.figure(figsize=(11, 10.5))
gs = fig_exp.add_gridspec(3, 1, height_ratios=[1.35, 0.22, 0.55], hspace=0.28)

ax_hist = fig_exp.add_subplot(gs[0])
ax_hist.hist(P_at_option, bins=100, density=True, alpha=0.7, color='steelblue', edgecolor='white')
ax_hist.axvline(K2, color='green', ls='--', lw=2, label=f'ATM strike K=${K2:.2f}')
ax_hist.axvline(mean_P_exp, color='orange', ls='--', lw=2, label=f'Mean=${mean_P_exp:.2f}')
ax_hist.set_xlabel("STRIP price at option expiry ($)")
ax_hist.set_ylabel("Density")
ax_hist.set_title(f"STRIP price at expiry distribution (ATM ITM: {prob_itm2*100:.1f}%) — Hull-White")
ax_hist.legend(fontsize=9); ax_hist.grid(True, alpha=0.3)

ax_meta = fig_exp.add_subplot(gs[1])
ax_meta.axis('off')
summary_lines = [
    "MONTE CARLO CALL OPTION PRICING (Hull-White)",
    "STRIP: CUSIP 912803GP2, mat 02/15/2053",
    f"Option expiry: 01/01/2027  ·  Paths: {N_paths:,}",
    f"Current STRIP price: ${P_now*100:.4f}  ·  Avg at expiry: ${mean_P_exp:.4f}",
]
ax_meta.text(0.5, 0.95, "\n".join(summary_lines), ha='center', va='top',
             fontsize=9.5, linespacing=1.55, family='monospace', transform=ax_meta.transAxes)

cell_text = [
    ['Prob ITM', f"{prob_itm1*100:.4f}%", f"{prob_itm2*100:.2f}%"],
    ['Call price ($)', f"{call1:.6f}", f"{call2:.4f}"],
    ['Std error ($)', f"{se1:.6f}", f"{se2:.4f}"],
    ['95% CI ($)', '—', f"[{ci_lo2:.4f}, {ci_hi2:.4f}]"],
]
col_labels = ['', 'Case 1\nK = $100 (par)', f'Case 2\nK = ${K2:.2f} (ATM)']
ax_tbl = fig_exp.add_subplot(gs[2])
ax_tbl.axis('off')
tbl = ax_tbl.table(cellText=cell_text, colLabels=col_labels, loc='upper center',
                   cellLoc='center', bbox=[0.02, 0.05, 0.96, 0.90])
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
for c in range(len(col_labels)):
    tbl.auto_set_column_width(c)
tbl.scale(1.12, 2.45)
for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor('#bfbfbf'); cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor('#e6e6e6'); cell.set_text_props(fontweight='bold')

fig_exp.savefig('hw3_hw_expiry_mc_table.png', dpi=150, bbox_inches='tight')
plt.close(fig_exp)
print("Saved: hw3_hw_expiry_mc_table.png")

# --- Dashboard (2x2) ---
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.suptitle("HW3 — Hull-White Model: STRIP Simulation & Option Pricing",
             fontsize=14, fontweight='bold')

ax1 = axes[0, 0]
for i in range(N_plot):
    ax1.plot(t_grid, r_paths[i]*100, lw=0.7, alpha=0.6)
t_beta = np.linspace(2, min(T_strip, 30), 200)
beta_vals = np.array([hw_beta(alpha, sigma, t) for t in t_beta])
ax1.plot(t_beta, (beta_vals/alpha)*100, 'k--', lw=1, label=r'$\beta(t)/\alpha$ (target)')
ax1.set_xlabel("Time (years)"); ax1.set_ylabel("Short rate (%)")
ax1.set_title("Simulated Short Rate Paths"); ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2 = axes[0, 1]
for i in range(N_plot):
    ax2.plot(t_grid, P_paths[i], lw=0.7, alpha=0.6)
ax2.axhline(100, color='k', ls='--', lw=1, label='Par ($100)')
ax2.set_xlabel("Time (years)"); ax2.set_ylabel("STRIP Price ($)")
ax2.set_title("Simulated STRIP Price Paths (face = $100)")
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

ax3 = axes[1, 0]
ax3.hist(P_at_option, bins=100, density=True, alpha=0.7, color='steelblue', edgecolor='white')
ax3.axvline(K2, color='green', ls='--', lw=2, label=f'ATM strike K=${K2:.2f}')
ax3.axvline(mean_P_exp, color='orange', ls='--', lw=2, label=f'Mean=${mean_P_exp:.2f}')
ax3.set_xlabel("STRIP Price at Option Expiry ($)"); ax3.set_ylabel("Density")
ax3.set_title(f"Price Distribution at Expiry (ATM ITM: {prob_itm2*100:.1f}%)")
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

ax4 = axes[1, 1]
fine_T = np.linspace(0.08, 30, 200)
hw_zeros = [hw_zero_rate(alpha, sigma, T) for T in fine_T]
ax4.plot(par_maturities, market_zeros*100, 's-', color='#2ca02c', ms=7, lw=2,
         label='Market zero curve')
ax4.plot(fine_T, np.array(hw_zeros)*100, '-', color='#d62728', lw=2,
         label='Hull-White fit (exact)')
ax4.set_xlabel("Maturity (years)"); ax4.set_ylabel("Zero Rate (%)")
ax4.set_title("Hull-White Calibration (exact market fit)")
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3); ax4.set_xlim(0, 31)

plt.tight_layout()
plt.savefig('hw3_hw.png', dpi=150, bbox_inches='tight')
print("\nSaved: hw3_hw.png")