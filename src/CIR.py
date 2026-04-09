"""
HW3 — CIR Model: Simulate STRIP price paths + price call option via Monte Carlo

STRIP: CUSIP 912803GP2, maturity 02/15/2053, face = $100
Option: European call, expiry 01/01/2027
  - Case 1: K = $100 (literal par strike)
  - Case 2: K = current STRIP price (ATM)
Curve date: 2026-03-31
"""

import numpy as np
from datetime import date
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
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
# 2. CIR FUNCTIONS (eqs 4.65, 4.71, 4.72)
# =========================================================================
def cir_h(a, sigma):
    return np.sqrt(a**2 + 2 * sigma**2)

def cir_g(a, sigma, tau):
    h = cir_h(a, sigma)
    return 2 * h + (a + h) * (np.exp(h * tau) - 1)

def cir_B(a, sigma, tau):
    h = cir_h(a, sigma)
    g = cir_g(a, sigma, tau)
    return 2 * (np.exp(h * tau) - 1) / g

def cir_A(a, b, sigma, tau):
    h = cir_h(a, sigma)
    g = cir_g(a, sigma, tau)
    return (2 * a * b / sigma**2) * np.log(2 * h * np.exp((a + h) * tau / 2) / g)

def cir_zero_rate(a, b, sigma, r0, tau):
    B = cir_B(a, sigma, tau)
    A = cir_A(a, b, sigma, tau)
    return (B * r0 - A) / tau

def cir_price(a, b, sigma, r, tau):
    """Bond price per unit face."""
    return np.exp(cir_A(a, b, sigma, tau) - cir_B(a, sigma, tau) * r)

# =========================================================================
# 3. CALIBRATE CIR TO MARKET ZERO CURVE
# =========================================================================
def calibration_error(params, maturities, market_zeros):
    a, b, sigma, r0 = params
    if a <= 0 or sigma <= 0 or b <= 0 or r0 <= 0:
        return 1e10
    try:
        model_zeros = np.array([cir_zero_rate(a, b, sigma, r0, T) for T in maturities])
        if np.any(np.isnan(model_zeros)) or np.any(np.isinf(model_zeros)):
            return 1e10
        return np.sum((model_zeros - market_zeros)**2)
    except:
        return 1e10

x0 = [0.5, 0.05, 0.05, market_zeros[0]]
bounds = [(0.01, 5), (0.001, 0.15), (0.001, 0.50), (0.001, 0.10)]
result = minimize(calibration_error, x0, args=(par_maturities, market_zeros),
                  method='L-BFGS-B', bounds=bounds)
a, b, sigma, r0 = result.x

feller = 2 * a * b / sigma**2
print("Calibrated CIR parameters:")
print(f"  a = {a:.6f},  b = {b*100:.4f}%,  sigma = {sigma*100:.4f}%,  r0 = {r0*100:.4f}%")
print(f"  Feller ratio 2ab/sigma^2 = {feller:.4f} ({'>=1 OK' if feller >= 1 else '<1 rates can hit 0'})")
print(f"  SSE = {result.fun:.2e}\n")

print(f"{'Maturity':>10} {'Market':>10} {'Model':>10} {'Err(bp)':>10}")
for lbl, T, zm in zip(par_labels, par_maturities, market_zeros):
    zmod = cir_zero_rate(a, b, sigma, r0, T)
    print(f"{lbl:>10} {zm*100:>9.4f}% {zmod*100:>9.4f}% {(zmod-zm)*10000:>+9.2f}")

# =========================================================================
# 4. DATES
# =========================================================================
d_curve = date(2026, 3, 31)
d_strip = date(2053, 2, 15)
d_option = date(2027, 1, 1)
T_strip = (d_strip - d_curve).days / 365.25
T_option = (d_option - d_curve).days / 365.25

P_now = cir_price(a, b, sigma, r0, T_strip)
print(f"\nT_strip  = {T_strip:.4f} yrs")
print(f"T_option = {T_option:.4f} yrs")
print(f"Current STRIP price = ${P_now*100:.4f} (per $100 face)")

# =========================================================================
# 5. SIMULATE PRICE PATHS (face = $100, for visualization)
# =========================================================================
N_plot = 20
N_steps_plot = 500
dt_plot = T_strip / N_steps_plot
t_grid = np.linspace(0, T_strip, N_steps_plot + 1)

np.random.seed(42)
r_paths = np.zeros((N_plot, N_steps_plot + 1))
r_paths[:, 0] = r0

for j in range(N_steps_plot):
    Z = np.random.randn(N_plot)
    r_curr = r_paths[:, j]
    r_next = r_curr + a*(b - r_curr)*dt_plot + sigma*np.sqrt(np.maximum(r_curr, 0))*np.sqrt(dt_plot)*Z
    r_paths[:, j+1] = np.maximum(r_next, 0)

P_paths = np.zeros_like(r_paths)
for j in range(N_steps_plot + 1):
    tau = T_strip - t_grid[j]
    if tau < 1e-10:
        P_paths[:, j] = 100.0
    else:
        P_paths[:, j] = cir_price(a, b, sigma, r_paths[:, j], tau) * 100

# =========================================================================
# 6. MONTE CARLO OPTION PRICING — BOTH STRIKES
# =========================================================================
N_paths = 100000
N_steps_mc = max(int(np.ceil(T_option * 252)), 50)
dt_mc = T_option / N_steps_mc

np.random.seed(123)
r_mc = np.zeros((N_paths, N_steps_mc + 1))
r_mc[:, 0] = r0
integral_r = np.zeros(N_paths)

for j in range(N_steps_mc):
    Z = np.random.randn(N_paths)
    r_curr = r_mc[:, j]
    r_next = r_curr + a*(b - r_curr)*dt_mc + sigma*np.sqrt(np.maximum(r_curr, 0))*np.sqrt(dt_mc)*Z
    r_mc[:, j+1] = np.maximum(r_next, 0)
    integral_r += r_mc[:, j] * dt_mc

tau_rem = T_strip - T_option
P_at_option = cir_price(a, b, sigma, r_mc[:, -1], tau_rem) * 100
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
print(f"  MONTE CARLO CALL OPTION PRICING (CIR)")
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
# 7. PLOTS
# =========================================================================
# --- Standalone: simulated STRIP price paths ---
fig_strip, ax_strip = plt.subplots(figsize=(10, 5.5))
for i in range(N_plot):
    ax_strip.plot(t_grid, P_paths[i], lw=0.7, alpha=0.6)
ax_strip.axhline(100, color='k', ls='--', lw=1, label='Par ($100)')
ax_strip.set_xlabel("Time (years)")
ax_strip.set_ylabel("STRIP price ($)")
ax_strip.set_title("Simulated STRIP price paths (face = $100) — CIR")
ax_strip.legend(fontsize=9)
ax_strip.grid(True, alpha=0.3)
fig_strip.tight_layout()
fig_strip.savefig('hw3_cir_strip_paths.png', dpi=150, bbox_inches='tight')
plt.close(fig_strip)
print("Saved: hw3_cir_strip_paths.png")

# --- Standalone: expiry distribution + MC summary table ---
fig_exp = plt.figure(figsize=(11, 10.5))
gs = fig_exp.add_gridspec(3, 1, height_ratios=[1.35, 0.22, 0.55], hspace=0.28)

ax_hist = fig_exp.add_subplot(gs[0])
ax_hist.hist(P_at_option, bins=100, density=True, alpha=0.7, color='steelblue', edgecolor='white')
ax_hist.axvline(K2, color='green', ls='--', lw=2, label=f'ATM strike K=${K2:.2f}')
ax_hist.axvline(mean_P_exp, color='orange', ls='--', lw=2, label=f'Mean=${mean_P_exp:.2f}')
ax_hist.set_xlabel("STRIP price at option expiry ($)")
ax_hist.set_ylabel("Density")
ax_hist.set_title(f"STRIP price at expiry distribution (ATM ITM: {prob_itm2*100:.1f}%) — CIR")
ax_hist.legend(fontsize=9)
ax_hist.grid(True, alpha=0.3)

ax_meta = fig_exp.add_subplot(gs[1])
ax_meta.axis('off')
summary_lines = [
    "MONTE CARLO CALL OPTION PRICING (CIR)",
    "STRIP: CUSIP 912803GP2, mat 02/15/2053",
    f"Option expiry: 01/01/2027  ·  Paths: {N_paths:,}",
    f"Current STRIP price: ${P_now*100:.4f}  ·  Avg at expiry: ${mean_P_exp:.4f}",
]
ax_meta.text(0.5, 0.95, "\n".join(summary_lines), ha='center', va='top',
             fontsize=9.5, linespacing=1.55, family='monospace',
             transform=ax_meta.transAxes)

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
tbl.auto_set_font_size(False)
tbl.set_fontsize(9.5)
for c in range(len(col_labels)):
    tbl.auto_set_column_width(c)
tbl.scale(1.12, 2.45)
for (row, col), cell in tbl.get_celld().items():
    cell.set_edgecolor('#bfbfbf')
    cell.set_linewidth(0.8)
    if row == 0:
        cell.set_facecolor('#e6e6e6')
        cell.set_text_props(fontweight='bold')

fig_exp.savefig('hw3_cir_expiry_mc_table.png', dpi=150, bbox_inches='tight')
plt.close(fig_exp)
print("Saved: hw3_cir_expiry_mc_table.png")

# --- Dashboard (2x2 overview) ---
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
fig.suptitle("HW3 — CIR Model: STRIP Simulation & Option Pricing",
             fontsize=14, fontweight='bold')

ax1 = axes[0, 0]
for i in range(N_plot):
    ax1.plot(t_grid, r_paths[i]*100, lw=0.7, alpha=0.6)
ax1.axhline(b*100, color='k', ls='--', lw=1, label=f'Long-run mean b={b*100:.2f}%')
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
fine_model = [cir_zero_rate(a, b, sigma, r0, T) for T in fine_T]
ax4.plot(par_maturities, market_zeros*100, 's-', color='#2ca02c', ms=7, lw=2,
         label='Market zero curve')
ax4.plot(fine_T, np.array(fine_model)*100, '-', color='#d62728', lw=2,
         label='CIR model fit')
ax4.set_xlabel("Maturity (years)"); ax4.set_ylabel("Zero Rate (%)")
ax4.set_title("CIR Calibration to Market Zero Curve")
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3); ax4.set_xlim(0, 31)

plt.tight_layout()
plt.savefig('hw3_cir.png', dpi=150, bbox_inches='tight')
print("\nSaved: hw3_cir.png")
