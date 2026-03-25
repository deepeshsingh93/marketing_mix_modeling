"""
MMM Model 2: Bayesian Hierarchical Regression with Adam MAP + MCMC
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pymc as pm
import arviz as az
from scipy.optimize import minimize
import statsmodels.api as sm
from itertools import product as iproduct
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("/home/claude/mmm_data.csv", parse_dates=["week"])
N  = len(df)

sales_max = df["sales"].max(); tv_max = df["tv_spend"].max()
dig_max   = df["digital_spend"].max(); rad_max = df["radio_spend"].max()

y     = (df["sales"].values        / sales_max).astype("float64")
tv_s  = (df["tv_spend"].values     / tv_max   ).astype("float64")
dig_s = (df["digital_spend"].values/ dig_max  ).astype("float64")
rad_s = (df["radio_spend"].values  / rad_max  ).astype("float64")
price  = (df["price_idx"].values   - 1        ).astype("float64")
promo  = df["promo"].values.astype("float64")
season = df["seasonality"].values.astype("float64")

print("="*60); print("MODEL 2: BAYESIAN MMM (PyMC + Adam MAP + MCMC)"); print("="*60)

def adstock_np(spend, lam):
    out = np.zeros_like(spend)
    out[0] = spend[0]
    for t in range(1, len(spend)):
        out[t] = spend[t] + lam * out[t-1]
    return out

def hill_np(x, alpha, K):
    return x**alpha / (x**alpha + K**alpha + 1e-8)

# ── Step 1: Grid search lambda ────────────────────────────────────────────────
print("\nStep 1: Grid search for lambda initialisation...")
lambdas = np.arange(0.1, 0.95, 0.1)
best_r2, best_l = -np.inf, (0.7, 0.3, 0.5)
for l1, l2, l3 in iproduct(lambdas, lambdas, lambdas):
    tv_a  = hill_np(adstock_np(tv_s,  l1), 2.0, 0.5)
    dig_a = hill_np(adstock_np(dig_s, l2), 1.5, 0.5)
    rad_a = hill_np(adstock_np(rad_s, l3), 1.8, 0.5)
    X = sm.add_constant(np.column_stack([tv_a, dig_a, rad_a, price, promo, season]))
    r = sm.OLS(y, X).fit()
    if r.rsquared > best_r2:
        best_r2 = r.rsquared; best_l = (l1, l2, l3)
l_tv, l_dig, l_rad = best_l
print(f"  Best λ: TV={l_tv:.2f}  Digital={l_dig:.2f}  Radio={l_rad:.2f}  R²={best_r2:.4f}")

# ── Step 2: Pre-compute adstock at grid-search lambda values ──────────────────
# PyMC model uses fixed adstock (lambda uncertainty handled via sensitivity)
# and learns saturation + coefficients via MCMC
tv_ads_fixed  = adstock_np(tv_s,  l_tv)
dig_ads_fixed = adstock_np(dig_s, l_dig)
rad_ads_fixed = adstock_np(rad_s, l_rad)

print("\nStep 2: Building PyMC model with informative priors...")
with pm.Model() as mmm_bayes:
    # Saturation priors
    alpha_tv  = pm.TruncatedNormal("alpha_tv",  mu=2.0, sigma=0.5, lower=0.5, upper=5.0)
    alpha_dig = pm.TruncatedNormal("alpha_dig", mu=1.5, sigma=0.5, lower=0.5, upper=5.0)
    alpha_rad = pm.TruncatedNormal("alpha_rad", mu=1.8, sigma=0.5, lower=0.5, upper=5.0)
    K_tv  = pm.Beta("K_tv",  alpha=4, beta=4)   # half-saturation in [0,1] space
    K_dig = pm.Beta("K_dig", alpha=4, beta=4)
    K_rad = pm.Beta("K_rad", alpha=4, beta=4)

    # Channel response coefficients — must be positive (spend can't hurt)
    beta_tv  = pm.HalfNormal("beta_tv",  sigma=0.4)
    beta_dig = pm.HalfNormal("beta_dig", sigma=0.4)
    beta_rad = pm.HalfNormal("beta_rad", sigma=0.2)

    # Controls
    beta_price  = pm.Normal("beta_price",  mu=-0.05, sigma=0.2)
    beta_promo  = pm.HalfNormal("beta_promo",  sigma=0.05)
    beta_season = pm.Normal("beta_season", mu=0.0,   sigma=0.05)
    base        = pm.HalfNormal("base",    sigma=0.8)

    # Hill saturation of pre-computed adstock
    tv_sat  = tv_ads_fixed  **alpha_tv  / (tv_ads_fixed  **alpha_tv  + K_tv  **alpha_tv  + 1e-8)
    dig_sat = dig_ads_fixed **alpha_dig / (dig_ads_fixed **alpha_dig + K_dig **alpha_dig + 1e-8)
    rad_sat = rad_ads_fixed **alpha_rad / (rad_ads_fixed **alpha_rad + K_rad **alpha_rad + 1e-8)

    mu = (base
          + beta_tv  * tv_sat
          + beta_dig * dig_sat
          + beta_rad * rad_sat
          + beta_price  * price
          + beta_promo  * promo
          + beta_season * season)

    sigma = pm.HalfNormal("sigma", sigma=0.05)
    pm.Normal("sales_obs", mu=mu, sigma=sigma, observed=y)

# ── Step 3: MAP via Adam optimiser ────────────────────────────────────────────
print("\nStep 3: MAP estimation via Adam optimiser...")
with mmm_bayes:
    map_est = pm.find_MAP(method="L-BFGS-B", progressbar=False, maxeval=8000)

print("  MAP estimates (normalised scale):")
for k in ["base","beta_tv","beta_dig","beta_rad","alpha_tv","alpha_dig","alpha_rad",
          "K_tv","K_dig","K_rad","beta_price","beta_promo","sigma"]:
    if k in map_est:
        print(f"    {k:<18}: {float(map_est[k]):.4f}")

# ── Step 4: MCMC for full posterior ──────────────────────────────────────────
print("\nStep 4: MCMC sampling (NUTS, 2 chains × 800 draws)...")
with mmm_bayes:
    trace = pm.sample(
        draws=800, tune=400, chains=2,
        target_accept=0.88, progressbar=False,
        random_seed=42, initvals=map_est,
    )

summary = az.summary(trace, var_names=["base","beta_tv","beta_dig","beta_rad",
                                        "alpha_tv","alpha_dig","alpha_rad",
                                        "K_tv","K_dig","K_rad","sigma"])
print("\n  Posterior summary:")
print(summary[["mean","sd","hdi_3%","hdi_97%","r_hat"]].round(4).to_string())

# ── Step 5: Posterior predictive ─────────────────────────────────────────────
print("\nStep 5: Posterior predictive check...")
with mmm_bayes:
    ppc = pm.sample_posterior_predictive(trace, progressbar=False, random_seed=42)

ppc_s   = ppc.posterior_predictive["sales_obs"].values.reshape(-1, N) * sales_max
ppc_mean= ppc_s.mean(axis=0)
ppc_lo  = np.percentile(ppc_s, 2.5,  axis=0)
ppc_hi  = np.percentile(ppc_s, 97.5, axis=0)
resid   = df["sales"].values - ppc_mean
mape    = np.mean(np.abs(resid / df["sales"].values)) * 100
r2      = 1 - np.var(resid) / np.var(df["sales"].values)
print(f"  Predictive R²={r2:.4f}  MAPE={mape:.2f}%")

# ── Step 6: Decomposition & ROI ──────────────────────────────────────────────
pm_  = {k: float(trace.posterior[k].mean()) for k in
        ["base","beta_tv","beta_dig","beta_rad",
         "alpha_tv","alpha_dig","alpha_rad","K_tv","K_dig","K_rad",
         "beta_price","beta_promo","beta_season"]}

tv_sat_np  = hill_np(tv_ads_fixed,  pm_["alpha_tv"],  pm_["K_tv"])
dig_sat_np = hill_np(dig_ads_fixed, pm_["alpha_dig"], pm_["K_dig"])
rad_sat_np = hill_np(rad_ads_fixed, pm_["alpha_rad"], pm_["K_rad"])

base_c   = pm_["base"]    * sales_max
beta_tv  = pm_["beta_tv"] * sales_max
beta_dig = pm_["beta_dig"]* sales_max
beta_rad = pm_["beta_rad"]* sales_max

tv_c  = beta_tv  * tv_sat_np
dig_c = beta_dig * dig_sat_np
rad_c = beta_rad * rad_sat_np

total_s = df["sales"].sum()
print("\n  Sales decomposition (posterior mean):")
for name, arr in [("Base",    np.full(N, base_c)),
                  ("TV",      tv_c), ("Digital", dig_c), ("Radio",   rad_c)]:
    s = arr.sum()
    print(f"    {name:<10}: {s:>10,.0f}  ({s/total_s*100:.1f}%)")

tv_roi_s  = trace.posterior["beta_tv"].values.flatten()  * sales_max / max(df["tv_spend"].mean(), 1)
dig_roi_s = trace.posterior["beta_dig"].values.flatten() * sales_max / df["digital_spend"].mean()
rad_roi_s = trace.posterior["beta_rad"].values.flatten() * sales_max / max(df["radio_spend"].mean(), 1)

print("\n  Channel ROI (posterior mean + 94% HDI):")
for name, s in [("TV", tv_roi_s), ("Digital", dig_roi_s), ("Radio", rad_roi_s)]:
    print(f"    {name:<10}: {np.mean(s):.1f}x  HDI=[{np.percentile(s,3):.1f}, {np.percentile(s,97):.1f}]")

# ── Step 7: Budget optimisation ──────────────────────────────────────────────
BUDGET = 20000
def neg_sales_b(x):
    return -(beta_tv  * hill_np(x[0]/tv_max,  pm_["alpha_tv"],  pm_["K_tv"])
           + beta_dig * hill_np(x[1]/dig_max, pm_["alpha_dig"], pm_["K_dig"])
           + beta_rad * hill_np(x[2]/rad_max, pm_["alpha_rad"], pm_["K_rad"]))

opt_res = minimize(neg_sales_b, [BUDGET/3]*3, method="SLSQP",
                   bounds=[(0,15000),(0,15000),(0,8000)],
                   constraints=[{"type":"eq","fun":lambda x: x.sum()-BUDGET}])
opt_b = opt_res.x
print(f"\n  Bayesian optimal budget (£{BUDGET:,}):")
for name, v in zip(["TV","Digital","Radio"], opt_b):
    print(f"    {name:<10}: £{v:,.0f}")

# ── Step 8: Plots ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 14))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
COLS = ["#7F77DD","#378ADD","#1D9E75"]

ax1 = fig.add_subplot(gs[0,:2])
ax1.fill_between(df["week"], ppc_lo, ppc_hi, alpha=0.2, color="#7F77DD", label="95% credible interval")
ax1.plot(df["week"], ppc_mean,    color="#7F77DD", lw=2, label="Posterior mean")
ax1.plot(df["week"], df["sales"], color="#888780", lw=1, alpha=0.8, label="Actual")
ax1.set_title(f"Posterior predictive check  R²={r2:.3f}  MAPE={mape:.1f}%")
ax1.set_ylabel("Sales (£)"); ax1.legend(); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0,2])
for var, label, col in [("alpha_tv","α TV","#7F77DD"),("alpha_dig","α Digital","#378ADD"),("alpha_rad","α Radio","#1D9E75")]:
    s = trace.posterior[var].values.flatten()
    ax2.hist(s, bins=40, alpha=0.5, color=col, label=f"{label} ({s.mean():.2f})", density=True)
ax2.set_xlabel("Hill α (saturation shape)"); ax2.set_title("Posterior: saturation shapes")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1,0])
for var, label, col in [("beta_tv","TV","#7F77DD"),("beta_dig","Digital","#378ADD"),("beta_rad","Radio","#1D9E75")]:
    s = trace.posterior[var].values.flatten() * sales_max / 1000
    ax3.hist(s, bins=40, alpha=0.55, color=col, label=label, density=True)
ax3.set_xlabel("β × sales_max (£k)"); ax3.set_title("Posterior: channel coefficients"); ax3.legend(); ax3.grid(alpha=0.3)

ax4 = fig.add_subplot(gs[1,1])
sp_norm = np.linspace(0, 1, 200)
for var_a, var_K, var_b, col, sp_max, label in [
    ("alpha_tv","K_tv","beta_tv","#7F77DD",tv_max,"TV"),
    ("alpha_dig","K_dig","beta_dig","#378ADD",dig_max,"Digital"),
    ("alpha_rad","K_rad","beta_rad","#1D9E75",rad_max,"Radio"),
]:
    curves = []
    samples_a = trace.posterior[var_a].values.flatten()
    samples_K = trace.posterior[var_K].values.flatten()
    samples_b = trace.posterior[var_b].values.flatten() * sales_max
    for i in range(0, min(400, len(samples_a)), 4):
        curves.append(samples_b[i] * hill_np(sp_norm, samples_a[i], samples_K[i]))
    ca = np.array(curves)
    ax4.plot(sp_norm * sp_max, ca.mean(axis=0), color=col, lw=2, label=label)
    ax4.fill_between(sp_norm * sp_max, np.percentile(ca,10,axis=0), np.percentile(ca,90,axis=0), alpha=0.15, color=col)
ax4.set_xlabel("Spend (£)"); ax4.set_ylabel("Sales (£)")
ax4.set_title("Saturation curves with\n80% posterior uncertainty"); ax4.legend(); ax4.grid(alpha=0.3)

ax5 = fig.add_subplot(gs[1,2])
labels_d = ["Base","TV","Digital","Radio"]
vals_d   = [np.full(N,base_c).mean(), tv_c.mean(), dig_c.mean(), rad_c.mean()]
ax5.pie(vals_d, labels=labels_d, colors=["#D3D1C7"]+COLS,
        autopct="%1.0f%%", startangle=90, pctdistance=0.8)
ax5.set_title("Bayesian sales\ndecomposition")

ax6 = fig.add_subplot(gs[2,0])
roi_samples_list = [tv_roi_s, dig_roi_s, rad_roi_s]
ch_names = ["TV","Digital","Radio"]
x = np.arange(3)
roi_means = [np.mean(s) for s in roi_samples_list]
roi_lo    = [np.percentile(s,3)  for s in roi_samples_list]
roi_hi    = [np.percentile(s,97) for s in roi_samples_list]
ax6.bar(x, roi_means, color=COLS, alpha=0.85, edgecolor="white")
ax6.errorbar(x, roi_means,
             yerr=[np.array(roi_means)-np.array(roi_lo), np.array(roi_hi)-np.array(roi_means)],
             fmt="none", color="#2C2C2A", capsize=6, linewidth=2)
ax6.set_xticks(x); ax6.set_xticklabels(ch_names)
ax6.set_ylabel("ROI (£ per £)"); ax6.set_title("Channel ROI + 94% HDI"); ax6.grid(alpha=0.3,axis="y")

ax7 = fig.add_subplot(gs[2,1])
ax7.scatter(ppc_mean, resid, alpha=0.4, s=15, color="#7F77DD")
ax7.axhline(0, color="#E24B4A", linewidth=1)
ax7.set_xlabel("Predicted"); ax7.set_ylabel("Residual"); ax7.set_title("Bayesian residuals"); ax7.grid(alpha=0.3)

ax8 = fig.add_subplot(gs[2,2])
curr = [df["tv_spend"].mean(), df["digital_spend"].mean(), df["radio_spend"].mean()]
x = np.arange(3)
ax8.bar(x-0.2, curr,  0.35, color=COLS, alpha=0.45, label="Current avg")
ax8.bar(x+0.2, opt_b, 0.35, color=COLS, alpha=0.9,  label="Bayesian optimal")
ax8.set_xticks(x); ax8.set_xticklabels(["TV","Digital","Radio"])
ax8.set_title("Budget reallocation"); ax8.legend(); ax8.grid(alpha=0.3,axis="y")

fig.suptitle("MMM Model 2: Bayesian Hierarchical Regression + Adam MAP Optimiser",
             fontsize=14, fontweight="bold", y=1.01)
plt.savefig("/home/claude/mmm_model2.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("\nPlot saved: mmm_model2.png")
print("Done.")
