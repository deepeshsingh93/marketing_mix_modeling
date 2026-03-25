"""
MMM Model 1: Linear Regression + Excel Solver Budget Optimisation
=================================================================
Steps:
  1. Grid-search optimal adstock decay rates
  2. Fit OLS with Hill-saturated adstock features
  3. Sales decomposition
  4. Budget optimisation via SciPy (mirrors Excel Solver GRG Nonlinear)
  5. Export Excel workbook with Solver-ready setup
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize
from scipy.stats import pearsonr
import statsmodels.api as sm
import warnings, itertools
warnings.filterwarnings("ignore")

df = pd.read_csv("/home/claude/mmm_data.csv", parse_dates=["week"])

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Grid search for best adstock decay rates
# ══════════════════════════════════════════════════════════════════════════════
def adstock(spend, lam):
    out = np.zeros(len(spend))
    out[0] = spend[0]
    for t in range(1, len(spend)):
        out[t] = spend[t] + lam * out[t-1]
    return out

def hill(x, alpha=2.0, K=None):
    if K is None:
        K = np.percentile(x, 50)
    return x**alpha / (x**alpha + K**alpha)

print("="*60)
print("MODEL 1: LINEAR REGRESSION MMM")
print("="*60)
print("\nStep 1: Grid search for optimal adstock decay rates...")

lambdas = np.arange(0.1, 0.95, 0.05)
best_r2, best_lambdas = -np.inf, (0.5, 0.3, 0.5)

for l_tv, l_dig, l_rad in itertools.product(lambdas, lambdas, lambdas):
    tv_a  = hill(adstock(df["tv_spend"].values,      l_tv),  alpha=2.0)
    dig_a = hill(adstock(df["digital_spend"].values, l_dig), alpha=1.5)
    rad_a = hill(adstock(df["radio_spend"].values,   l_rad), alpha=1.8)

    X = sm.add_constant(np.column_stack([
        tv_a, dig_a, rad_a,
        df["price_idx"].values - 1,
        df["promo"].values,
        df["seasonality"].values
    ]))
    res = sm.OLS(df["sales"].values, X).fit()
    if res.rsquared > best_r2:
        best_r2 = res.rsquared
        best_lambdas = (l_tv, l_dig, l_rad)

l_tv, l_dig, l_rad = best_lambdas
print(f"  Best λ_TV={l_tv:.2f}  λ_Digital={l_dig:.2f}  λ_Radio={l_rad:.2f}  R²={best_r2:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Fit final OLS model
# ══════════════════════════════════════════════════════════════════════════════
tv_ads  = adstock(df["tv_spend"].values,      l_tv)
dig_ads = adstock(df["digital_spend"].values, l_dig)
rad_ads = adstock(df["radio_spend"].values,   l_rad)

# Hill saturation with data-driven K (50th percentile of adstock)
K_tv  = np.percentile(tv_ads[tv_ads>0],  50) if tv_ads.max()>0 else 100
K_dig = np.percentile(dig_ads,            50)
K_rad = np.percentile(rad_ads[rad_ads>0],50) if rad_ads.max()>0 else 50

tv_sat  = hill(tv_ads,  alpha=2.0, K=K_tv)
dig_sat = hill(dig_ads, alpha=1.5, K=K_dig)
rad_sat = hill(rad_ads, alpha=1.8, K=K_rad)

X_cols = ["const","tv","digital","radio","price","promo","season"]
X = sm.add_constant(np.column_stack([
    tv_sat, dig_sat, rad_sat,
    df["price_idx"].values - 1,
    df["promo"].values,
    df["seasonality"].values
]))
model = sm.OLS(df["sales"].values, X).fit(cov_type="HC1")

print("\nStep 2: OLS regression results")
print(f"  R²={model.rsquared:.4f}  Adj-R²={model.rsquared_adj:.4f}")
print(f"  {'Variable':<12} {'Coef':>10} {'p-value':>10} {'Sig':>5}")
print("  " + "-"*42)
for name, coef, pv in zip(X_cols, model.params, model.pvalues):
    sig = "***" if pv<0.001 else ("**" if pv<0.01 else ("*" if pv<0.05 else ""))
    print(f"  {name:<12} {coef:>10.1f} {pv:>10.4f} {sig:>5}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Sales decomposition
# ══════════════════════════════════════════════════════════════════════════════
coef = model.params
base_contrib    = coef[0]
tv_contrib      = coef[1] * tv_sat
digital_contrib = coef[2] * dig_sat
radio_contrib   = coef[3] * rad_sat
price_contrib   = coef[4] * (df["price_idx"].values - 1)
promo_contrib   = coef[5] * df["promo"].values
season_contrib  = coef[6] * df["seasonality"].values

total_mktg = tv_contrib.sum() + digital_contrib.sum() + radio_contrib.sum()
grand_total = df["sales"].sum()

print("\nStep 3: Sales decomposition (total over 3 years)")
print(f"  {'Component':<18} {'Total £k':>10} {'%':>8}")
print("  " + "-"*38)
for name, arr in [
    ("Base",       np.full(len(df), base_contrib)),
    ("TV",         tv_contrib),
    ("Digital",    digital_contrib),
    ("Radio",      radio_contrib),
    ("Price",      price_contrib),
    ("Promotions", promo_contrib),
    ("Seasonality",season_contrib),
]:
    tot = arr.sum()
    print(f"  {name:<18} {tot:>10.0f} {tot/grand_total*100:>7.1f}%")

# ROI calculation (attributed sales / spend)
spend_totals = {
    "TV":      df["tv_spend"].sum(),
    "Digital": df["digital_spend"].sum(),
    "Radio":   df["radio_spend"].sum(),
}
roi = {
    "TV":      tv_contrib.sum()      / spend_totals["TV"],
    "Digital": digital_contrib.sum() / spend_totals["Digital"],
    "Radio":   radio_contrib.sum()   / spend_totals["Radio"],
}
print("\n  Channel ROI (£ sales per £ spend):")
for ch, r in roi.items():
    print(f"    {ch:<10}: {r:.2f}x")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Budget optimisation (SciPy mirrors Excel Solver GRG Nonlinear)
# ══════════════════════════════════════════════════════════════════════════════
BUDGET = 20000   # £20k weekly budget to allocate

# Marginal response curves from fitted model
def channel_sales(spend_tv, spend_dig, spend_rad):
    # Single-week marginal contribution from saturation curves
    tv_s  = coef[1] * hill(spend_tv,  alpha=2.0, K=K_tv)
    dig_s = coef[2] * hill(spend_dig, alpha=1.5, K=K_dig)
    rad_s = coef[3] * hill(spend_rad, alpha=1.8, K=K_rad)
    return tv_s + dig_s + rad_s

def neg_sales(x):
    return -channel_sales(x[0], x[1], x[2])

constraints = [{"type":"eq", "fun": lambda x: x.sum() - BUDGET}]
bounds      = [(0, 15000), (0, 15000), (0, 8000)]
x0          = np.array([BUDGET/3, BUDGET/3, BUDGET/3])

result = minimize(neg_sales, x0, method="SLSQP",
                  bounds=bounds, constraints=constraints,
                  options={"ftol":1e-12,"maxiter":2000})
opt = result.x

print(f"\nStep 4: Budget optimisation (total budget = £{BUDGET:,})")
print(f"  {'Channel':<12} {'Current avg':>14} {'Optimal':>12} {'Change':>10}")
print("  " + "-"*50)
curr = np.array([df["tv_spend"].mean(), df["digital_spend"].mean(), df["radio_spend"].mean()])
for name, c, o in zip(["TV","Digital","Radio"], curr, opt):
    print(f"  {name:<12} {c:>14.1f} {o:>12.1f} {o-c:>+10.1f}")

current_sales = channel_sales(*curr)
optimal_sales = channel_sales(*opt)
print(f"\n  Current weekly sales contribution : {current_sales:,.0f}")
print(f"  Optimal weekly sales contribution : {optimal_sales:,.0f}")
print(f"  Uplift from reallocation          : {optimal_sales-current_sales:,.0f} ({(optimal_sales/current_sales-1)*100:.1f}%)")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Export Excel workbook with Solver setup
# ══════════════════════════════════════════════════════════════════════════════
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils import get_column_letter

wb = Workbook()

# — Sheet 1: Raw data ——————————————————————————————————————————————————————————
ws_data = wb.active
ws_data.title = "Data"
headers = list(df.columns)
ws_data.append(headers)
for _, row in df.iterrows():
    ws_data.append(list(row))

# — Sheet 2: Model results ——————————————————————————————————————————————————————
ws_model = wb.create_sheet("Model")
hdr_fill  = PatternFill("solid", fgColor="2C2C2A")
hdr_font  = Font(color="FFFFFF", bold=True)
grn_fill  = PatternFill("solid", fgColor="E1F5EE")
yel_fill  = PatternFill("solid", fgColor="FAEEDA")
blu_fill  = PatternFill("solid", fgColor="E6F1FB")

def write_section(ws, row, col, title, rows, fills=None):
    c = ws.cell(row=row, column=col, value=title)
    c.font = Font(bold=True, size=12)
    row += 1
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            cell = ws.cell(row=row+i, column=col+j, value=v)
            if fills and i < len(fills) and fills[i]:
                cell.fill = fills[i]
    return row + len(rows) + 2

r = 2
r = write_section(ws_model, r, 2, "Model Fit",
    [["Metric","Value"],
     ["R-squared", round(model.rsquared,4)],
     ["Adj R-squared", round(model.rsquared_adj,4)],
     ["MAPE %", round(np.mean(np.abs((df["sales"].values - model.fittedvalues)/df["sales"].values))*100,2)]])

r = write_section(ws_model, r, 2, "Coefficients",
    [["Variable","Coefficient","p-value"]] +
    [[n, round(c,2), round(p,4)] for n,c,p in zip(X_cols, model.params, model.pvalues)])

r = write_section(ws_model, r, 2, "Channel ROI",
    [["Channel","Attributed Sales","Total Spend","ROI (x)"]] +
    [["TV",      round(tv_contrib.sum(),0),      round(df["tv_spend"].sum(),0),      round(roi["TV"],2)],
     ["Digital", round(digital_contrib.sum(),0), round(df["digital_spend"].sum(),0), round(roi["Digital"],2)],
     ["Radio",   round(radio_contrib.sum(),0),   round(df["radio_spend"].sum(),0),   round(roi["Radio"],2)]])

# — Sheet 3: Solver optimisation ——————————————————————————————————————————————
ws_solver = wb.create_sheet("Solver_Optimisation")
ws_solver["B2"] = "BUDGET OPTIMISATION — Excel Solver Setup"
ws_solver["B2"].font = Font(bold=True, size=14)

ws_solver["B4"] = "Instructions:"
ws_solver["B5"] = "1. Open Data > Solver"
ws_solver["B6"] = "2. Set Objective: cell E14 (Maximize)"
ws_solver["B7"] = "3. By changing: E10:E12"
ws_solver["B8"] = "4. Subject to: E13 = B13 (budget constraint)"
ws_solver["B9"] = "5. Method: GRG Nonlinear  →  Solve"

ws_solver["B11"] = "Channel"; ws_solver["C11"] = "Adstock λ"
ws_solver["D11"] = "Hill α";  ws_solver["E11"] = "Spend (CHANGE THESE)"
ws_solver["F11"] = "Saturated"; ws_solver["G11"] = "Sales contrib"

channels_data = [
    ("TV",      l_tv,  2.0, opt[0], K_tv,  coef[1]),
    ("Digital", l_dig, 1.5, opt[1], K_dig, coef[2]),
    ("Radio",   l_rad, 1.8, opt[2], K_rad, coef[3]),
]
for i, (name, lam, alpha, sp, K, beta) in enumerate(channels_data):
    rr = 12 + i
    ws_solver.cell(rr, 2, name)
    ws_solver.cell(rr, 3, round(lam, 2))
    ws_solver.cell(rr, 4, round(alpha, 1))
    ws_solver.cell(rr, 5, round(sp, 1)).fill = yel_fill
    sat = hill(sp, alpha, K)
    ws_solver.cell(rr, 6, round(sat, 4))
    ws_solver.cell(rr, 7, round(beta * sat, 1))

ws_solver.cell(15, 2, "TOTAL BUDGET")
ws_solver.cell(15, 5, BUDGET).fill = grn_fill
ws_solver.cell(15, 5).font = Font(bold=True)
ws_solver.cell(16, 2, "Total spend (must = budget)")
ws_solver.cell(16, 5, f"=E12+E13+E14")
ws_solver.cell(17, 2, "TOTAL SALES (MAXIMISE THIS)")
ws_solver.cell(17, 5, f"=G12+G13+G14").fill = grn_fill
ws_solver.cell(17, 5).font = Font(bold=True)

# — Sheet 4: Response curves ——————————————————————————————————————————————————
ws_curves = wb.create_sheet("Response_Curves")
ws_curves["B2"] = "Marginal response curves (£ sales per £ spend)"
ws_curves["B2"].font = Font(bold=True)
spend_range = list(range(0, 20001, 500))
ws_curves.append(["Spend", "TV sales", "Digital sales", "Radio sales"])
for sp in spend_range:
    ws_curves.append([
        sp,
        round(coef[1] * hill(sp, 2.0, K_tv),  1),
        round(coef[2] * hill(sp, 1.5, K_dig), 1),
        round(coef[3] * hill(sp, 1.8, K_rad), 1),
    ])

wb.save("/home/claude/mmm_model1.xlsx")
print("\nExcel workbook saved: mmm_model1.xlsx")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Plots
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# Actual vs fitted
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(df["week"], df["sales"],            color="#888780", linewidth=1,   label="Actual",  alpha=0.8)
ax1.plot(df["week"], model.fittedvalues,     color="#378ADD", linewidth=2,   label="Fitted")
ax1.fill_between(df["week"],
                 model.fittedvalues - 1.96*model.resid.std(),
                 model.fittedvalues + 1.96*model.resid.std(),
                 alpha=0.15, color="#378ADD")
ax1.set_title(f"Actual vs Fitted Sales  (R²={model.rsquared:.3f})")
ax1.set_ylabel("Sales (£)"); ax1.legend(); ax1.grid(alpha=0.3)

# Sales decomposition stacked area
ax2 = fig.add_subplot(gs[0, 2])
contribs = [
    ("Base",        np.full(len(df), base_contrib), "#D3D1C7"),
    ("TV",          tv_contrib,                      "#7F77DD"),
    ("Digital",     digital_contrib,                 "#378ADD"),
    ("Radio",       radio_contrib,                   "#1D9E75"),
    ("Price/Promo", price_contrib+promo_contrib,     "#EF9F27"),
]
total_contribs = [c[1].mean() for c in contribs]
labels         = [c[0] for c in contribs]
colors         = [c[2] for c in contribs]
ax2.pie(total_contribs, labels=labels, colors=colors,
        autopct="%1.0f%%", startangle=90, pctdistance=0.8)
ax2.set_title("Avg weekly sales\ndecomposition")

# Stacked area over time
ax3 = fig.add_subplot(gs[1, :2])
bottom = np.zeros(len(df))
for name, arr, col in contribs:
    ax3.fill_between(df["week"], bottom, bottom + arr, alpha=0.8,
                     label=name, color=col)
    bottom += arr
ax3.plot(df["week"], df["sales"], color="#2C2C2A", linewidth=0.8, alpha=0.5)
ax3.set_title("Sales decomposition over time"); ax3.set_ylabel("Sales (£)")
ax3.legend(loc="upper left", fontsize=8); ax3.grid(alpha=0.2)

# Response curves
ax4 = fig.add_subplot(gs[1, 2])
spend_x = np.linspace(0, 200, 300)
for name, alpha, K, beta, col in [
    ("TV",      2.0, K_tv,  coef[1], "#7F77DD"),
    ("Digital", 1.5, K_dig, coef[2], "#378ADD"),
    ("Radio",   1.8, K_rad, coef[3], "#1D9E75"),
]:
    y = beta * hill(spend_x, alpha, K)
    ax4.plot(spend_x, y, color=col, linewidth=2, label=name)
ax4.axvline(opt[0],  color="#7F77DD", linestyle="--", alpha=0.5)
ax4.axvline(opt[1],  color="#378ADD", linestyle="--", alpha=0.5)
ax4.axvline(opt[2],  color="#1D9E75", linestyle="--", alpha=0.5)
ax4.set_xlabel("Spend (£k)"); ax4.set_ylabel("Sales contribution")
ax4.set_title("Saturation curves\n(dashed = optimal spend)"); ax4.legend()
ax4.grid(alpha=0.3)

# ROI bar
ax5 = fig.add_subplot(gs[2, 0])
ch_names = ["TV","Digital","Radio"]
roi_vals = [roi["TV"], roi["Digital"], roi["Radio"]]
bars = ax5.bar(ch_names, roi_vals,
               color=["#7F77DD","#378ADD","#1D9E75"], alpha=0.85, edgecolor="white")
ax5.set_ylabel("ROI (£ per £ spent)"); ax5.set_title("Channel ROI"); ax5.grid(alpha=0.3,axis="y")
for b, v in zip(bars, roi_vals):
    ax5.text(b.get_x()+b.get_width()/2, v+0.05, f"{v:.2f}x",
             ha="center", fontsize=10, fontweight="bold")

# Budget reallocation
ax6 = fig.add_subplot(gs[2, 1])
x = np.arange(3)
ax6.bar(x-0.2, curr, 0.35, label="Current avg",  color=["#7F77DD","#378ADD","#1D9E75"], alpha=0.5)
ax6.bar(x+0.2, opt,  0.35, label="Optimal",       color=["#7F77DD","#378ADD","#1D9E75"], alpha=0.9)
ax6.set_xticks(x); ax6.set_xticklabels(ch_names)
ax6.set_ylabel("Weekly spend (£k)"); ax6.set_title("Current vs optimal spend")
ax6.legend(); ax6.grid(alpha=0.3, axis="y")

# Residuals
ax7 = fig.add_subplot(gs[2, 2])
ax7.scatter(model.fittedvalues, model.resid, alpha=0.4, s=15, color="#378ADD")
ax7.axhline(0, color="#E24B4A", linewidth=1)
ax7.set_xlabel("Fitted"); ax7.set_ylabel("Residuals")
ax7.set_title("Residual plot"); ax7.grid(alpha=0.3)

fig.suptitle("MMM Model 1: Linear Regression + Solver Optimisation",
             fontsize=14, fontweight="bold", y=1.01)
plt.savefig("/home/claude/mmm_model1.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("Plot saved: mmm_model1.png")
