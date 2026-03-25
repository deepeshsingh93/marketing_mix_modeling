"""
Adam Optimiser for MMM Budget Allocation
Use softmax parameterisation so budget constraint is always satisfied
and gradients flow freely.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

print("="*60); print("ADAM OPTIMISER — MMM BUDGET ALLOCATION"); print("="*60)

PARAMS = {
    "beta":  [0.317*12099, 0.324*12099, 0.087*12099],
    "alpha": [1.579,       1.628,       1.884],
    "K":     [0.538*221.1, 0.440*95.2,  0.546*101.2],
}
BUDGET   = 20000
CH_NAMES = ["TV","Digital","Radio"]
COLS     = ["#7F77DD","#378ADD","#1D9E75"]

def hill(x, alpha, K):
    return x**alpha / (x**alpha + K**alpha + 1e-8)

def hill_grad(x, alpha, K):
    n = x**alpha; d = n + K**alpha + 1e-8
    return alpha * K**alpha * (x**(alpha-1)+1e-12) / (d**2+1e-12)

def sales_from_logits(logits):
    """Softmax → spend allocation → predicted sales"""
    w = np.exp(logits - logits.max())
    w = w / w.sum()
    spends = w * BUDGET
    return sum(PARAMS["beta"][i]*hill(spends[i],PARAMS["alpha"][i],PARAMS["K"][i]) for i in range(3))

def grad_logits(logits):
    """Analytical gradient via chain rule: dL/dlogits = dL/dw · dw/dlogits"""
    w = np.exp(logits - logits.max()); w = w / w.sum()
    spends = w * BUDGET
    # dL/dspend
    ds = np.array([PARAMS["beta"][i]*hill_grad(spends[i],PARAMS["alpha"][i],PARAMS["K"][i])
                   for i in range(3)])
    # dL/dlogits = BUDGET · (diag(w) - ww^T) · ds  (Jacobian of softmax)
    J  = np.diag(w) - np.outer(w, w)
    return BUDGET * J @ ds

# ── Adam on logits ─────────────────────────────────────────────────────────────
def adam_optimise(lr=0.1, n_iter=3000, beta1=0.9, beta2=0.999, eps=1e-8):
    logits = np.zeros(3)
    m = np.zeros(3); v = np.zeros(3)
    hist = {"sales":[], "spends":[]}

    for t in range(1, n_iter+1):
        g = grad_logits(logits)              # gradient of sales w.r.t. logits
        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*g**2
        m_hat = m / (1-beta1**t)
        v_hat = v / (1-beta2**t)
        logits = logits + lr * m_hat / (np.sqrt(v_hat) + eps)   # ascent

        w = np.exp(logits-logits.max()); w /= w.sum()
        spends = w * BUDGET
        s = sales_from_logits(logits)
        hist["sales"].append(s)
        hist["spends"].append(spends.copy())

        if t % 500 == 0:
            print(f"  Iter {t:4d}: sales={s:>8,.0f}  "
                  + "  ".join(f"{n}={sp:>6,.0f}" for n,sp in zip(CH_NAMES,spends)))

    w = np.exp(logits-logits.max()); w /= w.sum()
    return w*BUDGET, hist

print(f"\nRunning Adam (lr=0.1, n_iter=3000, budget=£{BUDGET:,})")
print(f"  {'Iter':>6}  {'Sales':>10}  {'TV':>8}  {'Digital':>10}  {'Radio':>8}")
print("  " + "-"*50)

opt_x, hist = adam_optimise(lr=0.1, n_iter=3000)
opt_sales   = sum(PARAMS["beta"][i]*hill(opt_x[i],PARAMS["alpha"][i],PARAMS["K"][i]) for i in range(3))
equal_sales = sum(PARAMS["beta"][i]*hill(BUDGET/3,PARAMS["alpha"][i],PARAMS["K"][i]) for i in range(3))

print(f"\n  Optimal allocation:")
for n, v in zip(CH_NAMES, opt_x):
    print(f"    {n:<10}: £{v:>8,.0f}  ({v/BUDGET*100:.1f}%)")
print(f"\n  Equal-split sales : £{equal_sales:,.0f}")
print(f"  Adam optimal sales: £{opt_sales:,.0f}")
print(f"  Uplift            : £{opt_sales-equal_sales:,.0f}  ({(opt_sales/equal_sales-1)*100:.1f}%)")

# SciPy comparison
from scipy.optimize import minimize as sp_min
sp_res = sp_min(lambda x: -sum(PARAMS["beta"][i]*hill(x[i],PARAMS["alpha"][i],PARAMS["K"][i]) for i in range(3)),
                [BUDGET/3]*3, method="SLSQP",
                bounds=[(500,BUDGET*0.8)]*3,
                constraints=[{"type":"eq","fun":lambda x:x.sum()-BUDGET}])
sp_x = sp_res.x
sp_sales = -sp_res.fun
print(f"  SciPy SLSQP sales : £{sp_sales:,.0f}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(14,9))
gs  = gridspec.GridSpec(2,3,figure=fig,hspace=0.4,wspace=0.35)

hist_sales  = hist["sales"]
hist_spends = np.array(hist["spends"])
iters = np.arange(len(hist_sales))

ax1 = fig.add_subplot(gs[0,:2])
ax1.plot(iters, hist_sales, color="#7F77DD", lw=2)
ax1.axhline(sp_sales,    color="#E24B4A", linestyle="--", lw=1.5, label=f"SciPy: £{sp_sales:,.0f}")
ax1.axhline(equal_sales, color="#888780", linestyle=":",  lw=1.5, label=f"Equal split: £{equal_sales:,.0f}")
ax1.set_xlabel("Adam iteration"); ax1.set_ylabel("Predicted sales (£)")
ax1.set_title(f"Adam convergence  (final: £{opt_sales:,.0f})")
ax1.legend(); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0,2])
for i,(n,c) in enumerate(zip(CH_NAMES,COLS)):
    ax2.plot(iters, hist_spends[:,i], color=c, lw=1.5, label=n)
ax2.set_xlabel("Adam iteration"); ax2.set_ylabel("Spend (£)")
ax2.set_title("Spend allocation trajectory"); ax2.legend(); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[1,:2])
spend_x = np.linspace(100, BUDGET*0.85, 300)
for i,(n,c) in enumerate(zip(CH_NAMES,COLS)):
    y = PARAMS["beta"][i] * hill(spend_x, PARAMS["alpha"][i], PARAMS["K"][i])
    ax3.plot(spend_x, y, color=c, lw=2, label=n)
    opt_y = PARAMS["beta"][i]*hill(opt_x[i],PARAMS["alpha"][i],PARAMS["K"][i])
    ax3.scatter([opt_x[i]], [opt_y], color=c, s=100, zorder=5)
    ax3.annotate(f"£{opt_x[i]:,.0f}", xy=(opt_x[i], opt_y),
                 xytext=(opt_x[i]+300, opt_y+100), fontsize=9, color=c)
ax3.set_xlabel("Spend (£)"); ax3.set_ylabel("Sales contribution (£)")
ax3.set_title("Saturation curves with Adam-optimal spend"); ax3.legend(); ax3.grid(alpha=0.3)

ax4 = fig.add_subplot(gs[1,2])
x = np.arange(3)
ax4.bar(x-0.27, [BUDGET/3]*3, 0.25, color=COLS, alpha=0.35, label="Equal split")
ax4.bar(x,      opt_x,        0.25, color=COLS, alpha=0.9,  label="Adam optimal")
ax4.bar(x+0.27, sp_x,         0.25, color=COLS, alpha=0.55, hatch="//", label="SciPy SLSQP")
ax4.set_xticks(x); ax4.set_xticklabels(CH_NAMES)
ax4.set_ylabel("Weekly spend (£)"); ax4.set_title("Budget comparison")
ax4.legend(fontsize=8); ax4.grid(alpha=0.3,axis="y")
for bar in ax4.patches[:3]:
    pass

fig.suptitle("Adam Optimiser — MMM Budget Allocation (Softmax Parameterisation)",
             fontsize=13, fontweight="bold", y=1.01)
plt.savefig("/home/claude/mmm_adam_optimizer.png", dpi=150, bbox_inches="tight", facecolor="white")
plt.close()
print("\nPlot saved: mmm_adam_optimizer.png")
