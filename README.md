# Marketing Mix Modeling (MMM) — Complete Documentation

## Table of Contents

1. [Overview](#overview)
2. [Key Concepts](#key-concepts)
   - [Adstock Transformation](#adstock-transformation)
   - [Hill Saturation Function](#hill-saturation-function)
3. [Data Generation Module](#data-generation-module)
4. [Model 1: Linear Regression](#model-1-linear-regression)
5. [Model 2: Bayesian Hierarchical Regression](#model-2-bayesian-hierarchical-regression)
6. [Adam Optimizer for Budget Allocation](#adam-optimizer-for-budget-allocation)
7. [Results Summary](#results-summary)

---

## Overview

Marketing Mix Modeling (MMM) is a statistical analysis technique used to estimate the impact of various marketing tactics (TV, Digital, Radio advertising) on sales. This project implements a complete MMM pipeline including:

- **Synthetic data generation** with known ground truth parameters
- **Linear regression model** with grid search for optimal adstock decay
- **Bayesian hierarchical model** with MCMC sampling for uncertainty quantification
- **Budget optimization** using both SciPy SLSQP and Adam optimizer

### Brand Context

- **Brand**: FreshBite snack food
- **Time Period**: 3 years of weekly data (156 weeks)
- **Channels**: TV, Digital, Radio
- **Controls**: Price index, Promotions, Seasonality

---

## Key Concepts

### Adstock Transformation

Adstock captures the **carryover effect** of advertising — the idea that today's ad exposure continues to influence purchase behavior in future weeks. The effect decays exponentially over time.

#### Mathematical Formula

$$A_t = S_t + \lambda \cdot A_{t-1}$$

Where:

- $A_t$ = Adstock at time $t$
- $S_t$ = Spend at time $t$
- $\lambda$ = Decay rate $(0 < \lambda < 1)$

**Interpretation**:

- $\lambda = 0.75$ (TV): Slow decay — TV ads have long memory
- $\lambda = 0.30$ (Digital): Fast decay — digital is direct response
- $\lambda = 0.50$ (Radio): Medium decay

#### Code Implementation

```python
def adstock(spend, lam):
    """Apply adstock transformation with decay rate lambda."""
    out = np.zeros_like(spend, dtype=float)
    out[0] = spend[0]
    for t in range(1, len(spend)):
        out[t] = spend[t] + lam * out[t-1]
    return out
```

#### Visualization

The adstock effect shows how advertising impact accumulates and decays:

```
Spend:    ████████░░░░░░░░░░░░░░░░
Adstock:  ████████████████░░░░░░░░  (λ = 0.75, slow decay)
Adstock:  ████████████░░░░░░░░░░░░  (λ = 0.50, medium decay)
Adstock:  ████████░░░░░░░░░░░░░░░░  (λ = 0.30, fast decay)
```

---

### Hill Saturation Function

The Hill function models **diminishing returns** — each additional dollar of marketing spend yields progressively smaller increases in sales (saturation effect).

#### Mathematical Formula

$$H(x) = \frac{x^\alpha}{x^\alpha + K^\alpha}$$

Where:

- $x$ = Adstock value
- $\alpha$ = Shape parameter (steepness of curve)
- $K$ = Half-saturation point (spend level at 50% effectiveness)

**Parameter Interpretation**:
| Channel | $\alpha$ | $K$ | Behavior |
|---------|----------|-----|----------|
| TV | 2.0 | 120 | Steeper saturation, higher half-point |
| Digital | 1.5 | 80 | Gentler curve, lower half-point |
| Radio | 1.8 | 40 | Medium steepness, lowest half-point |

#### Code Implementation

```python
def hill(x, alpha, K):
    """Hill saturation function for diminishing returns."""
    return x**alpha / (x**alpha + K**alpha)
```

#### Saturation Curve Visualization

```
Sales
  ▲
  │                    ┌──────────────── Saturation ceiling
  │               ╭────╯
  │           ╭───╯
  │       ╭───╯
  │   ╭───╯
  │ ╭─╯ ← Steep response at low spend
  │╱
  └─────────────────────────────────────▶ Spend
       K (half-saturation point)
```

---

## Data Generation Module

**File**: [mmm_data.py](mmm_data.py)

This module generates synthetic MMM data with **known ground truth parameters** for model validation.

### True Parameters

```python
TRUE = {
    "base":          5000,        # Baseline sales without marketing
    # Adstock decay rates
    "lambda_tv":     0.75,        # Slow decay (TV has long memory)
    "lambda_digital":0.30,        # Fast decay (direct response)
    "lambda_radio":  0.50,        # Medium decay
    # Hill saturation parameters
    "alpha_tv":      2.0,   "K_tv":      120.0,
    "alpha_digital": 1.5,   "K_digital":  80.0,
    "alpha_radio":   1.8,   "K_radio":    40.0,
    # Channel coefficients (max contribution)
    "beta_tv":       3500,
    "beta_digital":  2800,
    "beta_radio":    1200,
    # Control effects
    "beta_price":    -800,        # Higher price → lower sales
    "beta_promo":    600,         # Promotions boost sales
    "noise_sd":      150,         # Random noise
}
```

### Sales Generation Formula

The complete data-generating process:

$$\text{Sales}_t = \text{Base} + \sum_{c \in \text{channels}} \beta_c \cdot H(A_c(S_c, \lambda_c)) + \beta_{\text{price}} \cdot \text{Price}_t + \beta_{\text{promo}} \cdot \text{Promo}_t + 400 \cdot \text{Season}_t + \epsilon_t$$

Where:

- $H(\cdot)$ = Hill saturation function
- $A_c(\cdot)$ = Adstock transformation for channel $c$
- $\epsilon_t \sim \mathcal{N}(0, 150^2)$

### Spend Patterns

```python
# TV: Seasonal bursts (flights)
for start, dur, amt in [(0,8,180),(26,6,150),(52,10,200)...]:
    tv_spend[start:start+dur] = amt + noise

# Digital: Always-on with sinusoidal variation
digital_spend = 60 + 20*np.sin(np.linspace(0, 6*np.pi, N_WEEKS)) + noise

# Radio: Periodic flights
for start, dur, amt in [(4,4,80),(30,3,70),(56,4,90)...]:
    radio_spend[start:start+dur] = amt + noise
```

### Output Columns

| Column                                     | Description                    |
| ------------------------------------------ | ------------------------------ |
| `week`                                     | Date (weekly, Monday-indexed)  |
| `sales`                                    | Dependent variable (£)         |
| `tv_spend`, `digital_spend`, `radio_spend` | Raw spend (£k)                 |
| `price_idx`                                | Price index (centered at 1.0)  |
| `promo`                                    | Binary promotion flag          |
| `seasonality`                              | Sinusoidal seasonal component  |
| `tv_adstock`, `dig_adstock`, `rad_adstock` | Pre-computed adstock values    |
| `tv_sat`, `dig_sat`, `rad_sat`             | Pre-computed saturation values |

---

## Model 1: Linear Regression

**File**: [mmm_model1_linear.py](mmm_model1_linear.py)

### Pipeline Overview

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Grid Search    │────▶│  OLS Regression │────▶│  Decomposition  │
│  (λ decay)      │     │  (coefficients) │     │  (attribution)  │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Excel Export   │◀────│  Budget Optim.  │◀────│  ROI Calc       │
│  (Solver-ready) │     │  (SLSQP)        │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

### Step 1: Grid Search for Adstock Decay Rates

```python
lambdas = np.arange(0.1, 0.95, 0.05)
best_r2, best_lambdas = -np.inf, (0.5, 0.3, 0.5)

for l_tv, l_dig, l_rad in itertools.product(lambdas, lambdas, lambdas):
    # Transform features
    tv_a  = hill(adstock(df["tv_spend"].values, l_tv),  alpha=2.0)
    dig_a = hill(adstock(df["digital_spend"].values, l_dig), alpha=1.5)
    rad_a = hill(adstock(df["radio_spend"].values, l_rad), alpha=1.8)

    # Fit OLS and track best R²
    X = sm.add_constant(np.column_stack([tv_a, dig_a, rad_a, ...]))
    res = sm.OLS(df["sales"].values, X).fit()
    if res.rsquared > best_r2:
        best_r2, best_lambdas = res.rsquared, (l_tv, l_dig, l_rad)
```

### Step 2: OLS Regression Model

The final regression model:

$$\hat{y} = \beta_0 + \beta_1 \cdot \text{TV}_{sat} + \beta_2 \cdot \text{Digital}_{sat} + \beta_3 \cdot \text{Radio}_{sat} + \beta_4 \cdot \text{Price} + \beta_5 \cdot \text{Promo} + \beta_6 \cdot \text{Season}$$

```python
X = sm.add_constant(np.column_stack([
    tv_sat, dig_sat, rad_sat,           # Saturated adstock
    df["price_idx"].values - 1,          # Price index (centered)
    df["promo"].values,                   # Promotion flag
    df["seasonality"].values              # Seasonal component
]))
model = sm.OLS(df["sales"].values, X).fit(cov_type="HC1")  # HAC standard errors
```

### Step 3: Sales Decomposition

Attribute sales to each driver:

```python
base_contrib    = coef[0]                          # Constant term
tv_contrib      = coef[1] * tv_sat                 # TV contribution
digital_contrib = coef[2] * dig_sat                # Digital contribution
radio_contrib   = coef[3] * rad_sat                # Radio contribution
price_contrib   = coef[4] * (df["price_idx"] - 1)  # Price effect
promo_contrib   = coef[5] * df["promo"]            # Promo effect
```

### Step 4: ROI Calculation

$$\text{ROI}_{\text{channel}} = \frac{\sum \text{Attributed Sales}_{\text{channel}}}{\sum \text{Spend}_{\text{channel}}}$$

```python
roi = {
    "TV":      tv_contrib.sum()      / df["tv_spend"].sum(),
    "Digital": digital_contrib.sum() / df["digital_spend"].sum(),
    "Radio":   radio_contrib.sum()   / df["radio_spend"].sum(),
}
```

### Step 5: Budget Optimization (SciPy SLSQP)

Maximize sales subject to budget constraint:

$$\max_{x_{TV}, x_{Dig}, x_{Rad}} \sum_{c} \beta_c \cdot H(x_c, \alpha_c, K_c)$$

$$\text{s.t. } x_{TV} + x_{Dig} + x_{Rad} = \text{Budget}$$

```python
def channel_sales(spend_tv, spend_dig, spend_rad):
    tv_s  = coef[1] * hill(spend_tv,  alpha=2.0, K=K_tv)
    dig_s = coef[2] * hill(spend_dig, alpha=1.5, K=K_dig)
    rad_s = coef[3] * hill(spend_rad, alpha=1.8, K=K_rad)
    return tv_s + dig_s + rad_s

result = minimize(
    lambda x: -channel_sales(*x),       # Negative for maximization
    x0=[BUDGET/3]*3,
    method="SLSQP",
    constraints=[{"type":"eq", "fun": lambda x: x.sum() - BUDGET}],
    bounds=[(0, 15000), (0, 15000), (0, 8000)]
)
```

### Excel Output Structure

The model exports an Excel workbook with:

| Sheet               | Contents                                   |
| ------------------- | ------------------------------------------ |
| Data                | Raw weekly data                            |
| Model               | R², coefficients, p-values, ROI            |
| Solver_Optimisation | Solver-ready cells for budget optimization |
| Response_Curves     | Marginal response data for charting        |

---

## Model 2: Bayesian Hierarchical Regression

**File**: [mmm_model2_bayesian.py](mmm_model2_bayesian.py)

### Why Bayesian?

- **Uncertainty quantification**: Posterior distributions for all parameters
- **Regularization**: Priors prevent overfitting
- **Robustness**: Better handling of multicollinearity and small samples

### Model Structure

```
                    ┌─────────────────────────────────┐
                    │         PRIORS                  │
                    │                                 │
                    │  α ~ TruncatedNormal(μ, σ)      │
                    │  K ~ Beta(4, 4)                 │
                    │  β ~ HalfNormal(σ)              │
                    └────────────┬────────────────────┘
                                 │
                                 ▼
┌─────────────┐    ┌─────────────────────────────────┐
│  Adstock    │───▶│       HILL SATURATION           │
│  (fixed λ)  │    │   sat = x^α / (x^α + K^α)       │
└─────────────┘    └────────────┬────────────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────────────┐
                    │      LINEAR COMBINATION         │
                    │  μ = base + Σ β_c · sat_c       │
                    └────────────┬────────────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────────────┐
                    │        LIKELIHOOD               │
                    │  y ~ Normal(μ, σ)               │
                    └─────────────────────────────────┘
```

### Prior Specification

```python
with pm.Model() as mmm_bayes:
    # Saturation shape priors (informative)
    alpha_tv  = pm.TruncatedNormal("alpha_tv",  mu=2.0, sigma=0.5, lower=0.5, upper=5.0)
    alpha_dig = pm.TruncatedNormal("alpha_dig", mu=1.5, sigma=0.5, lower=0.5, upper=5.0)
    alpha_rad = pm.TruncatedNormal("alpha_rad", mu=1.8, sigma=0.5, lower=0.5, upper=5.0)

    # Half-saturation priors (Beta for [0,1] normalized space)
    K_tv  = pm.Beta("K_tv",  alpha=4, beta=4)
    K_dig = pm.Beta("K_dig", alpha=4, beta=4)
    K_rad = pm.Beta("K_rad", alpha=4, beta=4)

    # Channel coefficients (positive: spend can't hurt)
    beta_tv  = pm.HalfNormal("beta_tv",  sigma=0.4)
    beta_dig = pm.HalfNormal("beta_dig", sigma=0.4)
    beta_rad = pm.HalfNormal("beta_rad", sigma=0.2)

    # Control effects
    beta_price  = pm.Normal("beta_price",  mu=-0.05, sigma=0.2)
    beta_promo  = pm.HalfNormal("beta_promo", sigma=0.05)
    beta_season = pm.Normal("beta_season", mu=0.0, sigma=0.05)
    base        = pm.HalfNormal("base", sigma=0.8)

    # Likelihood
    sigma = pm.HalfNormal("sigma", sigma=0.05)
    pm.Normal("sales_obs", mu=mu, sigma=sigma, observed=y)
```

### MAP Estimation

Maximum A Posteriori (MAP) provides point estimates:

```python
with mmm_bayes:
    map_est = pm.find_MAP(method="L-BFGS-B", progressbar=False, maxeval=8000)
```

### MCMC Sampling

Full posterior via No-U-Turn Sampler (NUTS):

```python
with mmm_bayes:
    trace = pm.sample(
        draws=800,           # Posterior samples
        tune=400,            # Warmup/adaptation
        chains=2,            # Independent chains
        target_accept=0.88,  # Acceptance rate (higher = more conservative)
        initvals=map_est,    # Initialize at MAP
    )
```

### Posterior Predictive Check

```python
with mmm_bayes:
    ppc = pm.sample_posterior_predictive(trace)

# 95% credible interval
ppc_mean = ppc.posterior_predictive["sales_obs"].mean(axis=0)
ppc_lo   = np.percentile(ppc, 2.5, axis=0)
ppc_hi   = np.percentile(ppc, 97.5, axis=0)
```

### ROI with Uncertainty

```python
# Posterior samples for ROI
tv_roi_samples = trace.posterior["beta_tv"].values.flatten() * sales_max / tv_spend_mean

print(f"TV ROI: {np.mean(tv_roi_samples):.1f}x  "
      f"HDI=[{np.percentile(tv_roi_samples, 3):.1f}, "
      f"{np.percentile(tv_roi_samples, 97):.1f}]")
```

---

## Adam Optimizer for Budget Allocation

**File**: [mmm_adam_optimizer.py](mmm_adam_optimizer.py)

### Why Adam?

- **Gradient-based**: Efficient optimization for smooth objectives
- **Adaptive learning rates**: Handles different parameter scales
- **Softmax parameterization**: Automatically satisfies budget constraint

### Softmax Budget Allocation

Instead of optimizing spend directly (which requires explicit constraints), we optimize **logits** that pass through softmax:

$$w_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
$$x_i = w_i \cdot \text{Budget}$$

This ensures $\sum x_i = \text{Budget}$ without explicit constraints.

### Adam Update Rules

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}$$
$$\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_{t+1} = \theta_t + \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

Where:

- $g_t$ = gradient at step $t$
- $\beta_1 = 0.9$ (momentum decay)
- $\beta_2 = 0.999$ (RMSprop decay)
- $\eta = 0.1$ (learning rate)
- $\epsilon = 10^{-8}$ (numerical stability)

### Gradient Computation

Using the chain rule for softmax:

$$\frac{\partial L}{\partial z_i} = \text{Budget} \cdot \sum_j \frac{\partial L}{\partial x_j} \cdot \frac{\partial x_j}{\partial z_i}$$

The Jacobian of softmax is:
$$\frac{\partial w_j}{\partial z_i} = w_i(\delta_{ij} - w_j)$$

```python
def grad_logits(logits):
    """Analytical gradient via chain rule."""
    w = np.exp(logits - logits.max())
    w = w / w.sum()
    spends = w * BUDGET

    # dL/dspend (marginal response from Hill function)
    ds = np.array([PARAMS["beta"][i] * hill_grad(spends[i], PARAMS["alpha"][i], PARAMS["K"][i])
                   for i in range(3)])

    # dL/dlogits = BUDGET · (diag(w) - ww^T) · ds
    J = np.diag(w) - np.outer(w, w)
    return BUDGET * J @ ds
```

### Hill Gradient

$$\frac{\partial H}{\partial x} = \frac{\alpha K^\alpha x^{\alpha-1}}{(x^\alpha + K^\alpha)^2}$$

```python
def hill_grad(x, alpha, K):
    n = x**alpha
    d = n + K**alpha
    return alpha * K**alpha * x**(alpha-1) / d**2
```

### Full Optimization Loop

```python
def adam_optimise(lr=0.1, n_iter=3000, beta1=0.9, beta2=0.999, eps=1e-8):
    logits = np.zeros(3)
    m = np.zeros(3)
    v = np.zeros(3)

    for t in range(1, n_iter+1):
        g = grad_logits(logits)

        # Momentum update
        m = beta1*m + (1-beta1)*g
        v = beta2*v + (1-beta2)*g**2

        # Bias correction
        m_hat = m / (1-beta1**t)
        v_hat = v / (1-beta2**t)

        # Parameter update (gradient ASCENT for maximization)
        logits = logits + lr * m_hat / (np.sqrt(v_hat) + eps)

    # Convert logits to spend allocation
    w = np.exp(logits - logits.max())
    w /= w.sum()
    return w * BUDGET
```

---

## Results Summary

### Model Comparison

| Metric      | Linear Regression          | Bayesian                     |
| ----------- | -------------------------- | ---------------------------- |
| R²          | ~0.94                      | ~0.93                        |
| MAPE        | ~2.5%                      | ~2.8%                        |
| Uncertainty | Point estimates + p-values | Full posterior distributions |
| Computation | Fast (~seconds)            | Slower (~minutes)            |

### Recovered Parameters vs Ground Truth

| Parameter | True | Linear | Bayesian     |
| --------- | ---- | ------ | ------------ |
| λ_TV      | 0.75 | ~0.75  | 0.70 (fixed) |
| λ_Digital | 0.30 | ~0.30  | 0.30 (fixed) |
| λ_Radio   | 0.50 | ~0.50  | 0.50 (fixed) |

### Optimal Budget Allocation

For a £20,000 weekly budget:

| Channel | Equal Split | Optimized | Change  |
| ------- | ----------- | --------- | ------- |
| TV      | £6,667      | ~£8,500   | +£1,833 |
| Digital | £6,667      | ~£7,200   | +£533   |
| Radio   | £6,667      | ~£4,300   | -£2,367 |

**Key Insight**: TV and Digital should receive more budget due to higher marginal returns at current spend levels.

### Visualization Outputs

Each model generates comprehensive visualizations:

1. **Actual vs Fitted Sales** — Time series comparison with confidence bands
2. **Sales Decomposition** — Pie chart and stacked area showing contribution by driver
3. **Saturation Curves** — Diminishing returns for each channel with optimal spend markers
4. **ROI Comparison** — Bar chart of return per £ spent by channel
5. **Budget Reallocation** — Current vs optimal spend allocation
6. **Residual Plot** — Model diagnostics

---

## Quick Start

```bash
# 1. Generate synthetic data
python mmm_data.py

# 2. Run linear regression model
python mmm_model1_linear.py

# 3. Run Bayesian model
python mmm_model2_bayesian.py

# 4. Run Adam optimizer
python mmm_adam_optimizer.py
```

### Dependencies

```
numpy
pandas
matplotlib
scipy
statsmodels
pymc
arviz
openpyxl
```

---

## References

1. **Adstock**: Broadbent, S. (1979). "One Way TV Advertisements Work"
2. **Hill Function**: Hill, A.V. (1910). "The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves"
3. **Marketing Mix Modeling**: Jin, Y. et al. (2017). "Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects"
4. **Adam Optimizer**: Kingma, D.P. & Ba, J. (2015). "Adam: A Method for Stochastic Optimization"
5. **PyMC**: Salvatier, J., Wiecki, T.V., & Fonnesbeck, C. (2016). "Probabilistic programming in Python using PyMC3"
