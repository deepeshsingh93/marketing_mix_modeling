"""
Synthetic MMM dataset — 3 years weekly data
Brand: FreshBite snack food
Channels: TV, Digital, Radio
Controls: Price index, Promotions, Seasonality
True parameters known for validation
"""
import numpy as np
import pandas as pd
np.random.seed(2024)

N_WEEKS = 156  # 3 years

# ── True model parameters ──────────────────────────────────────────────────────
TRUE = {
    "base":          5000,
    # Adstock decay rates
    "lambda_tv":     0.75,   # slow — TV has long memory
    "lambda_digital":0.30,   # fast — digital is direct response
    "lambda_radio":  0.50,   # medium
    # Saturation (Hill α — shape; K — half-saturation)
    "alpha_tv":      2.0,
    "K_tv":          120.0,
    "alpha_digital": 1.5,
    "K_digital":     80.0,
    "alpha_radio":   1.8,
    "K_radio":       40.0,
    # Channel ROI coefficients (max contribution)
    "beta_tv":       3500,
    "beta_digital":  2800,
    "beta_radio":    1200,
    # Controls
    "beta_price":    -800,   # higher price → lower sales
    "beta_promo":    600,    # promotions boost sales
    "noise_sd":      150,
}

weeks = pd.date_range("2021-01-04", periods=N_WEEKS, freq="W-MON")

# ── Spend (£ thousands) ────────────────────────────────────────────────────────
# Seasonal TV bursts, always-on digital, periodic radio
tv_spend = np.zeros(N_WEEKS)
for start, dur, amt in [(0,8,180),(26,6,150),(52,10,200),(78,6,140),(104,8,180),(130,6,160)]:
    tv_spend[start:start+dur] = amt + np.random.normal(0,15,dur).clip(0)

digital_spend = 60 + 20*np.sin(np.linspace(0,6*np.pi,N_WEEKS)) + np.random.normal(0,8,N_WEEKS)
digital_spend = digital_spend.clip(20)

radio_spend = np.zeros(N_WEEKS)
for start, dur, amt in [(4,4,80),(30,3,70),(56,4,90),(82,3,75),(108,4,85),(134,3,72)]:
    radio_spend[start:start+dur] = amt + np.random.normal(0,10,dur).clip(0)

# ── Adstock transformation ─────────────────────────────────────────────────────
def adstock(spend, lam):
    out = np.zeros_like(spend, dtype=float)
    out[0] = spend[0]
    for t in range(1, len(spend)):
        out[t] = spend[t] + lam * out[t-1]
    return out

tv_ads  = adstock(tv_spend,      TRUE["lambda_tv"])
dig_ads = adstock(digital_spend, TRUE["lambda_digital"])
rad_ads = adstock(radio_spend,   TRUE["lambda_radio"])

# ── Saturation (Hill function) ─────────────────────────────────────────────────
def hill(x, alpha, K):
    return x**alpha / (x**alpha + K**alpha)

tv_sat  = hill(tv_ads,  TRUE["alpha_tv"],      TRUE["K_tv"])
dig_sat = hill(dig_ads, TRUE["alpha_digital"], TRUE["K_digital"])
rad_sat = hill(rad_ads, TRUE["alpha_radio"],   TRUE["K_radio"])

# ── Control variables ──────────────────────────────────────────────────────────
price_idx = 1.0 + 0.1*np.sin(np.linspace(0,4*np.pi,N_WEEKS)) + np.random.normal(0,0.02,N_WEEKS)
promo     = np.zeros(N_WEEKS)
for w in [10,22,36,48,62,74,88,100,114,126,140,152]:
    if w < N_WEEKS:
        promo[w] = 1

week_num  = np.arange(N_WEEKS)
seasonality = np.sin(2*np.pi*week_num/52) + 0.5*np.sin(4*np.pi*week_num/52)

# ── Sales ──────────────────────────────────────────────────────────────────────
sales = (
    TRUE["base"]
    + TRUE["beta_tv"]      * tv_sat
    + TRUE["beta_digital"] * dig_sat
    + TRUE["beta_radio"]   * rad_sat
    + TRUE["beta_price"]   * (price_idx - 1.0)
    + TRUE["beta_promo"]   * promo
    + 400 * seasonality
    + np.random.normal(0, TRUE["noise_sd"], N_WEEKS)
).clip(0)

df = pd.DataFrame({
    "week":           weeks,
    "sales":          sales.round(0),
    "tv_spend":       tv_spend.round(1),
    "digital_spend":  digital_spend.round(1),
    "radio_spend":    radio_spend.round(1),
    "price_idx":      price_idx.round(4),
    "promo":          promo.astype(int),
    "seasonality":    seasonality.round(4),
    # Pre-computed transformed variables
    "tv_adstock":     tv_ads.round(2),
    "dig_adstock":    dig_ads.round(2),
    "rad_adstock":    rad_ads.round(2),
    "tv_sat":         tv_sat.round(6),
    "dig_sat":        dig_sat.round(6),
    "rad_sat":        rad_sat.round(6),
})

df.to_csv("mmm_data.csv", index=False)
print(f"Dataset: {df.shape}")
print(df.describe()[["sales","tv_spend","digital_spend","radio_spend"]].round(1))
print(f"\nTrue base : {TRUE['base']}")
print(f"Mean sales: {sales.mean():.0f}")
print(f"Base %    : {TRUE['base']/sales.mean()*100:.1f}%")
