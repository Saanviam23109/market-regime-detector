import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ── 1. Download S&P 500 data ─────────────────────────────────────────
print("Downloading S&P 500 data...")
data = yf.download("^GSPC", start="2018-01-01", end="2024-01-01")

# Use closing prices
df = data[["Close"]].copy()
df.dropna(inplace=True)

print(f"Downloaded {len(df)} days of S&P 500 data")
print(df.head())

# ── 2. Engineer Features ─────────────────────────────────────────────
# Daily returns
df["returns"] = df["Close"].pct_change()

# Volatility — 20-day rolling standard deviation of returns
df["volatility"] = df["returns"].rolling(window=20).std()

# Momentum — 20-day price change
df["momentum"] = df["Close"].pct_change(periods=20)

# Trend strength — ratio of current price to 50-day moving average
df["trend"] = df["Close"] / df["Close"].rolling(window=50).mean()

# Drop NaN rows created by rolling calculations
df.dropna(inplace=True)

print(f"\nFeatures engineered. Shape: {df.shape}")
print(df[["volatility", "momentum", "trend"]].describe())

# ── 3. K-Means Clustering ────────────────────────────────────────────
# Scale features so no single one dominates
features = ["volatility", "momentum", "trend"]
scaler = StandardScaler()
X = scaler.fit_transform(df[features])

# Fit K-Means with 3 clusters — Bull, Bear, Volatile
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["regime"] = kmeans.fit_predict(X)

# ── 4. Label regimes based on average momentum ───────────────────────
# Cluster with highest momentum = Bull
# Cluster with lowest momentum = Bear
# Remaining = Volatile
regime_stats = df.groupby("regime")["momentum"].mean()
sorted_regimes = regime_stats.sort_values()

df["regime_label"] = df["regime"].map({
    sorted_regimes.index[0]: "Bear",
    sorted_regimes.index[1]: "Volatile",
    sorted_regimes.index[2]: "Bull"
})

# Print regime summary
print("\n Regime Summary:")
print(df["regime_label"].value_counts())
print("\nAverage stats per regime:")
df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
print(df.groupby("regime_label")[["volatility", "momentum", "trend"]].mean().round(4))

# ── 5. Visualize Regimes on Price Chart ─────────────────────────────
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("S&P 500 Market Regime Detector", fontsize=14, fontweight="bold")

# Color mapping
colors = {"Bull": "green", "Bear": "red", "Volatile": "orange"}

# ── Top chart: Price colored by regime ──────────────────────────────
for regime in ["Bull", "Bear", "Volatile"]:
    mask = df["regime_label"] == regime
    ax1.scatter(df.index[mask], df["Close"][mask],
                c=colors[regime], s=2, label=regime, alpha=0.7)

ax1.set_ylabel("S&P 500 Price")
ax1.set_title("Price colored by Market Regime")
ax1.legend(markerscale=5)
ax1.grid(alpha=0.3)

# ── Bottom chart: Volatility by regime ──────────────────────────────
for regime in ["Bull", "Bear", "Volatile"]:
    mask = df["regime_label"] == regime
    ax2.scatter(df.index[mask], df["volatility"][mask],
                c=colors[regime], s=2, label=regime, alpha=0.7)

ax2.set_ylabel("Volatility (20-day rolling std)")
ax2.set_title("Volatility colored by Market Regime")
ax2.legend(markerscale=5)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("regime_detection.png", dpi=150)
plt.show()
print("\n Chart saved as regime_detection.png")

# ── 6. Analyze Pairs Trading Performance by Regime ───────────────────
# Download PEP and XOM data to recreate pairs trading signals
print("\nAnalyzing pairs trading performance by regime...")
pairs_data = yf.download(["PEP", "XOM"], start="2018-01-01", end="2024-01-01")["Close"]
pairs_data.dropna(inplace=True)

# Flatten column names
pairs_data.columns = [col[0] if isinstance(col, tuple) else col for col in pairs_data.columns]

# Recreate spread and z-score
spread = pairs_data["PEP"] - pairs_data["XOM"]
zscore = (spread - spread.mean()) / spread.std()

# Align with regime dataframe
combined = df[["regime_label"]].copy()
combined["zscore"] = zscore
combined["returns"] = (pairs_data["PEP"].pct_change() - pairs_data["XOM"].pct_change())
combined.dropna(inplace=True)

# Generate positions
position = 0
positions = []
for i in range(len(combined)):
    if zscore.iloc[i] < -2:
        position = 1
    elif zscore.iloc[i] > 2:
        position = -1
    elif abs(zscore.iloc[i]) < 0.5:
        position = 0
    positions.append(position)

combined["position"] = positions
combined["strategy_returns"] = combined["position"].shift(1) * combined["returns"]

# Performance by regime
print("\n Pairs Trading Performance by Market Regime:")
regime_performance = combined.groupby("regime_label")["strategy_returns"].agg(
    Total_Return=lambda x: (1 + x).prod() - 1,
    Avg_Daily_Return=lambda x: x.mean(),
    Days=lambda x: len(x)
).round(4)
print(regime_performance)

# ── 7. Plot performance by regime ────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

regimes = regime_performance.index.tolist()
returns = (regime_performance["Total_Return"] * 100).tolist()
bar_colors = ["green" if r > 0 else "red" for r in returns]

bars = ax.bar(regimes, returns, color=bar_colors, alpha=0.8, edgecolor="black")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Pairs Trading Strategy Returns by Market Regime", fontweight="bold")
ax.set_ylabel("Total Return (%)")
ax.set_xlabel("Market Regime")

for bar, val in zip(bars, returns):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            f"{val:.1f}%",
            ha="center", fontweight="bold")

ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("regime_performance.png", dpi=150)
plt.show()
print("\n Chart saved as regime_performance.png")