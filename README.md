# Market Regime Detector

A machine learning model that identifies market regimes in the S&P 500 using K-Means clustering, and analyzes how a pairs trading strategy performs across different market conditions.

## What it does
- Downloads 6 years of real S&P 500 data (2018–2024)
- Engineers three features: volatility, momentum, and trend strength
- Uses K-Means clustering (scikit-learn) to identify 3 distinct market regimes
- Labels regimes as Bull, Bear, or Volatile based on momentum characteristics
- Connects to pairs trading strategy to analyze performance by regime

## Key Finding
The pairs trading strategy performs dramatically differently across regimes:

| Regime | Total Return | Days | Insight |
|--------|-------------|------|---------|
| Volatile | +36.89% | 404 | Strategy thrives — mean reversion dominates |
| Bull | -0.46% | 1032 | Strategy flat — trending markets kill mean reversion |
| Bear | 0.00% | 24 | No signals triggered — too few opportunities |

**Conclusion:** The pairs trading strategy is a volatility harvesting strategy — it should only be deployed in volatile, mean-reverting market conditions, not during strong bull trends.

## Charts
### Market Regimes on S&P 500 Price
![Regime Chart](regime_detection.png)

### Pairs Trading Performance by Regime
![Performance Chart](regime_performance.png)

## Tech Stack
- Python 3
- pandas, numpy, matplotlib
- yfinance (market data)
- scikit-learn (K-Means clustering, StandardScaler)

## How to run
```bash
pip install yfinance pandas numpy matplotlib scikit-learn
python main.py
```

## Key Concepts
- **K-Means Clustering:** Unsupervised ML algorithm that groups data points into k clusters based on feature similarity
- **Market Regime:** Distinct states of market behavior characterized by different volatility, momentum, and trend profiles
- **Volatility Harvesting:** A strategy that generates returns specifically from price oscillation rather than directional trends
- **Feature Engineering:** Transforming raw price data into meaningful signals — volatility, momentum, trend strength

## Connection to Pairs Trading
This project is the second part of a two-project quantitative finance series:
1. [Pairs Trading Signal Detector](https://github.com/YOURUSERNAME/pairs-trading-signal) — identifies when to trade
2. **Market Regime Detector** (this project) — identifies what kind of market you're in

Together they form a complete systematic trading framework.