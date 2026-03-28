# 📊 India Market Intelligence Dashboard

CFO / Director-level Portfolio Analytics | March 28, 2026

---

## 🚀 Deploy to Streamlit Cloud (GitHub) — 3 Steps

1. **Push to GitHub** — commit this entire folder to a public (or private) repo
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → click **"New app"**
3. Select your **repo**, branch (`main`), main file = **`app.py`** → click **Deploy**

Live in ~2 minutes. Free tier is sufficient.

---

## 💻 Run Locally

```bash
unzip India_Market_Dashboard_v2.zip
cd dashboard_v2
pip install -r requirements.txt
streamlit run app.py
```

Opens at **http://localhost:8501**

---

## 📁 Structure

```
dashboard_v2/
├── app.py                    ← Complete self-contained Streamlit app
├── requirements.txt          ← 5 dependencies
├── README.md
├── .streamlit/
│   └── config.toml           ← Dark theme pre-configured
└── data/                     ← All 12 real NSE/BSE data files
    ├── MW-NIFTY-50-28-Mar-2026.csv
    ├── 01_stock_prices_mar27_2026.csv
    ├── 02_fii_dii_flows.csv
    ├── 03_macro_indicators.csv
    ├── 04_sector_performance.csv
    ├── 05_risk_metrics.csv
    ├── 06_daily_price_history.csv
    ├── 07_correlation_matrix.csv
    ├── top10nifty50_270326.csv
    ├── ind_close_all_27032026.csv
    ├── NIFTY_LARGEMIDCAP_250-28-09-2025-to-28-03-2026.csv
    └── NIFTY_NEXT_50-28-09-2025-to-28-03-2026.csv
```

---

## 🔑 The Fix from v1

The original error was:
```
FileNotFoundError: MW-NIFTY-50-28-Mar-2026.csv
```

**Root cause:** `os.path.dirname(__file__)` returned an empty string on Streamlit Cloud
because the app was run with a relative path.

**Fix applied in v2:**
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # abspath() is the key
DATA_DIR = os.path.join(BASE_DIR, "data")
```

`os.path.abspath(__file__)` always resolves to the true absolute path of `app.py`
regardless of the working directory — this is guaranteed to work on Streamlit Cloud,
locally, and in any CI/CD environment.

---

## 📊 9 Dashboard Pages

| Page | KPIs & Charts |
|------|--------------|
| 🏠 Executive Summary | 7 live KPIs, index table, FII/DII chart, sector bar, top movers, analyst insights |
| 📈 Return Analysis | Total return, CAGR, normalised chart, 63D rolling, alpha vs benchmark |
| ⚠️ Risk Analysis | Sharpe, Sortino, Beta, VaR 95%/99%, volatility scatter, risk table |
| 🧩 Portfolio Structure | Sector pie, top-10 bar, allocation pie, live watchlist |
| 🔗 Correlation | 10×10 heatmap, interpretation guide, rolling 63D correlation |
| 📉 Drawdown & Stress | Drawdown curves, candlestick + volume, stress scenarios |
| 🌍 Macro & Sentiment | 8 macro KPIs, FII/NIFTY dual-axis, macro table, sentiment bar |
| 🤖 Predictive Signals | MA(20/50/200), RSI(14), rolling volatility, signal summary |
| 📰 News Intelligence | 8 news cards, sensitivity matrix (Bear/Base/Bull), risk dashboard |

---

*Not investment advice. Data sourced from NSE, BSE, NSDL — March 2026.*
