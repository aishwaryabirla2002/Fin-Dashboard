"""
India Market Intelligence Dashboard
CFO / Director-level Portfolio Analytics | March 2026
Streamlit Cloud compatible — all paths use os.path relative to this file
"""

import os
import sys
import warnings
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="India Market Intelligence | March 2026",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# PATH HELPER — works locally AND on Streamlit Cloud
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

def dp(filename: str) -> str:
    """Return absolute path to a data file — safe on every platform."""
    return os.path.join(DATA_DIR, filename)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0d1117;color:#e6edf3;}
[data-testid="stSidebar"]{background:#161b22;border-right:1px solid #30363d;}
[data-testid="stHeader"]{background:transparent;}
h1,h2,h3{color:#e6edf3!important;font-family:'Segoe UI',sans-serif;}
p,li,label,.stMarkdown{color:#8b949e;font-family:'Segoe UI',sans-serif;}

.kcard{background:#161b22;border:1px solid #30363d;border-radius:10px;
       padding:14px 16px;text-align:center;margin:3px 0;}
.kl{font-size:10px;color:#8b949e;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;}
.kv{font-size:22px;font-weight:700;font-family:'Segoe UI',sans-serif;}
.ks{font-size:11px;margin-top:3px;}
.ku{color:#3fb950;} .kd{color:#f85149;} .kw{color:#e3b341;} .kn{color:#58a6ff;}

.ncard{background:#161b22;border-left:4px solid;border-radius:8px;
       padding:13px 15px;margin:7px 0;}
.ntag{font-size:10px;font-weight:700;letter-spacing:1px;
      padding:2px 7px;border-radius:4px;display:inline-block;margin-bottom:6px;}
.nh{font-size:14px;font-weight:600;color:#e6edf3;margin:4px 0;}
.nm{font-size:11px;color:#8b949e;}
.nb{font-size:12px;color:#8b949e;line-height:1.6;margin-top:5px;}

.ibox{background:#1c2128;border:1px solid #30363d;border-radius:9px;
      padding:14px 16px;margin:7px 0;}
.ititle{font-size:11px;font-weight:700;color:#58a6ff;text-transform:uppercase;
        letter-spacing:1px;margin-bottom:8px;}
.irow{font-size:12px;color:#8b949e;margin:5px 0;line-height:1.5;}
.irow strong{color:#e6edf3;}

.sh{background:#161b22;border-left:4px solid #58a6ff;padding:10px 14px;
    border-radius:0 7px 7px 0;margin:18px 0 12px;}
.st2{font-size:15px;font-weight:700;color:#e6edf3;margin:0;}
.ss{font-size:11px;color:#8b949e;margin:2px 0 0;}

.badge{display:inline-block;font-size:10px;font-weight:700;
       padding:2px 8px;border-radius:20px;letter-spacing:.5px;}
.bx{background:#3d1f1f;color:#f85149;}
.bh{background:#2d2008;color:#e3b341;}
.bm{background:#1a2438;color:#58a6ff;}
.bl{background:#162217;color:#3fb950;}

div[data-testid="metric-container"]{background:#161b22;border:1px solid #30363d;
  border-radius:10px;padding:12px;}
.stTabs [data-baseweb="tab"]{background:transparent;color:#8b949e;border-radius:8px 8px 0 0;}
.stTabs [aria-selected="true"]{background:#161b22;color:#e6edf3!important;
  border-top:2px solid #58a6ff;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYTICS HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def safe_cagr(s: pd.Series, n: int = 252) -> float:
    s = s.dropna()
    if len(s) < 2 or s.iloc[0] == 0:
        return np.nan
    return float((s.iloc[-1] / s.iloc[0]) ** (n / len(s)) - 1)

def safe_sharpe(ret: pd.Series, rf: float = 0.0525, n: int = 252) -> float:
    ret = ret.dropna()
    if len(ret) < 10:
        return np.nan
    rf_d = (1 + rf) ** (1 / n) - 1
    ex = ret - rf_d
    std = ex.std()
    return float(ex.mean() / std * np.sqrt(n)) if std != 0 else np.nan

def safe_sortino(ret: pd.Series, rf: float = 0.0525, n: int = 252) -> float:
    ret = ret.dropna()
    if len(ret) < 10:
        return np.nan
    rf_d = (1 + rf) ** (1 / n) - 1
    ex = ret - rf_d
    dn = ret[ret < 0].std()
    return float(ex.mean() / dn * np.sqrt(n)) if dn != 0 else np.nan

def safe_maxdd(s: pd.Series) -> float:
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    roll_max = s.cummax()
    dd = (s - roll_max) / roll_max
    return float(dd.min())

def safe_var(ret: pd.Series, conf: float = 0.95) -> float:
    ret = ret.dropna()
    if len(ret) < 10:
        return np.nan
    return float(np.percentile(ret, (1 - conf) * 100))

def safe_beta(sr: pd.Series, mr: pd.Series) -> float:
    df = pd.concat([sr, mr], axis=1).dropna()
    if len(df) < 10:
        return np.nan
    try:
        c = np.cov(df.iloc[:, 0].values, df.iloc[:, 1].values)
        return float(c[0, 1] / c[1, 1]) if c[1, 1] != 0 else np.nan
    except Exception:
        return np.nan

def dd_series(s: pd.Series) -> pd.Series:
    s = s.dropna()
    return (s - s.cummax()) / s.cummax() * 100

def calc_rsi(s: pd.Series, w: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(w).mean()
    loss = (-delta.clip(upper=0)).rolling(w).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY LAYOUT DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#8b949e", family="Segoe UI"),
    xaxis=dict(gridcolor="#21262d", zeroline=False, tickfont=dict(color="#8b949e")),
    yaxis=dict(gridcolor="#21262d", zeroline=False, tickfont=dict(color="#8b949e")),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8b949e")),
    margin=dict(l=50, r=20, t=40, b=50),
)
PAL = ["#58a6ff","#3fb950","#e3b341","#f85149","#bc8cff",
       "#79c0ff","#ffa657","#d2a8ff","#56d364","#ff7b72"]

# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def kpi(label: str, value: str, sub: str = "", cls: str = "kn") -> str:
    return (f'<div class="kcard"><div class="kl">{label}</div>'
            f'<div class="kv {cls}">{value}</div>'
            f'<div class="ks {cls}">{sub}</div></div>')

def section(title: str, sub: str = "") -> str:
    return (f'<div class="sh"><p class="st2">{title}</p>'
            f'<p class="ss">{sub}</p></div>')

def news_card(tag: str, color: str, headline: str,
              meta: str, body: str) -> str:
    return (f'<div class="ncard" style="border-left-color:{color};">'
            f'<span class="ntag" style="background:{color}22;color:{color};">{tag}</span>'
            f'<div class="nh">{headline}</div>'
            f'<div class="nm">{meta}</div>'
            f'<div class="nb">{body}</div></div>')

def insight_box(title: str, rows: list, color: str = "#58a6ff",
                border: str = "#58a6ff") -> str:
    inner = "".join(
        f'<div class="irow"><span style="color:{r[0]};margin-right:7px;">●</span>'
        f'{r[1]}</div>' for r in rows
    )
    return (f'<div class="ibox" style="border-left:4px solid {border};">'
            f'<div class="ititle" style="color:{color};">{title}</div>'
            f'{inner}</div>')

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (cached; uses absolute paths — safe on Streamlit Cloud)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading market data…")
def load_all_data() -> dict:
    """
    Load every CSV.  All paths are constructed via dp() which uses
    os.path.abspath(__file__) — this works identically locally and on
    Streamlit Cloud regardless of the working directory.
    """
    # ── 1. NIFTY 50 live watchlist ─────────────────────────────────────────
    nw = pd.read_csv(dp("MW-NIFTY-50-28-Mar-2026.csv"))
    nw.columns = [c.strip().replace("\n", "").strip() for c in nw.columns]
    nw = nw[nw["SYMBOL"].notna()].copy()
    nw = nw[~nw["SYMBOL"].astype(str).str.contains("NIFTY 50", na=False)].copy()
    for col in ["OPEN","HIGH","LOW","PREV. CLOSE","LTP","CHNG",
                "%CHNG","52W H","52W L","30 D   %CHNG","365 D   %CHNG"]:
        if col in nw.columns:
            nw[col] = pd.to_numeric(
                nw[col].astype(str).str.replace(",","").str.strip(),
                errors="coerce")
    nw = nw.dropna(subset=["LTP"]).reset_index(drop=True)
    nw["SYMBOL"] = nw["SYMBOL"].astype(str).str.strip()

    # ── 2-7. Structured CSVs ───────────────────────────────────────────────
    stocks = pd.read_csv(dp("01_stock_prices_mar27_2026.csv"))
    fii    = pd.read_csv(dp("02_fii_dii_flows.csv"))
    macro  = pd.read_csv(dp("03_macro_indicators.csv"))
    sector = pd.read_csv(dp("04_sector_performance.csv"))
    risk   = pd.read_csv(dp("05_risk_metrics.csv"))

    # ── 6. Daily price history ─────────────────────────────────────────────
    hist = pd.read_csv(dp("06_daily_price_history.csv"))
    hist["Date"] = pd.to_datetime(hist["Date"], errors="coerce")
    hist = hist.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # ── 7. Correlation matrix ──────────────────────────────────────────────
    corr = pd.read_csv(dp("07_correlation_matrix.csv"), index_col=0)

    # ── 8. Top-10 NIFTY weightages ─────────────────────────────────────────
    top10 = pd.read_csv(dp("top10nifty50_270326.csv"))
    top10.columns = [c.strip() for c in top10.columns]
    # Ensure weightage column is numeric
    wt_col = [c for c in top10.columns if "WEIGHT" in c.upper()]
    if wt_col:
        top10[wt_col[0]] = pd.to_numeric(top10[wt_col[0]], errors="coerce")

    # ── 9. All NSE indices snapshot ────────────────────────────────────────
    indices = pd.read_csv(dp("ind_close_all_27032026.csv"))
    indices.columns = [c.strip() for c in indices.columns]

    # ── 10. LargeMidCap 250 history ────────────────────────────────────────
    lm = pd.read_csv(dp("NIFTY_LARGEMIDCAP_250-28-09-2025-to-28-03-2026.csv"))
    lm.columns = [c.strip() for c in lm.columns]
    lm["Date"] = pd.to_datetime(lm["Date"], format="%d-%b-%Y", errors="coerce")
    lm = lm.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # ── 11. NIFTY Next 50 history ──────────────────────────────────────────
    nx = pd.read_csv(dp("NIFTY_NEXT_50-28-09-2025-to-28-03-2026.csv"))
    nx.columns = [c.strip() for c in nx.columns]
    nx["Date"] = pd.to_datetime(nx["Date"], format="%d-%b-%Y", errors="coerce")
    nx = nx.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    return dict(
        nifty_watch=nw, stocks=stocks, fii=fii, macro=macro,
        sector=sector, risk=risk, hist=hist, corr=corr,
        top10=top10, indices=indices, largemidcap=lm, nifty_next50=nx,
    )

# ─────────────────────────────────────────────────────────────────────────────
# LOAD — wrap in try/except so any remaining issue shows a clear message
# ─────────────────────────────────────────────────────────────────────────────
try:
    D = load_all_data()
except Exception as _e:
    st.error(
        f"**Data loading failed.** Please ensure the `data/` folder is present "
        f"in the same directory as `app.py` and all CSV files are included.\n\n"
        f"Error: `{_e}`"
    )
    st.stop()

nw       = D["nifty_watch"]
stocks   = D["stocks"]
fii      = D["fii"]
macro    = D["macro"]
sector   = D["sector"]
risk_df  = D["risk"]
hist     = D["hist"]
corr     = D["corr"]
top10    = D["top10"]
indices  = D["indices"]
lm_hist  = D["largemidcap"]
nx_hist  = D["nifty_next50"]

stock_cols = [c for c in hist.columns if c != "Date"]

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="padding:10px 0 6px;">'
        '<div style="font-size:20px;font-weight:700;color:#e6edf3;">📊 Market Intel</div>'
        '<div style="font-size:11px;color:#8b949e;margin-top:2px;">India Portfolio Analytics</div>'
        '<div style="font-size:10px;color:#3fb950;margin-top:2px;">● Live Data · March 2026</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    page = st.radio(
        "Navigation",
        [
            "🏠 Executive Summary",
            "📈 Return Analysis",
            "⚠️ Risk Analysis",
            "🧩 Portfolio Structure",
            "🔗 Correlation & Diversification",
            "📉 Drawdown & Stress",
            "🌍 Macro & Sentiment",
            "🤖 Predictive Signals",
            "📰 News Intelligence",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    selected_stocks = st.multiselect(
        "Select stocks for analysis",
        options=stock_cols,
        default=["NIFTY50", "TCS", "HDFC Bank", "ICICI Bank", "BEL"],
        max_selections=8,
    )
    if not selected_stocks:
        selected_stocks = ["NIFTY50"]
    st.divider()
    st.markdown(
        '<div style="font-size:10px;color:#484f58;padding-top:6px;">'
        'Not investment advice.<br>Data: NSE / BSE / NSDL · Mar 2026'
        '</div>',
        unsafe_allow_html=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — EXECUTIVE SUMMARY
# ═════════════════════════════════════════════════════════════════════════════
if "Executive Summary" in page:
    st.markdown('<h1 style="font-size:26px;font-weight:700;color:#e6edf3;margin-bottom:2px;">'
                'India Market Intelligence Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="color:#8b949e;font-size:13px;margin-bottom:18px;">'
                'CFO / Director-level Analytics · March 28, 2026 · NSE/BSE Data</p>',
                unsafe_allow_html=True)

    # ── KPI strip ────────────────────────────────────────────────────────────
    k = st.columns(7)
    k[0].markdown(kpi("NIFTY 50", "22,819", "-486 pts (−2.09%)", "kd"), unsafe_allow_html=True)
    k[1].markdown(kpi("SENSEX", "73,583", "-1,690 pts (−2.25%)", "kd"), unsafe_allow_html=True)
    k[2].markdown(kpi("BRENT CRUDE", "$109.9", "+1.72% ↑ DANGER", "kd"), unsafe_allow_html=True)
    k[3].markdown(kpi("USD / INR", "₹94.82", "All-time low", "kd"), unsafe_allow_html=True)
    k[4].markdown(kpi("INDIA VIX", "24.64", "Elevated (norm 12–18)", "kw"), unsafe_allow_html=True)
    k[5].markdown(kpi("NIFTY P/E", "17.5×", "Below 5Y avg 19.6×", "kn"), unsafe_allow_html=True)
    k[6].markdown(kpi("GOLD", "$4,457", "+1.10% Safe haven", "ku"), unsafe_allow_html=True)

    st.divider()

    # ── Index table + FII chart ───────────────────────────────────────────────
    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        st.markdown(section("Index Performance Snapshot", "March 27, 2026"), unsafe_allow_html=True)
        target = [
            "Nifty 50", "Nifty Bank", "Nifty IT", "Nifty Auto",
            "Nifty Metal", "Nifty Pharma", "Nifty FMCG",
            "Nifty PSU Bank", "NIFTY Midcap 100", "NIFTY Smallcap 100",
        ]
        isub = indices[indices["Index Name"].isin(target)].copy()
        isub["Change(%)"] = pd.to_numeric(isub["Change(%)"], errors="coerce")
        isub["P/E"] = pd.to_numeric(isub["P/E"], errors="coerce")
        isub["Closing Index Value"] = pd.to_numeric(
            isub["Closing Index Value"].astype(str).str.replace(",", ""), errors="coerce")

        def fmt_chg(v):
            c = "#3fb950" if v > 0 else "#f85149"
            return f'<span style="color:{c};font-weight:600;">{v:+.2f}%</span>'

        isub["Chg"] = isub["Change(%)"].apply(fmt_chg)
        isub["Close"] = isub["Closing Index Value"].apply(
            lambda x: f"{x:,.1f}" if pd.notna(x) else "")
        isub["PE"] = isub["P/E"].apply(lambda x: f"{x:.1f}x" if pd.notna(x) else "")
        disp = isub[["Index Name", "Close", "Chg", "PE"]].rename(
            columns={"Index Name": "Index"})
        html = (
            disp.to_html(index=False, escape=False, border=0)
            .replace("<table",
                     '<table style="width:100%;border-collapse:collapse;font-size:12px;'
                     'color:#8b949e;"')
            .replace("<th>",
                     '<th style="padding:5px 8px;background:#161b22;color:#e6edf3;'
                     'font-size:11px;border-bottom:1px solid #30363d;text-align:left;">')
            .replace("<td>", '<td style="padding:4px 8px;border-bottom:1px solid #21262d;">')
        )
        st.markdown(html, unsafe_allow_html=True)

    with col_r:
        st.markdown(section("FII vs DII Flows", "12-month capital flow"), unsafe_allow_html=True)
        fig_f = go.Figure()
        bar_c = ["#f85149" if v < 0 else "#3fb950" for v in fii["FII_Net_Cr"]]
        fig_f.add_trace(go.Bar(x=fii["Month"], y=fii["FII_Net_Cr"],
                               name="FII", marker_color=bar_c, opacity=0.85))
        fig_f.add_trace(go.Bar(x=fii["Month"], y=fii["DII_Net_Cr"],
                               name="DII", marker_color="#58a6ff", opacity=0.7))
        fig_f.add_hline(y=0, line_color="#484f58", line_width=1)
        fig_f.update_layout(**PLOT_LAYOUT, height=290, barmode="group",
                            title=dict(text="FII / DII Monthly Flows (₹ Crore)",
                                       font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_f, use_container_width=True)

    st.divider()

    # ── Sector + movers ───────────────────────────────────────────────────────
    ca, cb = st.columns(2)

    with ca:
        st.markdown(section("Sector Returns — FY26 Budget-to-Date"),
                    unsafe_allow_html=True)
        sp2 = sector.dropna(subset=["FY26_BtD_Return_Pct"]).sort_values(
            "FY26_BtD_Return_Pct")
        sc = ["#3fb950" if v > 0 else "#f85149" for v in sp2["FY26_BtD_Return_Pct"]]
        fig_s = go.Figure(go.Bar(
            x=sp2["FY26_BtD_Return_Pct"], y=sp2["Sector"],
            orientation="h", marker_color=sc,
            text=[f"{v:+.1f}%" for v in sp2["FY26_BtD_Return_Pct"]],
            textposition="outside",
            textfont=dict(size=10, color="#8b949e"),
        ))
        fig_s.add_vline(x=7.5, line_dash="dash", line_color="#e3b341",
                        annotation_text="NIFTY +7.5%",
                        annotation_font_color="#e3b341", annotation_font_size=10)
        fig_s.update_layout(**PLOT_LAYOUT, height=380,
                            title=dict(text="Sector Return vs Benchmark",
                                       font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_s, use_container_width=True)

    with cb:
        st.markdown(section("NIFTY 50 Top Movers", "March 27, 2026 close"),
                    unsafe_allow_html=True)
        nm = nw.dropna(subset=["%CHNG"]).sort_values("%CHNG")
        movers = pd.concat([nm.head(5), nm.tail(5)])
        mc = ["#3fb950" if v > 0 else "#f85149" for v in movers["%CHNG"]]
        fig_m = go.Figure(go.Bar(
            x=movers["%CHNG"], y=movers["SYMBOL"],
            orientation="h", marker_color=mc,
            text=[f"{v:+.1f}%" for v in movers["%CHNG"]],
            textposition="outside",
            textfont=dict(size=10, color="#8b949e"),
        ))
        fig_m.add_vline(x=0, line_color="#484f58", line_width=1)
        fig_m.update_layout(**PLOT_LAYOUT, height=380,
                            title=dict(text="Top 5 Gainers & Losers",
                                       font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_m, use_container_width=True)

    # ── Key Insights ──────────────────────────────────────────────────────────
    st.markdown(section("🔥 Key Analyst Insights", "March 28, 2026"),
                unsafe_allow_html=True)
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown(insight_box(
            "📉 Risk Signals",
            [("#f85149", "FII outflows <strong>₹88,180 Cr in March</strong> — 2nd highest ever. YTD ₹1 lakh Cr+"),
             ("#f85149", "Rupee at <strong>₹94.82 all-time low</strong> — 4% fall since conflict"),
             ("#f85149", "<strong>Brent $109.9</strong> — Iran rejected ceasefire proposal"),
             ("#f85149", "HDFC Bank down <strong>26% from 52W high</strong> — SEBI probe")],
            "#f85149", "#f85149"), unsafe_allow_html=True)
    with ic2:
        st.markdown(insight_box(
            "✅ Opportunity Signals",
            [("#3fb950", "NIFTY PE <strong>17.5× below 5Y avg 19.6×</strong> — oversold entry zone"),
             ("#3fb950", "<strong>DII buying ₹42,840 Cr</strong> in March prevents capitulation"),
             ("#3fb950", "IT sector <strong>rupee tailwind</strong> — only gainer on March 27"),
             ("#3fb950", "<strong>Q3 FY26 PAT +9% YoY</strong> — highest earnings in 7 quarters")],
            "#3fb950", "#3fb950"), unsafe_allow_html=True)
    with ic3:
        st.markdown(insight_box(
            "🎯 Decision Triggers",
            [("#e3b341", "<strong>Apr 6</strong>: Trump Iran deadline — ceasefire = NIFTY +10-15%"),
             ("#e3b341", "<strong>Apr 8</strong>: RBI MPC — rate hold; inflation tone critical"),
             ("#e3b341", "<strong>Apr 9-18</strong>: Q4 FY26 earnings — TCS, Infosys, HDFC Bank"),
             ("#58a6ff", "Consensus target: NIFTY <strong>27,200–28,500 by Dec 2026</strong>")],
            "#e3b341", "#e3b341"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — RETURN ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif "Return Analysis" in page:
    st.markdown('<h2 style="color:#e6edf3;">📈 Return Analysis</h2>', unsafe_allow_html=True)
    st.caption("Total Return · CAGR · YTD · Rolling Returns · Benchmark Comparison")

    valid = [s for s in selected_stocks if s in hist.columns]
    if not valid:
        st.warning("No valid stocks selected.")
        st.stop()

    # ── Per-stock metric cards ────────────────────────────────────────────────
    cols = st.columns(len(valid))
    metrics = []
    for i, stk in enumerate(valid):
        s = hist[stk].dropna()
        ret = s.pct_change().dropna()
        tr  = (s.iloc[-1] / s.iloc[0] - 1) * 100
        cg  = safe_cagr(s) * 100
        sh  = safe_sharpe(ret)
        vol = ret.std() * np.sqrt(252) * 100
        mdd = safe_maxdd(s) * 100
        cl  = "ku" if tr > 0 else "kd"
        cols[i].markdown(kpi(stk, f"{tr:+.1f}%", f"CAGR {cg:+.1f}%", cl),
                         unsafe_allow_html=True)
        metrics.append({"Stock": stk, "Total Return %": round(tr, 1),
                        "CAGR %": round(cg, 1), "Sharpe": round(sh, 2) if pd.notna(sh) else "N/A",
                        "Volatility %": round(vol, 1), "Max DD %": round(mdd, 1)})

    st.divider()

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.markdown(section("Performance Metrics"), unsafe_allow_html=True)
    mdf = pd.DataFrame(metrics).set_index("Stock")
    st.dataframe(mdf, use_container_width=True,
                 column_config={
                     "Total Return %": st.column_config.NumberColumn(format="%.1f%%"),
                     "CAGR %": st.column_config.NumberColumn(format="%.1f%%"),
                     "Sharpe": st.column_config.NumberColumn(format="%.2f"),
                     "Volatility %": st.column_config.NumberColumn(format="%.1f%%"),
                     "Max DD %": st.column_config.NumberColumn(format="%.1f%%"),
                 })

    st.divider()

    # ── Charts ────────────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(section("Normalized Price (Base = 100)"), unsafe_allow_html=True)
        fig_n = go.Figure()
        for i, stk in enumerate(valid):
            s = hist[stk].dropna()
            norm = s / s.iloc[0] * 100
            fig_n.add_trace(go.Scatter(
                x=hist["Date"][:len(norm)], y=norm, name=stk,
                line=dict(color=PAL[i % len(PAL)], width=2),
            ))
        fig_n.add_hline(y=100, line_dash="dash", line_color="#484f58")
        fig_n.update_layout(**PLOT_LAYOUT, height=360,
                            title=dict(text="Normalized Performance", font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_n, use_container_width=True)

    with c2:
        st.markdown(section("63-Day Rolling Return (%)"), unsafe_allow_html=True)
        fig_r = go.Figure()
        for i, stk in enumerate(valid):
            roll = hist[stk].pct_change(63) * 100
            fig_r.add_trace(go.Scatter(
                x=hist["Date"], y=roll, name=stk,
                line=dict(color=PAL[i % len(PAL)], width=2),
            ))
        fig_r.add_hline(y=0, line_color="#484f58", line_width=1)
        fig_r.update_layout(**PLOT_LAYOUT, height=360, yaxis_ticksuffix="%",
                            title=dict(text="63-Day Rolling Return", font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_r, use_container_width=True)

    # ── Benchmark comparison ──────────────────────────────────────────────────
    st.markdown(section("Benchmark Comparison vs NIFTY 50"), unsafe_allow_html=True)
    if "NIFTY50" in hist.columns:
        bench = hist["NIFTY50"].pct_change().dropna()
        alpha_rows = []
        for stk in valid:
            if stk == "NIFTY50":
                continue
            s = hist[stk].dropna()
            sr = s.pct_change().dropna()
            alp = (sr.mean() - bench.mean()) * 252 * 100
            b   = safe_beta(sr, bench)
            out = (s.iloc[-1] / s.iloc[0] - hist["NIFTY50"].iloc[-1] / hist["NIFTY50"].iloc[0]) * 100
            alpha_rows.append({
                "Stock": stk,
                "Annualized Alpha %": round(alp, 2),
                "Beta vs NIFTY": round(b, 2) if pd.notna(b) else "N/A",
                "Total Outperformance %": round(out, 1),
            })
        if alpha_rows:
            st.dataframe(pd.DataFrame(alpha_rows).set_index("Stock"), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — RISK ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
elif "Risk Analysis" in page:
    st.markdown('<h2 style="color:#e6edf3;">⚠️ Risk Analysis</h2>', unsafe_allow_html=True)
    st.caption("Volatility · Sharpe · Sortino · Beta · Max Drawdown · VaR 95%/99%")

    r1,r2,r3,r4,r5 = st.columns(5)
    r1.markdown(kpi("INDIA VIX","24.64","Elevated (norm 12-18)","kw"), unsafe_allow_html=True)
    r2.markdown(kpi("NIFTY MAX DD","-13.5%","From Dec 26,326 peak","kd"), unsafe_allow_html=True)
    r3.markdown(kpi("FII MARCH","-₹88K Cr","Record sell streak","kd"), unsafe_allow_html=True)
    r4.markdown(kpi("PCR (PUT/CALL)","0.78","Bearish options tilt","kd"), unsafe_allow_html=True)
    r5.markdown(kpi("RBI REPO","5.25%","On hold — inflation risk","kw"), unsafe_allow_html=True)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(section("Risk Metrics by Stock"), unsafe_allow_html=True)
        st.dataframe(risk_df.set_index("Stock"), use_container_width=True,
                     column_config={
                         "Daily_Vol_Pct":  st.column_config.NumberColumn("Daily Vol%", format="%.2f%%"),
                         "Annual_Vol_Pct": st.column_config.NumberColumn("Annual Vol%", format="%.1f%%"),
                         "Beta":           st.column_config.NumberColumn(format="%.2f"),
                         "Max_DD_Pct":     st.column_config.NumberColumn("Max DD%", format="%.1f%%"),
                         "Sharpe":         st.column_config.NumberColumn(format="%.2f"),
                         "Sortino":        st.column_config.NumberColumn(format="%.2f"),
                         "VaR_95_Pct":     st.column_config.NumberColumn("VaR 95%", format="%.2f%%"),
                         "Alpha_Pct":      st.column_config.NumberColumn("Alpha%", format="%.1f%%"),
                         "Corr_NIFTY":     st.column_config.NumberColumn("Corr NIFTY", format="%.2f"),
                     })

    with c2:
        st.markdown(section("Sharpe vs Volatility Scatter"), unsafe_allow_html=True)
        rs_clean = risk_df.dropna(subset=["Sharpe","Annual_Vol_Pct","Max_DD_Pct"]).copy()
        fig_sc = px.scatter(
            rs_clean, x="Annual_Vol_Pct", y="Sharpe",
            size=rs_clean["Max_DD_Pct"].abs(),
            color="Sharpe",
            color_continuous_scale=["#f85149","#e3b341","#3fb950"],
            hover_name="Stock",
            text="Stock",
            labels={"Annual_Vol_Pct": "Volatility (%)", "Sharpe": "Sharpe Ratio"},
        )
        fig_sc.update_traces(textposition="top center", textfont_size=10)
        fig_sc.add_hline(y=1.0, line_dash="dash", line_color="#e3b341",
                         annotation_text="Sharpe=1", annotation_font_color="#e3b341")
        fig_sc.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             font=dict(color="#8b949e"), height=350,
                             coloraxis_showscale=False, showlegend=False,
                             xaxis=dict(gridcolor="#21262d", ticksuffix="%"),
                             yaxis=dict(gridcolor="#21262d"),
                             margin=dict(l=50,r=20,t=30,b=40))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.divider()

    # ── Computed VaR table ────────────────────────────────────────────────────
    valid = [s for s in selected_stocks if s in hist.columns]
    if valid:
        st.markdown(section("Computed Live Risk Metrics — Selected Stocks"),
                    unsafe_allow_html=True)
        rows = []
        bench_r = hist["NIFTY50"].pct_change().dropna() if "NIFTY50" in hist.columns else None
        for stk in valid:
            s = hist[stk].dropna()
            if len(s) < 20:
                continue
            ret = s.pct_change().dropna()
            rows.append({
                "Stock": stk,
                "VaR 95%": f"{safe_var(ret)*100:.2f}%",
                "VaR 99%": f"{np.percentile(ret.dropna(),1)*100:.2f}%",
                "Sharpe":  f"{safe_sharpe(ret):.2f}",
                "Sortino": f"{safe_sortino(ret):.2f}",
                "Ann.Vol":  f"{ret.std()*np.sqrt(252)*100:.1f}%",
                "Max DD":  f"{safe_maxdd(s)*100:.1f}%",
                "Beta":    f"{safe_beta(ret, bench_r):.2f}" if bench_r is not None else "N/A",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Stock"), use_container_width=True)

    # ── Volatility bar ────────────────────────────────────────────────────────
    st.divider()
    st.markdown(section("Annualized Volatility — All Stocks"), unsafe_allow_html=True)
    rv = risk_df.sort_values("Annual_Vol_Pct")
    vc = ["#3fb950" if v < 16 else "#e3b341" if v < 22 else "#f85149"
          for v in rv["Annual_Vol_Pct"]]
    fig_v = go.Figure(go.Bar(
        x=rv["Annual_Vol_Pct"], y=rv["Stock"], orientation="h",
        marker_color=vc,
        text=[f"{v:.1f}%" for v in rv["Annual_Vol_Pct"]],
        textposition="outside", textfont=dict(size=10, color="#8b949e"),
    ))
    fig_v.add_vline(x=12.4, line_dash="dash", line_color="#58a6ff",
                   annotation_text="NIFTY 12.4%", annotation_font_color="#58a6ff")
    fig_v.update_layout(**PLOT_LAYOUT, height=400, xaxis_ticksuffix="%",
                        title=dict(text="Annualized Volatility (Higher = More Risk)",
                                   font=dict(color="#e6edf3", size=12)))
    st.plotly_chart(fig_v, use_container_width=True)

    st.markdown(insight_box(
        "⚠️ Risk Intelligence",
        [("#f85149","<strong>Tata Motors</strong>: Sharpe 0.72, Max DD -34.8% — worst risk-adjusted profile"),
         ("#f85149","<strong>HDFC Bank</strong>: governance + systemic risk (6.4% NIFTY weight)"),
         ("#3fb950","<strong>TCS & HUL</strong>: best Sharpe (1.42 / 1.28) — defensive anchors"),
         ("#3fb950","<strong>Gold ETF</strong>: Sharpe 0.92 + correlation 0.05 — best hedge available")],
        "#f85149","#f85149"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — PORTFOLIO STRUCTURE
# ═════════════════════════════════════════════════════════════════════════════
elif "Portfolio Structure" in page:
    st.markdown('<h2 style="color:#e6edf3;">🧩 Portfolio Structure & Allocation</h2>',
                unsafe_allow_html=True)
    st.caption("Asset Allocation · Sector Exposure · Top Holdings · Concentration Risk")

    p1,p2,p3,p4 = st.columns(4)
    p1.markdown(kpi("FINANCIALS","33.5%","Dominant — concentration risk","kw"), unsafe_allow_html=True)
    p2.markdown(kpi("IT WEIGHT","13.8%","After -11.5% decline","kw"), unsafe_allow_html=True)
    p3.markdown(kpi("OIL & GAS","12.1%","High crude sensitivity","kd"), unsafe_allow_html=True)
    p4.markdown(kpi("TOP-5 CONC.","47.5%","NIFTY top 5 weight","kw"), unsafe_allow_html=True)

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(section("NIFTY 50 Sector Weights"), unsafe_allow_html=True)
        sw = {"Financial Svcs":33.5,"IT":13.8,"Oil & Gas":12.1,"Automobile":8.4,
              "Consumer":8.0,"Metals":6.2,"Pharma":5.5,"Telecom":5.0,"Others":7.5}
        fig_p1 = go.Figure(go.Pie(
            labels=list(sw.keys()), values=list(sw.values()),
            hole=0.52, marker=dict(colors=PAL, line=dict(color="#0d1117",width=2)),
            textinfo="label+percent", textfont=dict(size=10, color="#e6edf3"),
        ))
        fig_p1.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                             height=310, margin=dict(l=5,r=5,t=5,b=5),
                             annotations=[dict(text="NIFTY 50",x=0.5,y=0.5,
                                              font=dict(size=11,color="#e6edf3"),showarrow=False)])
        st.plotly_chart(fig_p1, use_container_width=True)

    with col2:
        st.markdown(section("Top 10 Holdings (Weight %)"), unsafe_allow_html=True)
        t10 = top10.copy()
        wt_col = [c for c in t10.columns if "WEIGHT" in c.upper()]
        sym_col = [c for c in t10.columns if "SYMBOL" in c.upper() or c.upper() in ("SYMBOL","SECURITY")]
        if wt_col and sym_col:
            t10 = t10.sort_values(wt_col[0], ascending=True)
            fig_t = go.Figure(go.Bar(
                x=t10[wt_col[0]], y=t10[sym_col[0]].astype(str).str.strip(),
                orientation="h", marker_color=PAL[:len(t10)],
                text=[f"{v:.2f}%" for v in t10[wt_col[0]]],
                textposition="outside", textfont=dict(size=10, color="#8b949e"),
            ))
            fig_t.update_layout(**PLOT_LAYOUT, height=310,
                                title=dict(text="Index Weightage %",
                                           font=dict(color="#e6edf3",size=12)))
            st.plotly_chart(fig_t, use_container_width=True)
        else:
            st.info("Weightage column not detected in top10 CSV.")

    with col3:
        st.markdown(section("Suggested Balanced Portfolio"), unsafe_allow_html=True)
        ba = {"Large-cap Equity":40,"Mid-cap Equity":15,"Defence PSU":12,
              "Gold ETF":15,"Pharma/IT Export":10,"Debt/Liquid":8}
        fig_p2 = go.Figure(go.Pie(
            labels=list(ba.keys()), values=list(ba.values()),
            hole=0.5, marker=dict(colors=PAL, line=dict(color="#0d1117",width=2)),
            textinfo="label+percent", textfont=dict(size=9, color="#e6edf3"),
        ))
        fig_p2.update_layout(paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
                             height=310, margin=dict(l=5,r=5,t=5,b=5),
                             annotations=[dict(text="Balanced",x=0.5,y=0.5,
                                              font=dict(size=11,color="#e6edf3"),showarrow=False)])
        st.plotly_chart(fig_p2, use_container_width=True)

    st.divider()
    st.markdown(section("NIFTY 50 Live Watchlist — March 28, 2026"), unsafe_allow_html=True)
    nw_d = nw[["SYMBOL","LTP","%CHNG","52W H","52W L","30 D   %CHNG","365 D   %CHNG"]].copy()
    nw_d.columns = ["Symbol","LTP","Day %","52W High","52W Low","30D %","1Y %"]
    st.dataframe(nw_d, use_container_width=True,
                 column_config={
                     "Day %":  st.column_config.NumberColumn(format="%.2f%%"),
                     "30D %":  st.column_config.NumberColumn(format="%.2f%%"),
                     "1Y %":   st.column_config.NumberColumn(format="%.2f%%"),
                 }, height=420)

    st.markdown(insight_box(
        "🧩 Portfolio Structure Intelligence",
        [("#f85149","<strong>33.5% Financial Services</strong> — RBI policy or FII exit hits index disproportionately"),
         ("#f85149","<strong>Top 5 stocks = 47.5%</strong> of NIFTY — Reliance alone is 10.17%"),
         ("#3fb950","<strong>IT at 13.8%</strong> after -11.5% — compressed valuations = contrarian opportunity"),
         ("#3fb950","15% Gold ETF reduces portfolio drawdown ~8% without sacrificing significant return")],
        "#e3b341","#e3b341"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — CORRELATION & DIVERSIFICATION
# ═════════════════════════════════════════════════════════════════════════════
elif "Correlation" in page:
    st.markdown('<h2 style="color:#e6edf3;">🔗 Correlation & Diversification</h2>',
                unsafe_allow_html=True)
    st.caption("Correlation Matrix · Rolling Correlation · Diversification Insights")

    d1,d2,d3,d4 = st.columns(4)
    d1.markdown(kpi("NIFTY-BANKING","0.88","High — limited diversification","kd"), unsafe_allow_html=True)
    d2.markdown(kpi("NIFTY-GOLD","0.05","Near-zero — ideal hedge","ku"), unsafe_allow_html=True)
    d3.markdown(kpi("NIFTY-USD/INR","-0.61","Natural hedge","ku"), unsafe_allow_html=True)
    d4.markdown(kpi("NIFTY-IT","0.72","High positive","kw"), unsafe_allow_html=True)

    st.divider()

    c1, c2 = st.columns([1.3, 1])

    with c1:
        st.markdown(section("Asset Class Correlation Heatmap"), unsafe_allow_html=True)
        cm = corr.values.tolist()
        labs = list(corr.columns)
        fig_h = go.Figure(go.Heatmap(
            z=cm, x=labs, y=labs,
            colorscale=[[0,"#f85149"],[0.35,"#ff9800"],[0.5,"#21262d"],
                        [0.65,"#1c6bc4"],[1,"#0d47a1"]],
            zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in cm],
            texttemplate="%{text}",
            textfont=dict(size=11, color="#e6edf3"),
            hovertemplate="<b>%{y} vs %{x}</b><br>r = %{z:.2f}<extra></extra>",
            showscale=True,
            colorbar=dict(tickfont=dict(color="#8b949e"),
                          title=dict(text="r", font=dict(color="#8b949e"))),
        ))
        fig_h.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#8b949e"), height=480,
                            xaxis=dict(tickangle=45, tickfont=dict(size=10)),
                            yaxis=dict(tickfont=dict(size=10)),
                            margin=dict(l=110,r=60,t=30,b=120))
        st.plotly_chart(fig_h, use_container_width=True)

    with c2:
        st.markdown(section("Correlation Guide"), unsafe_allow_html=True)
        for bg, tc, rng, lbl, desc in [
            ("#0d47a1","#79c0ff","≥ 0.7","HIGH POSITIVE","Move together — no benefit"),
            ("#1c6bc4","#79c0ff","0.5–0.7","MOD POSITIVE","Similar direction"),
            ("#21262d","#8b949e","0.1–0.5","LOW POSITIVE","Acceptable diversification"),
            ("#21262d","#8b949e","−0.1–0.1","NEAR ZERO","Ideal — independent"),
            ("#7a1f1f","#fca5a5","−0.5–−0.1","NEGATIVE","Partial hedge"),
            ("#9b0000","#fca5a5","< −0.5","STRONG INVERSE","Excellent hedge"),
        ]:
            st.markdown(
                f'<div style="background:{bg};border-radius:6px;padding:7px 11px;margin:4px 0;">'
                f'<span style="color:{tc};font-weight:700;font-size:11px;">{rng} — {lbl}</span>'
                f'<div style="color:#8b949e;font-size:11px;margin-top:2px;">{desc}</div></div>',
                unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(insight_box(
            "🔗 Key Insights",
            [("#f85149","<strong>Banking & NIFTY: 0.88</strong> — systemic concentration risk"),
             ("#3fb950","<strong>Gold ETF: 0.05</strong> — best hedge; 15% reduces DD by ~8%"),
             ("#3fb950","<strong>USD/INR: −0.61</strong> — currency is a natural portfolio hedge"),
             ("#e3b341","<strong>Defence (0.48) + Pharma (0.42)</strong> — genuine diversifiers")],
            "#58a6ff","#58a6ff"), unsafe_allow_html=True)

    # ── Rolling correlation ───────────────────────────────────────────────────
    valid = [s for s in selected_stocks if s in hist.columns]
    if len(valid) >= 2:
        st.divider()
        st.markdown(section("Rolling 63-Day Correlation"), unsafe_allow_html=True)
        s1n, s2n = valid[0], valid[1]
        rc = (hist[s1n].pct_change().dropna()
              .rolling(63).corr(hist[s2n].pct_change().dropna()))
        fig_rc = go.Figure(go.Scatter(
            x=hist["Date"], y=rc, fill="tozeroy",
            fillcolor="rgba(88,166,255,0.1)",
            line=dict(color="#58a6ff", width=2),
            name=f"{s1n} vs {s2n}",
        ))
        fig_rc.add_hline(y=0, line_color="#484f58")
        fig_rc.add_hline(y=0.7, line_dash="dash", line_color="#e3b341",
                         annotation_text="0.7", annotation_font_color="#e3b341")
        fig_rc.update_layout(**PLOT_LAYOUT, height=260,
                             yaxis=dict(range=[-1.1, 1.1], gridcolor="#21262d"),
                             title=dict(text=f"Rolling Correlation: {s1n} vs {s2n}",
                                        font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_rc, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 6 — DRAWDOWN & STRESS
# ═════════════════════════════════════════════════════════════════════════════
elif "Drawdown" in page:
    st.markdown('<h2 style="color:#e6edf3;">📉 Drawdown & Stress Analysis</h2>',
                unsafe_allow_html=True)
    st.caption("Drawdown Curves · Worst Loss Periods · Candlestick History · Stress Scenarios")

    dd1,dd2,dd3,dd4 = st.columns(4)
    dd1.markdown(kpi("NIFTY MAX DD","-13.5%","From Dec 26,326 peak","kd"), unsafe_allow_html=True)
    dd2.markdown(kpi("HDFC BANK DD","-26%","From ₹1,020 52W high","kd"), unsafe_allow_html=True)
    dd3.markdown(kpi("RECOVERY LEVEL","23,500","Decisive close needed","kw"), unsafe_allow_html=True)
    dd4.markdown(kpi("MARCH MTD","-8.5%","Month-to-date loss","kd"), unsafe_allow_html=True)

    st.divider()

    valid = [s for s in selected_stocks if s in hist.columns]
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(section("Drawdown Curves — Selected Stocks"), unsafe_allow_html=True)
        fig_dd = go.Figure()
        for i, stk in enumerate(valid):
            s = hist[stk].dropna()
            ds = dd_series(s)
            fig_dd.add_trace(go.Scatter(
                x=hist["Date"][:len(ds)], y=ds, name=stk,
                line=dict(color=PAL[i % len(PAL)], width=2),
            ))
        fig_dd.add_hline(y=-10, line_dash="dash", line_color="#e3b341",
                         annotation_text="-10%", annotation_font_color="#e3b341",
                         annotation_font_size=10)
        fig_dd.add_hline(y=-20, line_dash="dash", line_color="#f85149",
                         annotation_text="-20% Danger", annotation_font_color="#f85149",
                         annotation_font_size=10)
        fig_dd.update_layout(**PLOT_LAYOUT, height=360, yaxis_ticksuffix="%",
                             title=dict(text="Drawdown from Peak (%)",
                                        font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_dd, use_container_width=True)

    with c2:
        st.markdown(section("LargeMidCap 250 — Candlestick (6 months)"),
                    unsafe_allow_html=True)
        fig_cd = make_subplots(rows=2, cols=1, shared_xaxes=True,
                               row_heights=[0.72, 0.28], vertical_spacing=0.04)
        fig_cd.add_trace(go.Candlestick(
            x=lm_hist["Date"], open=lm_hist["Open"], high=lm_hist["High"],
            low=lm_hist["Low"], close=lm_hist["Close"],
            increasing_line_color="#3fb950", decreasing_line_color="#f85149",
            name="LargeMidCap",
        ), row=1, col=1)
        if "Shares Traded" in lm_hist.columns:
            fig_cd.add_trace(go.Bar(
                x=lm_hist["Date"], y=lm_hist["Shares Traded"],
                marker_color="#58a6ff", opacity=0.5, name="Volume",
            ), row=2, col=1)
        fig_cd.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b949e"), height=360, showlegend=False,
            xaxis=dict(gridcolor="#21262d", rangeslider_visible=False),
            yaxis=dict(gridcolor="#21262d"),
            xaxis2=dict(gridcolor="#21262d"),
            yaxis2=dict(gridcolor="#21262d"),
            margin=dict(l=50,r=20,t=30,b=40),
        )
        st.plotly_chart(fig_cd, use_container_width=True)

    st.divider()
    st.markdown(section("Stress Scenario Analysis"), unsafe_allow_html=True)
    stress = {
        "Scenario":    ["Ceasefire (Bull)","Stalemate (Base)","Hormuz Blockade (Bear)","RBI Hike","FII Exit ₹2L Cr"],
        "Probability": ["25–35%","50–55%","15–25%","10–15%","20–30%"],
        "Brent":       ["$75–90","$95–110","$120–140","$105–115","$105–115"],
        "USD/INR":     ["₹88–91","₹92–96","₹98–104","₹95–98","₹96–100"],
        "NIFTY":       ["+15% to +22%","−2% to +2%","−15% to −25%","−8% to −12%","−10% to −15%"],
        "Beneficiary": ["Banking/Auto","IT/Pharma","Gold/IT Export","Nothing","Gold/IT"],
        "Loser":       ["Gold ETF","OMCs/Aviation","Banking/Auto/Cement","Real Estate","Banking/Midcap"],
    }
    st.dataframe(pd.DataFrame(stress), use_container_width=True, hide_index=True)

    st.markdown(insight_box(
        "📉 Drawdown Intelligence",
        [("#e3b341","NIFTY falls 10-15% every year historically. -13.5% is <strong>within normal range</strong>."),
         ("#f85149","<strong>IndiGo worst in March: -22% MTD</strong>. ICRA cut aviation outlook to Negative."),
         ("#3fb950","<strong>DII + SIP</strong> ₹26K Cr/month acts as market floor, preventing capitulation."),
         ("#e3b341","NIFTY needs close above <strong>23,500</strong> to confirm recovery trend.")],
        "#f85149","#f85149"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 7 — MACRO & SENTIMENT
# ═════════════════════════════════════════════════════════════════════════════
elif "Macro" in page:
    st.markdown('<h2 style="color:#e6edf3;">🌍 Macro & Sentiment Dashboard</h2>',
                unsafe_allow_html=True)
    st.caption("VIX · Interest Rates · Inflation · Oil · FII/DII · News Sentiment")

    mk_cols = st.columns(8)
    mk_data = [
        ("BRENT","$109.9","DANGER","kd"),("USD/INR","₹94.82","Record low","kd"),
        ("INDIA VIX","24.64","Elevated","kw"),("RBI REPO","5.25%","On hold","kw"),
        ("CPI","3.84%","Low — rising risk","ku"),("GDP FY26","7.3% IMF","GS: 5.9%","kw"),
        ("GOLD","$4,457","Safe haven","ku"),("US 10Y","4.42%","EM pressure","kd"),
    ]
    for i,(lbl,val,sub,cls) in enumerate(mk_data):
        mk_cols[i].markdown(kpi(lbl,val,sub,cls), unsafe_allow_html=True)

    st.divider()

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(section("FII / DII Flows vs NIFTY Level"), unsafe_allow_html=True)
        fig_mk = make_subplots(specs=[[{"secondary_y": True}]])
        bar_c2 = ["#f85149" if v < 0 else "#3fb950" for v in fii["FII_Net_Cr"]]
        fig_mk.add_trace(go.Bar(x=fii["Month"], y=fii["FII_Net_Cr"],
                                name="FII", marker_color=bar_c2, opacity=0.8),
                         secondary_y=False)
        fig_mk.add_trace(go.Bar(x=fii["Month"], y=fii["DII_Net_Cr"],
                                name="DII", marker_color="#58a6ff", opacity=0.6),
                         secondary_y=False)
        fig_mk.add_trace(go.Scatter(x=fii["Month"], y=fii["NIFTY_Close"],
                                    name="NIFTY", line=dict(color="#e3b341", width=2.5)),
                         secondary_y=True)
        fig_mk.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#8b949e"), height=340, barmode="group",
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d",
                       title=dict(text="₹ Crore",font=dict(color="#8b949e"))),
            yaxis2=dict(title=dict(text="NIFTY",font=dict(color="#e3b341")),
                        tickfont=dict(color="#e3b341")),
            margin=dict(l=55,r=65,t=30,b=45),
        )
        st.plotly_chart(fig_mk, use_container_width=True)

    with c2:
        st.markdown(section("Macro Indicators Table"), unsafe_allow_html=True)
        md = macro[["Indicator","Value","Unit","Change","Signal"]].copy()
        def sig_fmt(s):
            c = {"Bullish":"#3fb950","Bearish":"#f85149","Caution":"#e3b341",
                 "Watch":"#e3b341","Neutral":"#8b949e","Rising":"#f85149",
                 "DANGER":"#f85149","On Hold":"#e3b341",
                 "Still Expanding":"#3fb950"}.get(str(s),"#8b949e")
            return f'<span style="color:{c};font-weight:700;">{s}</span>'
        md["Signal"] = md["Signal"].apply(sig_fmt)
        htbl = (md.to_html(index=False,escape=False,border=0)
                .replace("<table",'<table style="width:100%;border-collapse:collapse;'
                         'font-size:11px;color:#8b949e;"')
                .replace("<th>",'<th style="padding:5px 8px;background:#161b22;color:#e6edf3;'
                         'font-size:10px;border-bottom:1px solid #30363d;text-align:left;">')
                .replace("<td>",'<td style="padding:4px 8px;border-bottom:1px solid #21262d;">'))
        st.markdown(htbl, unsafe_allow_html=True)

    st.divider()
    st.markdown(section("News Sentiment Score by Category"), unsafe_allow_html=True)
    sent_cats  = ["Iran Conflict","FII Flows","Rupee/Currency","Earnings Quality",
                  "Valuation Level","RBI Policy","DII Flows","GDP Growth","Gold","IPL/Consumption"]
    sent_scores = [2, 2, 2, 7, 8, 5, 8, 6, 9, 7]
    sent_dirs   = ["Bearish","Bearish","Bearish","Bullish","Bullish","Neutral",
                   "Bullish","Bullish","Bullish","Bullish"]
    df_sent = pd.DataFrame({"Category":sent_cats,"Score":sent_scores,"Direction":sent_dirs})
    df_sent = df_sent.sort_values("Score")
    sc2 = ["#3fb950" if d=="Bullish" else "#f85149" if d=="Bearish" else "#e3b341"
           for d in df_sent["Direction"]]
    fig_st = go.Figure(go.Bar(
        x=df_sent["Score"], y=df_sent["Category"],
        orientation="h", marker_color=sc2,
        text=[f"{v}/10" for v in df_sent["Score"]],
        textposition="outside", textfont=dict(size=10,color="#8b949e"),
    ))
    fig_st.add_vline(x=5, line_dash="dash", line_color="#484f58",
                    annotation_text="Neutral 5", annotation_font_color="#8b949e")
    fig_st.update_layout(**PLOT_LAYOUT, height=340,
                         xaxis=dict(range=[0,11],gridcolor="#21262d"),
                         title=dict(text="Sentiment: 0=Extreme Bear, 10=Extreme Bull",
                                    font=dict(color="#e6edf3",size=12)))
    st.plotly_chart(fig_st, use_container_width=True)

    st.markdown(insight_box(
        "🌍 Macro Intelligence",
        [("#f85149","<strong>US 10Y at 4.42%</strong> + Fed pause = EM capital outflow continues"),
         ("#f85149","<strong>Rupee ₹94.82</strong> — each ₹1 fall = $1.5bn extra annual import cost"),
         ("#3fb950","<strong>India CPI 3.84%</strong> — still low; but crude spike may push to 4.5-5%"),
         ("#3fb950","<strong>SIP ₹26,000 Cr/month</strong> — structural floor; retail India stays invested")],
        "#e3b341","#e3b341"), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 8 — PREDICTIVE SIGNALS
# ═════════════════════════════════════════════════════════════════════════════
elif "Predictive" in page:
    st.markdown('<h2 style="color:#e6edf3;">🤖 Predictive Signals & Technical Indicators</h2>',
                unsafe_allow_html=True)
    st.caption("20/50/200 DMA · RSI · Trend Signal · Rolling Volatility · Momentum")

    valid = [s for s in selected_stocks if s in hist.columns]

    # ── Signal cards ──────────────────────────────────────────────────────────
    if valid:
        sig_cols = st.columns(min(len(valid), 5))
        for i, stk in enumerate(valid[:5]):
            s = hist[stk].dropna()
            if len(s) < 20:
                continue
            cur = s.iloc[-1]
            ma50  = s.rolling(50).mean().iloc[-1]  if len(s) >= 50  else None
            ma200 = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else None
            rsi_v = calc_rsi(s).iloc[-1]
            if pd.isna(rsi_v):
                rsi_v = 50.0
            if ma200 and cur > ma200 and rsi_v > 50:
                sig, cls = "BULLISH",  "ku"
            elif ma200 and cur < ma200 and rsi_v < 50:
                sig, cls = "BEARISH",  "kd"
            else:
                sig, cls = "NEUTRAL",  "kw"
            sig_cols[i % 5].markdown(
                kpi(stk, sig, f"RSI {rsi_v:.1f}", cls), unsafe_allow_html=True)

    st.divider()

    # ── MA Chart ──────────────────────────────────────────────────────────────
    sel = st.selectbox("Select stock for technical analysis",
                       options=valid if valid else stock_cols)
    if sel and sel in hist.columns:
        s = hist[sel].dropna()
        dates = hist["Date"][:len(s)]

        st.markdown(section(f"{sel} — Price with Moving Averages"), unsafe_allow_html=True)
        fig_ma = go.Figure()
        fig_ma.add_trace(go.Scatter(x=dates, y=s, name=sel,
                                    line=dict(color="#e6edf3", width=1.5), opacity=0.9))
        if len(s) >= 20:
            fig_ma.add_trace(go.Scatter(x=dates, y=s.rolling(20).mean(), name="20 DMA",
                                        line=dict(color="#3fb950", width=1.5, dash="dot")))
        if len(s) >= 50:
            fig_ma.add_trace(go.Scatter(x=dates, y=s.rolling(50).mean(), name="50 DMA",
                                        line=dict(color="#e3b341", width=2)))
        if len(s) >= 200:
            fig_ma.add_trace(go.Scatter(x=dates, y=s.rolling(200).mean(), name="200 DMA",
                                        line=dict(color="#f85149", width=2)))
        fig_ma.update_layout(**PLOT_LAYOUT, height=360,
                             title=dict(text=f"{sel} — Moving Averages (20/50/200 DMA)",
                                        font=dict(color="#e6edf3", size=12)))
        st.plotly_chart(fig_ma, use_container_width=True)

        # ── RSI + Volatility side-by-side ─────────────────────────────────────
        cp1, cp2 = st.columns(2)
        with cp1:
            st.markdown(section("RSI(14) — Momentum"), unsafe_allow_html=True)
            rsi_s = calc_rsi(s)
            fig_rsi = go.Figure(go.Scatter(
                x=dates, y=rsi_s,
                line=dict(color="#bc8cff", width=2), name="RSI(14)",
            ))
            fig_rsi.add_hline(y=70, line_dash="dash", line_color="#f85149",
                              annotation_text="Overbought 70",
                              annotation_font_color="#f85149", annotation_font_size=10)
            fig_rsi.add_hline(y=30, line_dash="dash", line_color="#3fb950",
                              annotation_text="Oversold 30",
                              annotation_font_color="#3fb950", annotation_font_size=10)
            fig_rsi.add_hline(y=50, line_dash="dot", line_color="#484f58")
            fig_rsi.update_layout(**PLOT_LAYOUT, height=260,
                                  yaxis=dict(range=[0, 100], gridcolor="#21262d"),
                                  title=dict(text=f"RSI(14) — {sel}",
                                             font=dict(color="#e6edf3", size=12)))
            st.plotly_chart(fig_rsi, use_container_width=True)

        with cp2:
            st.markdown(section("30-Day Rolling Volatility (Ann.)"), unsafe_allow_html=True)
            rv = s.pct_change().rolling(30).std() * np.sqrt(252) * 100
            fig_rv = go.Figure(go.Scatter(
                x=dates, y=rv, fill="tozeroy",
                fillcolor="rgba(248,81,73,0.1)",
                line=dict(color="#f85149", width=2), name="30D Vol",
            ))
            fig_rv.update_layout(**PLOT_LAYOUT, height=260, yaxis_ticksuffix="%",
                                 title=dict(text=f"Rolling Volatility — {sel}",
                                            font=dict(color="#e6edf3", size=12)))
            st.plotly_chart(fig_rv, use_container_width=True)

    # ── Signal summary table ──────────────────────────────────────────────────
    st.divider()
    st.markdown(section("Technical Signal Summary — All Selected Stocks"),
                unsafe_allow_html=True)
    sig_rows = []
    for stk in valid:
        s = hist[stk].dropna()
        if len(s) < 50:
            continue
        cur = s.iloc[-1]
        ma50_v  = s.rolling(50).mean().iloc[-1]
        ma200_v = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else None
        rsi_v   = calc_rsi(s).iloc[-1]
        if pd.isna(rsi_v):
            rsi_v = 50.0
        vol30 = s.pct_change().rolling(30).std().iloc[-1] * np.sqrt(252) * 100
        a200 = "✅ Above" if (ma200_v and cur > ma200_v) else "❌ Below"
        a50  = "✅ Above" if cur > ma50_v else "❌ Below"
        rsi_lbl = ("Overbought" if rsi_v > 70 else "Oversold" if rsi_v < 30 else "Neutral")
        trend = ("BULLISH"  if (ma200_v and cur > ma200_v and rsi_v > 50) else
                 "BEARISH"  if (ma200_v and cur < ma200_v and rsi_v < 50) else "NEUTRAL")
        sig_rows.append({"Stock": stk, "vs 200DMA": a200, "vs 50DMA": a50,
                         "RSI(14)": round(rsi_v, 1), "RSI Signal": rsi_lbl,
                         "30D Vol %": round(vol30, 1) if pd.notna(vol30) else "N/A",
                         "Trend": trend})
    if sig_rows:
        st.dataframe(pd.DataFrame(sig_rows).set_index("Stock"), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE 9 — NEWS INTELLIGENCE
# ═════════════════════════════════════════════════════════════════════════════
elif "News" in page:
    st.markdown('<h2 style="color:#e6edf3;">📰 Market News Intelligence & Sensitivity</h2>',
                unsafe_allow_html=True)
    st.caption("Latest events · Impact analysis · Stock sensitivity · Risk ratings")

    n1,n2,n3,n4,n5 = st.columns(5)
    n1.markdown(kpi("CRUDE SENSITIVITY","EXTREME","Primary driver","kd"), unsafe_allow_html=True)
    n2.markdown(kpi("FII SIGNAL","BEARISH","Every Mar day sold","kd"), unsafe_allow_html=True)
    n3.markdown(kpi("GOVERNANCE","HIGH","HDFC Bank probe","kw"), unsafe_allow_html=True)
    n4.markdown(kpi("VALUATION","ATTRACTIVE","17.5× < 5Y avg","ku"), unsafe_allow_html=True)
    n5.markdown(kpi("SENTIMENT","5.1 / 10","Mixed — event-driven","kw"), unsafe_allow_html=True)

    st.divider()

    # ── News cards ────────────────────────────────────────────────────────────
    news = [
        ("🔴 CRASH","#f85149",
         "Sensex −1,690 pts | Nifty −487 | ₹8 Lakh Cr Wiped Out",
         "March 27, 2026 | Business Standard / BusinessToday",
         "Iran rejected ceasefire. Brent rebounds to $109.9. Rupee hits ₹94.82 all-time low. "
         "Reliance −4.55%, IndiGo −4.54%, Bajaj Finance −4.11% led losses. "
         "Only IT sector (+0.9%) bucked trend. 14 of 15 sector indices in red."),

        ("🔴 GEOPOLITICAL","#f85149",
         "US–Iran Standoff: Trump Extends April 6 Deadline — Iran Dismisses",
         "March 26–27, 2026 | Reuters / BusinessToday",
         "Iran dismissed the 15-point US ceasefire proposal. Trump extended strike pause to April 6. "
         "Binary market event: ceasefire = NIFTY +10-15%; no deal = NIFTY retest 22,000."),

        ("🔴 GOVERNANCE","#f85149",
         "HDFC Bank Crisis — Chairman Resigns | AT1 Mis-selling | SEBI Review",
         "March 18–27, 2026 | Business Standard / Screener",
         "Chairman Atanu Chakraborty resigned citing ethical concerns. Three seniors terminated for "
         "alleged mis-selling of Credit Suisse AT1 bonds to NRI clients at Dubai branch. "
         "SEBI reviewing. Stock fell 26% from 52W high. 6.4% NIFTY weight = systemic risk."),

        ("🔴 FLOWS","#f85149",
         "FII Outflows ₹88,180 Cr March — YTD Crosses ₹1 Lakh Crore",
         "March 1–27, 2026 | NSDL / Trade Brains",
         "FIIs sold every single trading day in March. $11 billion outflow — 2nd highest ever. "
         "Feedback loop: crude up → INR down → FII returns worsen → more selling. "
         "DII ₹42,840 Cr + SIP ₹26,000 Cr/month prevents capitulation."),

        ("🟡 MACRO","#e3b341",
         "Goldman Sachs Cuts India GDP to 5.9% — CPI Raised 70bps",
         "March 24–27, 2026 | Goldman Sachs Research",
         "GDP cut from 7.3% to 5.9%. Every $10/bbl sustained crude increase reduces India GDP "
         "~0.3-0.4%, widens CAD $15bn, pushes CPI +0.3%. IMF maintains 7.3%."),

        ("🟢 VALUATION","#3fb950",
         "NIFTY PE at 17.5× — Below 5-Year Average — ICICIdirect: Attractive Entry",
         "March 25–26, 2026 | ICICIdirect Research",
         "NIFTY at 17.5× fwd PE vs 5Y avg 19.6×. Sentiment indicator in oversold zone. "
         "Q3 FY26 PAT +9% YoY — highest in 7 quarters. "
         "Recommendation: staggered buying on every 200-300 pt NIFTY dip below 23,000."),

        ("🟡 CURRENCY","#e3b341",
         "Rupee Breaches ₹94 — Record Low — Analysts See ₹98 Risk",
         "March 27, 2026 | NDTV Business / Zerodha Pulse",
         "₹94.82 record low. 4% depreciation since conflict. Winners: IT, Pharma, Auto exporters. "
         "Losers: OMCs, Aviation (ATF costs), companies with USD debt. "
         "Post-ceasefire target: ₹90 (Equinomics)."),

        ("🟢 POSITIVE","#3fb950",
         "Govt Cuts Fuel Excise | IPL 2026 Opens | DMart 3 New Stores",
         "March 27–28, 2026 | NDTV Business / BCCI",
         "Excise cut gives OMCs ₹1,500 Cr relief. ATF excluded — airline pressure continues. "
         "IPL 2026 starts March 28 (RCB vs SRH). Food delivery, FMCG, media benefit. "
         "DMart opened 3 stores in 2 days — consumption recovery intact."),
    ]

    for tag, col, headline, meta, body in news:
        st.markdown(news_card(tag, col, headline, meta, body), unsafe_allow_html=True)

    st.divider()

    # ── Sensitivity matrix ────────────────────────────────────────────────────
    st.markdown(section("Stock Sensitivity — Scenario Impact Matrix"), unsafe_allow_html=True)
    sens = [
        ["Reliance Industries","Iran/Crude","DOWN","EXTREME","-9%","-4%","+7%","O2C margin compression"],
        ["IndiGo Aviation","Crude+Airspace","DOWN","EXTREME","-12%","-5%","+10%","ATF=30-35% of costs"],
        ["HDFC Bank","Governance probe","DOWN","HIGH","-8%","-2%","+5%","SEBI enforcement risk"],
        ["SBI / PSU Banks","FII selling","DOWN","HIGH","-7%","-3%","+8%","High FII ownership"],
        ["Bajaj Finance","FII beta sell","DOWN","HIGH","-9%","-4%","+6%","Rate cut timeline"],
        ["ICICI Bank","FII + rate cycle","DOWN","MEDIUM","-5%","-1%","+9%","Earnings quality"],
        ["TCS / Infosys","Rupee depreciation","UP","LOW","+1%","+2%","+5%","Dollar revenues"],
        ["Sun Pharma","Rupee + US exports","UP","LOW","+2%","+3%","+6%","API export earnings"],
        ["NTPC","Rate + energy","MIXED","LOW","-2%","0%","+5%","Regulated cash flows"],
        ["BEL / HAL","Defence demand","UP","MEDIUM","+3%","+5%","+10%","Budget + geopolitical"],
        ["HUL / ITC","Rural + GST","MIXED","MEDIUM","-3%","+1%","+4%","Input costs vs volume"],
        ["Gold ETF","Safe haven + rupee","UP","HIGH","+8%","+3%","-3%","Ceasefire unwinds it"],
    ]
    def badge(s):
        cls = {"EXTREME":"bx","HIGH":"bh","MEDIUM":"bm","LOW":"bl"}.get(s,"bm")
        return f'<span class="badge {cls}">{s}</span>'
    def dir_col(d):
        c = "#3fb950" if d=="UP" else "#f85149" if d=="DOWN" else "#e3b341"
        return f'<span style="color:{c};font-weight:700;">{d}</span>'

    sdf = pd.DataFrame(sens, columns=["Stock","Driver","Dir","Sensitivity",
                                       "Bear","Base","Bull","Mechanism"])
    sdf["Sensitivity"] = sdf["Sensitivity"].apply(badge)
    sdf["Dir"]         = sdf["Dir"].apply(dir_col)
    shtml = (sdf.to_html(index=False,escape=False,border=0)
             .replace("<table",'<table style="width:100%;border-collapse:collapse;'
                      'font-size:12px;color:#8b949e;"')
             .replace("<th>",'<th style="padding:6px 9px;background:#161b22;color:#e6edf3;'
                      'font-size:11px;border-bottom:1px solid #30363d;text-align:left;">')
             .replace("<td>",'<td style="padding:5px 9px;border-bottom:1px solid #21262d;">'))
    st.markdown(shtml, unsafe_allow_html=True)

    st.divider()

    # ── Composite risk chart ──────────────────────────────────────────────────
    st.markdown(section("Composite Market Risk Dashboard"), unsafe_allow_html=True)
    r_cats   = ["Geopolitical","FII Flow","Currency","VIX/Volatility",
                "Earnings","Valuation","DII Support","Sentiment"]
    r_scores = [8, 8, 8, 6, 5, 3, 3, 5]
    r_cols   = ["#f85149" if v >= 7 else "#e3b341" if v >= 5 else "#3fb950"
                for v in r_scores]
    fig_cr = go.Figure(go.Bar(
        x=r_scores, y=r_cats, orientation="h", marker_color=r_cols,
        text=[f"{v}/10" for v in r_scores],
        textposition="outside", textfont=dict(size=11, color="#8b949e"),
    ))
    fig_cr.add_vline(x=5, line_dash="dash", line_color="#484f58",
                    annotation_text="Neutral 5", annotation_font_color="#8b949e")
    fig_cr.update_layout(**PLOT_LAYOUT, height=320,
                         xaxis=dict(range=[0,11], gridcolor="#21262d"),
                         title=dict(text="Risk Score: 10=Extreme Bear, 1=Extreme Bull",
                                    font=dict(color="#e6edf3",size=12)))
    st.plotly_chart(fig_cr, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="margin-top:30px;padding:12px 0;border-top:1px solid #21262d;'
    'text-align:center;font-size:11px;color:#484f58;">'
    'India Market Intelligence Dashboard · March 2026 · '
    'Data: NSE / BSE / NSDL · Not investment advice'
    '</div>',
    unsafe_allow_html=True,
)
