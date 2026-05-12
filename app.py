"""
TradeMind AI — Main Dashboard
Streamlit-powered professional trading intelligence dashboard.

Run: streamlit run app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import time
from dotenv import load_dotenv

load_dotenv()

# ── Internal Imports ──
from data.fetcher import DataFetcher, NSE_UNIVERSE, CRYPTO_UNIVERSE
from core.candle_engine import CandleAnalyzer
from core.smc_engine import SMCEngine
from core.whale_tracker import WhaleTracker
from core.risk_manager import RiskManager
from ai.predictor import AIPredictor
from ai.news_sentiment import NewsSentimentAnalyzer
from alerts.telegram_bot import TelegramAlerter
from backtest.backtester import Backtester

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────

st.set_page_config(
    page_title="TradeMind AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ──
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    .stApp { background: #0a0e1a; color: #e2e8f0; }
    
    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00ff88, #00bfff, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .sub-title {
        text-align: center;
        color: #64748b;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        margin-bottom: 2rem;
    }
    
    .card {
        background: linear-gradient(135deg, #0f172a, #1e293b);
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    
    .signal-buy {
        background: linear-gradient(135deg, #052e16, #14532d);
        border: 1px solid #16a34a;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .signal-sell {
        background: linear-gradient(135deg, #3b0613, #450a0a);
        border: 1px solid #dc2626;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .signal-hold {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    
    .metric-card {
        background: #0f172a;
        border: 1px solid #1e3a5f;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
    }
    
    .reason-item {
        background: #1e293b;
        border-left: 3px solid #00ff88;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.9rem;
    }
    .reason-item.bearish {
        border-left-color: #ef4444;
    }
    .reason-item.neutral {
        border-left-color: #64748b;
    }
    
    .whale-bull { color: #00ff88; font-weight: 600; }
    .whale-bear { color: #ef4444; font-weight: 600; }
    
    div[data-testid="stMetricValue"] { color: #00ff88; font-family: 'JetBrains Mono'; }
    
    .stSelectbox > div > div { background: #1e293b; border-color: #334155; }
    .stButton > button { 
        background: linear-gradient(135deg, #00ff88, #00bfff); 
        color: #0a0e1a; 
        border: none; 
        font-weight: 700;
        border-radius: 8px;
        padding: 0.5rem 2rem;
    }
    .stButton > button:hover { opacity: 0.9; }
    
    .stSidebar { background: #0f172a; }
    .stSidebar .stSelectbox { background: #1e293b; }
    
    .tag-bullish { 
        display: inline-block;
        background: #052e16; color: #4ade80; 
        border: 1px solid #16a34a;
        border-radius: 20px; padding: 2px 12px; 
        font-size: 0.75rem; font-weight: 600;
    }
    .tag-bearish { 
        display: inline-block;
        background: #450a0a; color: #f87171;
        border: 1px solid #dc2626;
        border-radius: 20px; padding: 2px 12px;
        font-size: 0.75rem; font-weight: 600;
    }
    .tag-neutral { 
        display: inline-block;
        background: #1e293b; color: #94a3b8;
        border: 1px solid #475569;
        border-radius: 20px; padding: 2px 12px;
        font-size: 0.75rem; font-weight: 600;
    }
    
    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# INIT COMPONENTS (CACHED)
# ─────────────────────────────────────────

@st.cache_resource
def init_components():
    return {
        "fetcher": DataFetcher(),
        "candle_engine": CandleAnalyzer(),
        "smc_engine": SMCEngine(),
        "whale_tracker": WhaleTracker(),
        "risk_manager": RiskManager(),
        "predictor": AIPredictor(),
        "news_analyzer": NewsSentimentAnalyzer(),
        "telegram": TelegramAlerter(),
        "backtester": Backtester()
    }

components = init_components()

# ─────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size:2.5rem">🤖</div>
        <div style="font-family:'Space Grotesk',sans-serif; font-weight:700; font-size:1.3rem; 
                    background:linear-gradient(135deg,#00ff88,#00bfff); -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;">TradeMind AI</div>
        <div style="color:#475569; font-size:0.7rem; font-family:monospace;">v2.0 — Quantum Edition</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Mode selection
    market_mode = st.selectbox("📊 Market", ["NSE Stocks", "Crypto", "Both"], key="market_mode")

    # Symbol input
    st.markdown("**Symbol**")
    if market_mode == "NSE Stocks":
        symbol = st.selectbox("Select NSE Stock", NSE_UNIVERSE, index=0, label_visibility="collapsed")
    elif market_mode == "Crypto":
        symbol = st.selectbox("Select Crypto", ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOGE", "MATIC", "AVAX", "LINK"], label_visibility="collapsed")
    else:
        col1, col2 = st.columns(2)
        with col1: symbol = st.selectbox("NSE", NSE_UNIVERSE[:10], label_visibility="collapsed")
        # Use first NSE for both mode

    # Timeframe
    timeframe = st.selectbox("⏱ Timeframe", ["1D", "1W", "1h", "4h", "15m", "5m", "1M"], index=0)

    # Strategy for backtest
    strategy = st.selectbox("🧪 Strategy", [
        "RSI_EMA_Strategy", "MACD_Strategy",
        "Breakout_Strategy", "SMC_Strategy"
    ])

    st.divider()

    # Feature toggles
    st.markdown("**🔧 Modules**")
    do_smc = st.toggle("Smart Money (SMC)", value=True)
    do_whale = st.toggle("Whale Tracker", value=True)
    do_news = st.toggle("News Sentiment", value=True)
    do_options = st.toggle("Options Chain", value=True)
    do_alerts = st.toggle("Telegram Alerts", value=False)

    st.divider()

    analyze_btn = st.button("🚀 Run Full Analysis", use_container_width=True)
    backtest_btn = st.button("🧪 Run Backtest", use_container_width=True)

    st.divider()

    # Paper trading info
    paper_mode = os.getenv("PAPER_TRADING", "true").lower() == "true"
    mode_color = "#00ff88" if paper_mode else "#ef4444"
    mode_text = "PAPER MODE" if paper_mode else "⚠️ LIVE MODE"
    st.markdown(f"""
    <div style="text-align:center; background:#0f172a; border:1px solid {mode_color}; 
                border-radius:8px; padding:0.5rem; font-size:0.8rem; color:{mode_color}; font-weight:600;">
        {mode_text}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────

st.markdown('<div class="main-title">🤖 TradeMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI-Powered Trading Intelligence • NSE + Crypto • Real-Time Analysis</div>', unsafe_allow_html=True)

# Live time display
time_col1, time_col2, time_col3 = st.columns([1, 2, 1])
with time_col2:
    st.markdown(f"""
    <div style="text-align:center; color:#475569; font-family:monospace; font-size:0.8rem; margin-bottom:1rem;">
        ⏰ {datetime.now().strftime("%A, %B %d, %Y  |  %H:%M:%S IST")}
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────

tab_analysis, tab_scanner, tab_options, tab_backtest, tab_portfolio, tab_settings = st.tabs([
    "📈 Analysis & Prediction",
    "🔍 NSE Scanner",
    "📊 Options Chain",
    "🧪 Backtest",
    "💼 Portfolio",
    "⚙️ Settings"
])

# ─────────────────────────────────────────
# TAB 1: ANALYSIS & PREDICTION
# ─────────────────────────────────────────

with tab_analysis:
    if analyze_btn or "analysis_data" in st.session_state:
        if analyze_btn:
            with st.spinner(f"🤖 Analyzing {symbol}..."):
                fetcher = components["fetcher"]
                df = fetcher.get_ohlcv(symbol, timeframe)

                if df is not None and not df.empty:
                    # Run all analyses
                    candle_analysis = components["candle_engine"].analyze(df, symbol, timeframe)
                    smc_analysis = components["smc_engine"].analyze(df) if do_smc else None
                    whale_analysis = components["whale_tracker"].analyze(df, symbol) if do_whale else None
                    news_sentiment = components["news_analyzer"].analyze(symbol, is_crypto=(market_mode == "Crypto")) if do_news else None
                    options_data = fetcher.get_options_chain(symbol) if do_options else None
                    prediction = components["predictor"].predict(
                        df, symbol,
                        candle_analysis=candle_analysis,
                        smc_analysis=smc_analysis,
                        news_sentiment=news_sentiment
                    )
                    price_data = fetcher.get_realtime_price(symbol)

                    # Store in session state
                    st.session_state["analysis_data"] = {
                        "df": df, "candle": candle_analysis, "smc": smc_analysis,
                        "whale": whale_analysis, "news": news_sentiment,
                        "options": options_data, "prediction": prediction,
                        "price": price_data, "symbol": symbol
                    }

                    # Telegram alert
                    if do_alerts:
                        components["telegram"].send_prediction_alert(
                            prediction, candle_analysis,
                            price=price_data["price"] if price_data else 0
                        )
                else:
                    st.error(f"❌ Could not fetch data for {symbol}. Please check the symbol.")

        # Display stored analysis
        if "analysis_data" in st.session_state:
            data = st.session_state["analysis_data"]
            df = data["df"]
            prediction = data["prediction"]
            candle = data["candle"]
            smc = data["smc"]
            whale = data["whale"]
            news = data["news"]
            options = data["options"]
            price_info = data["price"]
            sym = data["symbol"]

            # ── PRICE HEADER ──
            if price_info:
                p1, p2, p3, p4, p5 = st.columns(5)
                with p1:
                    st.metric("💰 Price", f"₹{price_info['price']:,.2f}" if market_mode == "NSE Stocks" else f"${price_info['price']:,.4f}")
                with p2:
                    delta = price_info["change_pct"]
                    st.metric("📈 Change", f"{delta:+.2f}%", delta=f"{delta:+.2f}%")
                with p3:
                    st.metric("📊 High", f"{price_info['high']:,.2f}")
                with p4:
                    st.metric("📊 Low", f"{price_info['low']:,.2f}")
                with p5:
                    st.metric("📦 Volume", f"{price_info['volume']:,}")

            st.divider()

            # ── MAIN SIGNAL ──
            signal_class = {"BUY": "signal-buy", "SELL": "signal-sell", "HOLD": "signal-hold"}.get(prediction.signal, "signal-hold")
            signal_icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}.get(prediction.signal, "⚪")
            dir_icon = {"UP": "📈", "DOWN": "📉", "SIDEWAYS": "➡️"}.get(prediction.direction, "➡️")

            col_sig, col_pred, col_conf = st.columns(3)
            with col_sig:
                st.markdown(f"""
                <div class="{signal_class}">
                    <div style="font-size:2rem">{signal_icon}</div>
                    <div style="font-size:1.5rem; font-weight:700; font-family:'Space Grotesk',sans-serif;">
                        {prediction.signal}
                    </div>
                    <div style="color:#94a3b8; font-size:0.8rem;">AI Signal</div>
                </div>
                """, unsafe_allow_html=True)

            with col_pred:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:1.5rem">{dir_icon}</div>
                    <div style="font-size:0.9rem; color:#94a3b8; margin-bottom:0.3rem;">Direction</div>
                    <div style="font-size:1.2rem; font-weight:700;">{prediction.direction}</div>
                    <div style="margin-top:0.5rem;">
                        <span style="color:#4ade80;">↑ {prediction.up_probability}%</span>
                        &nbsp;|&nbsp;
                        <span style="color:#f87171;">↓ {prediction.down_probability}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with col_conf:
                conf_colors = {"HIGH": "#00ff88", "MEDIUM": "#fbbf24", "LOW": "#ef4444"}
                conf_color = conf_colors.get(prediction.confidence, "#64748b")
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:1.5rem">🎯</div>
                    <div style="font-size:0.9rem; color:#94a3b8; margin-bottom:0.3rem;">Confidence</div>
                    <div style="font-size:1.5rem; font-weight:700; color:{conf_color};">
                        {prediction.confidence}
                    </div>
                    <div style="color:#64748b; font-size:0.75rem;">Est. Move: ±{prediction.predicted_move_pct}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.divider()

            # ── CHART ──
            st.markdown("### 📊 Price Chart")
            fig = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                subplot_titles=("Price Action", "Volume", "RSI"),
                row_heights=[0.65, 0.2, 0.15]
            )

            # Candlestick
            fig.add_trace(go.Candlestick(
                x=df.index,
                open=df["Open"], high=df["High"],
                low=df["Low"], close=df["Close"],
                name=sym,
                increasing_line_color="#00ff88",
                decreasing_line_color="#ef4444",
                increasing_fillcolor="#00ff88",
                decreasing_fillcolor="#ef4444"
            ), row=1, col=1)

            # EMAs
            for period, color in [(9, "#fbbf24"), (21, "#60a5fa"), (50, "#a78bfa")]:
                col_name = f"ema{period}"
                if col_name in df.columns:
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df[col_name],
                        name=f"EMA{period}", line=dict(color=color, width=1.2),
                        opacity=0.8
                    ), row=1, col=1)

            # Bollinger Bands
            if "bb_upper" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["bb_upper"],
                    name="BB Upper", line=dict(color="#475569", width=1, dash="dot"),
                    showlegend=False
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["bb_lower"],
                    name="BB Lower", line=dict(color="#475569", width=1, dash="dot"),
                    fill="tonexty", fillcolor="rgba(71,85,105,0.1)",
                    showlegend=False
                ), row=1, col=1)

            # Volume bars
            vol_colors = ["#00ff88" if c >= o else "#ef4444" 
                         for c, o in zip(df["Close"], df["Open"])]
            fig.add_trace(go.Bar(
                x=df.index, y=df["Volume"],
                name="Volume", marker_color=vol_colors, opacity=0.8
            ), row=2, col=1)

            # RSI
            if "rsi" in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df["rsi"],
                    name="RSI", line=dict(color="#8b5cf6", width=1.5)
                ), row=3, col=1)
                fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", opacity=0.5, row=3, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="#00ff88", opacity=0.5, row=3, col=1)

            # Support/Resistance
            if candle:
                fig.add_hline(
                    y=candle.support, line_dash="dash", line_color="#00ff88",
                    annotation_text=f"Support: {candle.support}",
                    annotation_position="left", row=1, col=1
                )
                fig.add_hline(
                    y=candle.resistance, line_dash="dash", line_color="#ef4444",
                    annotation_text=f"Resistance: {candle.resistance}",
                    annotation_position="left", row=1, col=1
                )

            fig.update_layout(
                paper_bgcolor="#0a0e1a",
                plot_bgcolor="#0f172a",
                font=dict(color="#94a3b8", family="JetBrains Mono"),
                height=600,
                showlegend=True,
                legend=dict(bgcolor="#0f172a", bordercolor="#1e3a5f", borderwidth=1),
                xaxis_rangeslider_visible=False,
                margin=dict(l=50, r=30, t=40, b=30)
            )
            for i in [1, 2, 3]:
                fig.update_xaxes(gridcolor="#1e293b", row=i, col=1)
                fig.update_yaxes(gridcolor="#1e293b", row=i, col=1)

            st.plotly_chart(fig, use_container_width=True)

            # ── AI REASONING ──
            st.markdown("### 🧠 AI Reasoning — Why This Signal?")
            if prediction.reasons:
                for reason in prediction.reasons:
                    if "✅" in reason or "🟢" in reason:
                        css_class = "reason-item"
                    elif "🔴" in reason or "📉" in reason:
                        css_class = "reason-item bearish"
                    else:
                        css_class = "reason-item neutral"
                    st.markdown(f'<div class="{css_class}">{reason}</div>', unsafe_allow_html=True)

            st.markdown(f"""
            <div style="background:#1a0a0a; border:1px solid #7c2d12; border-radius:8px; 
                        padding:0.8rem; margin-top:1rem; color:#fdba74; font-size:0.85rem;">
                ⚠️ {prediction.risk_warning}
            </div>
            """, unsafe_allow_html=True)

            # ── INDICATORS TABLE ──
            col_ind1, col_ind2 = st.columns(2)
            with col_ind1:
                st.markdown("### 📊 Technical Indicators")
                if candle:
                    ind = candle.indicators
                    ind_data = {
                        "Indicator": ["RSI (14)", "EMA 9", "EMA 21", "EMA 50", "EMA 200",
                                      "MACD", "MACD Signal", "ATR", "ADX", "Stoch K", "Stoch D",
                                      "CCI", "MFI"],
                        "Value": [
                            f"{ind.rsi:.2f}", f"{ind.ema9:.2f}", f"{ind.ema21:.2f}",
                            f"{ind.ema50:.2f}", f"{ind.ema200:.2f}",
                            f"{ind.macd:.4f}", f"{ind.macd_signal:.4f}",
                            f"{ind.atr:.2f}", f"{ind.adx:.2f}",
                            f"{ind.stoch_k:.2f}", f"{ind.stoch_d:.2f}",
                            f"{ind.cci:.2f}", f"{ind.mfi:.2f}"
                        ],
                        "Status": [
                            "🔴 Overbought" if ind.rsi > 70 else ("🟢 Oversold" if ind.rsi < 30 else "⚪ Neutral"),
                            "✅ Bullish" if ind.ema9 > ind.ema21 else "🔴 Bearish",
                            "", "", "",
                            "✅ Bull" if ind.macd > ind.macd_signal else "🔴 Bear", "",
                            "", "✅ Trending" if ind.adx > 25 else "⚪ Ranging",
                            "🔴 OB" if ind.stoch_k > 80 else ("🟢 OS" if ind.stoch_k < 20 else "⚪"),
                            "", "", "🔴 OB" if ind.mfi > 80 else ("🟢 OS" if ind.mfi < 20 else "⚪")
                        ]
                    }
                    st.dataframe(
                        pd.DataFrame(ind_data),
                        hide_index=True,
                        use_container_width=True
                    )

            with col_ind2:
                st.markdown("### 🕯️ Candle Patterns")
                if candle and candle.patterns:
                    for pat in candle.patterns:
                        color = {"BULLISH": "#4ade80", "BEARISH": "#f87171", "NEUTRAL": "#94a3b8"}.get(pat.direction, "#94a3b8")
                        st.markdown(f"""
                        <div style="border:1px solid {color}30; border-radius:8px; padding:0.8rem; margin:0.4rem 0;
                                    background:{color}10;">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span style="font-weight:600; color:{color};">{pat.name}</span>
                                <span style="font-size:0.75rem; background:{color}20; color:{color}; 
                                             border-radius:12px; padding:2px 8px;">{pat.strength}</span>
                            </div>
                            <div style="color:#64748b; font-size:0.8rem; margin-top:0.3rem;">{pat.description}</div>
                        </div>
                        """, unsafe_allow_html=True)

                # SMC Analysis
                if smc:
                    st.markdown("### 🏛️ Smart Money (SMC)")
                    bias_colors = {"BULLISH": "#4ade80", "BEARISH": "#f87171", "NEUTRAL": "#94a3b8"}
                    bc = bias_colors.get(smc.bias, "#94a3b8")
                    st.markdown(f"""
                    <div style="border:1px solid {bc}; border-radius:8px; padding:1rem; background:{bc}10;">
                        <div style="font-size:1.2rem; font-weight:700; color:{bc}; margin-bottom:0.5rem;">
                            SMC Bias: {smc.bias}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    for expl in smc.explanation:
                        st.markdown(f'<div class="reason-item neutral">{expl}</div>', unsafe_allow_html=True)

            # ── WHALE ANALYSIS ──
            if whale:
                st.divider()
                st.markdown("### 🐋 Whale Activity")
                whale_col1, whale_col2 = st.columns([1, 2])
                with whale_col1:
                    verdict_icons = {"ACCUMULATING": "🐋", "DISTRIBUTING": "🐳", "NEUTRAL": "🌊"}
                    verdict_colors = {"ACCUMULATING": "#4ade80", "DISTRIBUTING": "#f87171", "NEUTRAL": "#94a3b8"}
                    vc = verdict_colors.get(whale.verdict, "#94a3b8")
                    vi = verdict_icons.get(whale.verdict, "🌊")
                    st.markdown(f"""
                    <div style="background:{vc}10; border:1px solid {vc}; border-radius:12px; 
                                padding:1.5rem; text-align:center;">
                        <div style="font-size:3rem;">{vi}</div>
                        <div style="font-size:1.3rem; font-weight:700; color:{vc}; margin-top:0.5rem;">{whale.verdict}</div>
                        <div style="color:#64748b; font-size:0.8rem;">Confidence: {whale.confidence}</div>
                    </div>
                    """, unsafe_allow_html=True)

                with whale_col2:
                    st.markdown("**Evidence:**")
                    for expl in whale.explanation:
                        st.markdown(f'<div class="reason-item neutral">{expl}</div>', unsafe_allow_html=True)

            # ── NEWS SENTIMENT ──
            if news:
                st.divider()
                st.markdown("### 📰 News Sentiment")
                news_col1, news_col2 = st.columns([1, 2])
                with news_col1:
                    sent_icons = {"BULLISH": "📰🟢", "BEARISH": "📰🔴", "NEUTRAL": "📰⚪"}
                    sent_colors = {"BULLISH": "#4ade80", "BEARISH": "#f87171", "NEUTRAL": "#94a3b8"}
                    sc = sent_colors.get(news.sentiment, "#94a3b8")
                    si = sent_icons.get(news.sentiment, "📰")
                    st.markdown(f"""
                    <div style="background:{sc}10; border:1px solid {sc}; border-radius:12px;
                                padding:1.5rem; text-align:center;">
                        <div style="font-size:2rem;">{si}</div>
                        <div style="font-size:1.3rem; font-weight:700; color:{sc};">{news.sentiment}</div>
                        <div style="color:#94a3b8; font-size:0.85rem;">Score: {news.score:+.3f}</div>
                        <div style="color:#64748b; font-size:0.75rem;">({len(news.articles)} articles analyzed)</div>
                    </div>
                    """, unsafe_allow_html=True)

                with news_col2:
                    for article in news.articles[:5]:
                        ac = sent_colors.get(article.sentiment, "#94a3b8")
                        st.markdown(f"""
                        <div style="border-left:3px solid {ac}; padding:0.5rem 1rem; margin:0.3rem 0;
                                    background:#0f172a; border-radius:0 6px 6px 0;">
                            <div style="font-size:0.85rem; color:#e2e8f0;">{article.headline[:120]}</div>
                            <div style="font-size:0.7rem; color:#64748b; margin-top:0.2rem;">
                                {article.source} • {article.published_at[:10]}
                                <span style="color:{ac}; margin-left:8px;">{article.sentiment}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            # ── RISK SETUP ──
            st.divider()
            st.markdown("### 📐 Trade Setup & Risk Management")
            if price_info:
                rm = components["risk_manager"]
                current_price = price_info["price"]
                latest_atr = float(df.get("atr", pd.Series([current_price * 0.02])).iloc[-1])

                trade_setup = rm.calculate_trade_setup(
                    symbol=sym,
                    signal=prediction.signal if prediction.signal != "HOLD" else "BUY",
                    entry=current_price,
                    atr=latest_atr
                )

                rs1, rs2, rs3, rs4, rs5 = st.columns(5)
                with rs1:
                    st.metric("💰 Entry", f"{trade_setup.entry_price:,.2f}")
                with rs2:
                    st.metric("🛑 Stop Loss", f"{trade_setup.stop_loss:,.2f}")
                with rs3:
                    st.metric("🎯 Target 1", f"{trade_setup.target1:,.2f}")
                with rs4:
                    st.metric("🎯 Target 2", f"{trade_setup.target2:,.2f}")
                with rs5:
                    st.metric("📊 R:R Ratio", f"1:{trade_setup.reward_risk_ratio}")

                rs6, rs7, rs8 = st.columns(3)
                with rs6:
                    st.metric("📦 Position Size", f"{trade_setup.position_size} units")
                with rs7:
                    st.metric("⚠️ Risk Amount", f"₹{trade_setup.risk_amount:,.0f}")
                with rs8:
                    st.metric("📊 Risk %", f"{trade_setup.risk_pct:.2f}%")

                if trade_setup.warnings:
                    for w in trade_setup.warnings:
                        st.warning(w)

                st.markdown(f"""
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    {trade_setup.recommendation}
                </div>
                """, unsafe_allow_html=True)

    else:
        # Welcome screen
        st.markdown("""
        <div style="text-align:center; padding:4rem 2rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">🤖</div>
            <h2 style="font-family:'Space Grotesk',sans-serif; color:#94a3b8;">Ready to Analyze</h2>
            <p style="color:#475569; max-width:500px; margin:0 auto;">
                Select a symbol and timeframe in the sidebar, then click 
                <strong style="color:#00ff88;">"Run Full Analysis"</strong> to get:
            </p>
            <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:1rem; max-width:600px; margin:2rem auto; text-align:left;">
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    📈 <strong>AI Prediction</strong><br><small style="color:#475569;">UP/DOWN probability</small>
                </div>
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    🕯️ <strong>Candle Analysis</strong><br><small style="color:#475569;">Pattern detection</small>
                </div>
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    🏛️ <strong>Smart Money</strong><br><small style="color:#475569;">SMC + Whale tracking</small>
                </div>
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    📰 <strong>News Sentiment</strong><br><small style="color:#475569;">AI news analysis</small>
                </div>
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    📐 <strong>Risk Setup</strong><br><small style="color:#475569;">SL, Target, Position size</small>
                </div>
                <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1rem;">
                    📊 <strong>Options Chain</strong><br><small style="color:#475569;">PCR, Max pain, OI</small>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# TAB 2: NSE SCANNER
# ─────────────────────────────────────────

with tab_scanner:
    st.markdown("### 🔍 NSE Live Market Scanner")
    col_sc1, col_sc2, col_sc3 = st.columns(3)
    with col_sc1:
        scan_size = st.slider("Scan Universe Size", 10, 50, 20)
    with col_sc2:
        filter_type = st.selectbox("Filter", ["All", "Bullish only", "Bearish only", "High Volume"])
    with col_sc3:
        if st.button("🔍 Scan Now", use_container_width=True):
            with st.spinner("Scanning NSE universe..."):
                scanner_df = components["fetcher"].scan_nse_universe(top_n=scan_size)
                if not scanner_df.empty:
                    if filter_type == "Bullish only":
                        scanner_df = scanner_df[scanner_df["Change%"] > 0.5]
                    elif filter_type == "Bearish only":
                        scanner_df = scanner_df[scanner_df["Change%"] < -0.5]
                    st.session_state["scanner_df"] = scanner_df

    if "scanner_df" in st.session_state:
        sdf = st.session_state["scanner_df"]
        if not sdf.empty:
            # Color formatting
            def color_change(val):
                if val > 1: return "color: #4ade80; font-weight:600"
                elif val < -1: return "color: #f87171; font-weight:600"
                return "color: #94a3b8"

            styled = sdf.style.applymap(color_change, subset=["Change%"])
            st.dataframe(styled, use_container_width=True, hide_index=True)

            # Top movers chart
            top5 = sdf.head(5)
            bot5 = sdf.tail(5)
            shown = pd.concat([top5, bot5]).drop_duplicates()

            fig_scan = px.bar(
                shown, x="Symbol", y="Change%",
                color="Change%",
                color_continuous_scale=["#ef4444", "#475569", "#00ff88"],
                title="Top Movers"
            )
            fig_scan.update_layout(
                paper_bgcolor="#0a0e1a", plot_bgcolor="#0f172a",
                font=dict(color="#94a3b8"), height=300
            )
            st.plotly_chart(fig_scan, use_container_width=True)
        else:
            st.info("No stocks matching filter criteria")
    else:
        st.info("Click 'Scan Now' to scan the NSE universe")

# ─────────────────────────────────────────
# TAB 3: OPTIONS CHAIN
# ─────────────────────────────────────────

with tab_options:
    st.markdown("### 📊 Options Chain Analysis")
    opt_col1, opt_col2 = st.columns([2, 1])

    with opt_col1:
        opt_sym = st.text_input("Symbol (e.g., TCS, RELIANCE, NIFTY)", value="TCS")
    with opt_col2:
        if st.button("📊 Fetch Options", use_container_width=True):
            with st.spinner("Fetching options chain..."):
                opt_data = components["fetcher"].get_options_chain(opt_sym)
                if opt_data:
                    st.session_state["options_data"] = opt_data
                else:
                    st.error("Could not fetch options data. This may not be available for this symbol.")

    if "options_data" in st.session_state:
        od = st.session_state["options_data"]
        o1, o2, o3, o4, o5 = st.columns(5)
        with o1:
            st.metric("PCR", od["pcr"], help="Put/Call Ratio. >1.2 = Bearish, <0.7 = Bullish")
        with o2:
            st.metric("Max Pain", f"{od['max_pain']:,.0f}")
        with o3:
            st.metric("Avg IV", f"{od['avg_iv']}%")
        with o4:
            st.metric("Call OI", f"{od['call_oi']:,}")
        with o5:
            st.metric("Put OI", f"{od['put_oi']:,}")

        bias = od.get("bias", "NEUTRAL")
        bias_colors = {"BULLISH": "#4ade80", "BEARISH": "#f87171", "NEUTRAL": "#94a3b8"}
        bc = bias_colors.get(bias, "#94a3b8")
        st.markdown(f"""
        <div style="background:{bc}10; border:2px solid {bc}; border-radius:12px; 
                    padding:1.5rem; text-align:center; margin:1rem 0;">
            <div style="font-size:1.5rem; font-weight:700; color:{bc};">
                Options Bias: {bias}
            </div>
            <div style="color:#64748b; font-size:0.85rem; margin-top:0.5rem;">
                PCR: {od['pcr']} | Expiry: {od.get('expiry', 'N/A')} | Max Pain: {od['max_pain']:,.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_calls, col_puts = st.columns(2)
        with col_calls:
            st.markdown("#### 🔴 Top Call OI (Resistance)")
            for c in od.get("top_call_strikes", []):
                st.markdown(f"""
                <div style="border-left:3px solid #ef4444; padding:0.5rem 1rem; margin:0.3rem 0; background:#0f172a; border-radius:0 6px 6px 0;">
                    Strike: <b>{c['strike']:,.0f}</b> — OI: <b>{int(c['openInterest']):,}</b>
                </div>
                """, unsafe_allow_html=True)

        with col_puts:
            st.markdown("#### 🟢 Top Put OI (Support)")
            for p in od.get("top_put_strikes", []):
                st.markdown(f"""
                <div style="border-left:3px solid #4ade80; padding:0.5rem 1rem; margin:0.3rem 0; background:#0f172a; border-radius:0 6px 6px 0;">
                    Strike: <b>{p['strike']:,.0f}</b> — OI: <b>{int(p['openInterest']):,}</b>
                </div>
                """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# TAB 4: BACKTEST
# ─────────────────────────────────────────

with tab_backtest:
    st.markdown("### 🧪 Strategy Backtester")

    bt_col1, bt_col2, bt_col3 = st.columns(3)
    with bt_col1:
        bt_sym = st.text_input("Symbol", value="RELIANCE", key="bt_sym")
    with bt_col2:
        bt_tf = st.selectbox("Timeframe", ["1D", "1W", "4h", "1h"], key="bt_tf")
    with bt_col3:
        bt_strat = st.selectbox("Strategy", [
            "RSI_EMA_Strategy", "MACD_Strategy", "Breakout_Strategy", "SMC_Strategy"
        ], key="bt_strat")

    if backtest_btn or st.button("🚀 Run Backtest", use_container_width=True):
        with st.spinner(f"Backtesting {bt_strat} on {bt_sym}..."):
            bt_df = components["fetcher"].get_ohlcv(bt_sym, bt_tf)
            if bt_df is not None and not bt_df.empty:
                result = components["backtester"].run(bt_df, bt_sym, bt_strat, bt_tf)
                st.session_state["backtest_result"] = result
            else:
                st.error("Could not fetch data for backtest")

    if "backtest_result" in st.session_state:
        r = st.session_state["backtest_result"]

        # Key metrics
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1: st.metric("Total Trades", r.total_trades)
        with m2: st.metric("Win Rate", f"{r.win_rate}%")
        with m3:
            st.metric("Total Return", f"{r.total_return_pct:+.1f}%")
        with m4: st.metric("Max Drawdown", f"-{r.max_drawdown_pct:.1f}%")
        with m5: st.metric("Sharpe Ratio", f"{r.sharpe_ratio:.2f}")
        with m6: st.metric("Profit Factor", f"{r.profit_factor:.2f}")

        # Additional metrics
        m7, m8, m9, m10 = st.columns(4)
        with m7: st.metric("Avg Win", f"+{r.avg_win:.2f}%")
        with m8: st.metric("Avg Loss", f"-{r.avg_loss:.2f}%")
        with m9: st.metric("Best Trade", f"+{r.best_trade:.2f}%")
        with m10: st.metric("Worst Trade", f"{r.worst_trade:.2f}%")

        # Equity curve
        if r.equity_curve:
            fig_eq = go.Figure()
            fig_eq.add_trace(go.Scatter(
                y=r.equity_curve,
                mode="lines",
                fill="tozeroy",
                line=dict(color="#00ff88", width=2),
                fillcolor="rgba(0,255,136,0.1)",
                name="Equity"
            ))
            fig_eq.update_layout(
                title=f"Equity Curve — {r.strategy} on {r.symbol}",
                paper_bgcolor="#0a0e1a", plot_bgcolor="#0f172a",
                font=dict(color="#94a3b8"), height=300,
                yaxis_title="Portfolio Value (₹)"
            )
            st.plotly_chart(fig_eq, use_container_width=True)

        # Trade table
        if r.trades:
            st.markdown("### Recent Trades")
            trade_data = [{
                "Date (Entry)": t.entry_date,
                "Date (Exit)": t.exit_date,
                "Direction": t.direction,
                "Entry": t.entry_price,
                "Exit": t.exit_price,
                "P&L %": t.pnl_pct,
                "Exit Reason": t.exit_reason
            } for t in r.trades[-20:]]
            trade_df = pd.DataFrame(trade_data)

            def color_pnl(val):
                return "color: #4ade80" if val > 0 else "color: #f87171"

            st.dataframe(
                trade_df.style.applymap(color_pnl, subset=["P&L %"]),
                use_container_width=True, hide_index=True
            )

# ─────────────────────────────────────────
# TAB 5: PORTFOLIO
# ─────────────────────────────────────────

with tab_portfolio:
    st.markdown("### 💼 Portfolio & Trading Activity")

    if "analysis_data" in st.session_state:
        data = st.session_state["analysis_data"]
        pred = data["prediction"]
        sym = data["symbol"]
        price_info = data["price"]

        # Auto-trade button (paper mode)
        if pred.signal in ["BUY", "SELL"] and pred.confidence in ["HIGH", "MEDIUM"]:
            if st.button(f"📝 Paper Trade: {pred.signal} {sym}", use_container_width=False):
                from core.auto_trader import AutoTrader
                trader = AutoTrader()
                price = price_info["price"] if price_info else 0
                rm = components["risk_manager"]
                setup = rm.calculate_trade_setup(
                    sym, pred.signal, price,
                    atr=float(data["df"].get("atr", pd.Series([price*0.02])).iloc[-1])
                )
                order = trader.place_order(
                    symbol=sym, side=pred.signal,
                    quantity=setup.position_size, price=price,
                    stop_loss=setup.stop_loss, target=setup.target1
                )
                st.success(f"✅ Paper order placed! ID: {order.order_id} | {pred.signal} {setup.position_size}x {sym} @ {price}")
    else:
        st.info("Run analysis first to see portfolio trading options.")

    st.divider()
    st.markdown("**Risk Management Status**")
    rm = components["risk_manager"]
    daily_status = rm.check_daily_limits()
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        can_trade = "✅ YES" if daily_status["can_trade"] else "🚫 NO"
        st.metric("Can Trade", can_trade)
    with d2:
        st.metric("Daily P&L", f"₹{daily_status['daily_pnl']:,.0f}")
    with d3:
        st.metric("Daily Loss Limit", f"₹{daily_status['daily_loss_limit']:,.0f}")
    with d4:
        st.metric("Trades Today", daily_status["trades_today"])

# ─────────────────────────────────────────
# TAB 6: SETTINGS
# ─────────────────────────────────────────

with tab_settings:
    st.markdown("### ⚙️ Configuration")

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        st.markdown("**Telegram Bot**")
        tg_token = st.text_input("Bot Token", value=os.getenv("TELEGRAM_BOT_TOKEN", ""), type="password")
        tg_chat = st.text_input("Chat ID", value=os.getenv("TELEGRAM_CHAT_ID", ""))
        if st.button("Test Telegram"):
            alerter = TelegramAlerter()
            if alerter.test_connection():
                st.success("✅ Telegram connected!")
            else:
                st.error("❌ Connection failed. Check token and chat ID.")

    with col_cfg2:
        st.markdown("**Risk Settings**")
        st.number_input("Capital (₹)", value=float(os.getenv("CAPITAL", 100000)), key="capital_setting")
        st.number_input("Max Risk Per Trade (%)", value=float(os.getenv("MAX_RISK_PER_TRADE", 2.0)), key="risk_setting")
        st.number_input("Daily Loss Limit (%)", value=float(os.getenv("DAILY_LOSS_LIMIT", 5.0)), key="loss_limit_setting")

    st.divider()
    st.markdown("**System Status**")
    status_items = {
        "Data Fetcher (yfinance)": "✅ Active",
        "Candle Engine": "✅ Active",
        "AI Predictor (XGBoost)": "✅ Active",
        "SMC Engine": "✅ Active",
        "Whale Tracker": "✅ Active",
        "News Sentiment": "✅ Active (FinBERT: " + ("Loaded" if components["news_analyzer"].finbert else "Keyword mode") + ")",
        "Telegram Alerts": "✅ Configured" if os.getenv("TELEGRAM_BOT_TOKEN") else "⚠️ Not configured",
        "Paper Trading": "✅ Enabled" if os.getenv("PAPER_TRADING", "true").lower() == "true" else "🔴 LIVE MODE",
    }
    for name, status in status_items.items():
        st.markdown(f"**{name}:** {status}")

    st.divider()
    st.markdown("""
    <div style="background:#0f172a; border:1px solid #1e3a5f; border-radius:8px; padding:1.5rem;">
        <h4>⚠️ Important Disclaimers</h4>
        <ul style="color:#94a3b8; font-size:0.9rem; line-height:1.8;">
            <li>TradeMind AI provides <strong>analysis and probabilities</strong>, not guaranteed predictions</li>
            <li>Always use <strong>stop losses</strong> and proper position sizing</li>
            <li>Test all strategies in <strong>paper trading mode</strong> before going live</li>
            <li>Past performance does not guarantee future results</li>
            <li>Trading involves significant risk — only trade capital you can afford to lose</li>
            <li>This software is for <strong>educational purposes</strong></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────

st.divider()
st.markdown("""
<div style="text-align:center; color:#475569; font-size:0.75rem; padding:1rem;">
    🤖 TradeMind AI v2.0 — Quantum Edition | Built with Python + Streamlit + AI<br>
    NSE • Crypto • Options • SMC • Whale Tracking • News Sentiment<br>
    <strong style="color:#1e3a5f;">⚠️ Not financial advice. Trade responsibly.</strong>
</div>
""", unsafe_allow_html=True)
