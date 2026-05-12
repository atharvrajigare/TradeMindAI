# TradeMind AI — Project File Structure

## Folder Layout

```
TradeMindAI/
│
├── app.py                          ← MAIN FILE — Run this with Streamlit
├── requirements.txt                ← Install all dependencies
├── .env.example                    ← Copy to .env and fill your API keys
│
├── core/
│   ├── candle_engine.py            ← Candlestick pattern detection + all indicators
│   ├── smc_engine.py               ← Smart Money Concept (OB, BOS, CHOCH, FVG)
│   ├── whale_tracker.py            ← Whale/institutional activity detection
│   ├── risk_manager.py             ← Position sizing, stop loss, daily limits
│   └── auto_trader.py              ← Paper + Live trading (Zerodha, Binance, Bybit)
│
├── ai/
│   ├── predictor.py                ← XGBoost + LSTM AI prediction engine
│   └── news_sentiment.py           ← FinBERT / keyword news sentiment analyzer
│
├── data/
│   └── fetcher.py                  ← yfinance data fetcher (NSE + Crypto + Options)
│
├── alerts/
│   └── telegram_bot.py             ← Telegram alert system
│
├── backtest/
│   └── backtester.py               ← Strategy backtesting engine
│
└── utils/
    └── voice_assistant.py          ← Voice command + speech output

```

## How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Configure API keys
```bash
cp .env.example .env
# Edit .env and fill in your keys
```

### Step 3 — Run the dashboard
```bash
streamlit run app.py
```

## Files You Need to Create (Copy These)

| # | File Path | What It Does |
|---|-----------|--------------|
| 1 | `app.py` | Main Streamlit dashboard UI |
| 2 | `requirements.txt` | All Python dependencies |
| 3 | `.env.example` | API key template |
| 4 | `core/candle_engine.py` | Candle patterns + indicators |
| 5 | `core/smc_engine.py` | Smart Money Concept engine |
| 6 | `core/whale_tracker.py` | Whale activity tracker |
| 7 | `core/risk_manager.py` | Risk management engine |
| 8 | `core/auto_trader.py` | Auto-trading (paper + live) |
| 9 | `ai/predictor.py` | AI prediction (XGBoost) |
| 10 | `ai/news_sentiment.py` | News sentiment analyzer |
| 11 | `data/fetcher.py` | Data fetcher (NSE + Crypto) |
| 12 | `alerts/telegram_bot.py` | Telegram alerts |
| 13 | `backtest/backtester.py` | Backtesting system |
| 14 | `utils/voice_assistant.py` | Voice assistant |

## Required __init__.py files
Create empty files at:
- core/__init__.py
- ai/__init__.py
- data/__init__.py
- alerts/__init__.py
- backtest/__init__.py
- utils/__init__.py
