"""
TradeMind AI — Data Fetcher
Fetches OHLCV data for NSE stocks, crypto, and global indices.
Sources: yfinance (primary), CCXT for crypto exchanges.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional
import os


# NSE Stock universe (top 50 + Nifty components)
NSE_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "BAJFINANCE", "WIPRO", "BHARTIARTL", "ITC",
    "ASIANPAINT", "KOTAKBANK", "LTIM", "MARUTI", "SUNPHARMA",
    "TITAN", "NESTLEIND", "ULTRACEMCO", "POWERGRID", "NTPC",
    "ONGC", "COALINDIA", "BPCL", "GRASIM", "ADANIENTS",
    "TATAMOTORS", "TATACONSUM", "SBILIFE", "BAJAJFINSV", "HCLTECH",
    "TECHM", "DRREDDY", "CIPLA", "DIVISLAB", "APOLLOHOSP",
    "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO", "M&M", "JSWSTEEL",
    "TATASTEEL", "HINDALCO", "VEDL", "SAIL", "PIDILITIND",
    "DABUR", "MARICO", "BRITANNIA", "COLPAL", "HAVELLS"
]

CRYPTO_UNIVERSE = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "ADA-USD",
    "XRP-USD", "DOT-USD", "AVAX-USD", "MATIC-USD", "LINK-USD",
    "DOGE-USD", "SHIB-USD", "PEPE-USD", "WIF-USD", "BONK-USD"
]

TIMEFRAME_MAP = {
    "1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h",
    "4h": "4h", "1D": "1d", "1W": "1wk", "1M": "1mo"
}

PERIOD_MAP = {
    "1m": "7d", "5m": "60d", "15m": "60d", "1h": "730d",
    "4h": "730d", "1D": "5y", "1W": "10y", "1M": "max"
}


class DataFetcher:
    """
    Universal data fetcher. Supports:
    - NSE stocks (via yfinance with .NS suffix)
    - Crypto (via yfinance USD pairs)
    - Global indices (SPX, DJI, NASDAQ, etc.)
    """

    def get_ohlcv(self, symbol: str, timeframe: str = "1D") -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data for any symbol.
        Returns clean DataFrame or None if fetch fails.
        """
        yf_symbol = self._to_yf_symbol(symbol)
        yf_interval = TIMEFRAME_MAP.get(timeframe, "1d")
        yf_period = PERIOD_MAP.get(timeframe, "1y")

        try:
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(period=yf_period, interval=yf_interval, auto_adjust=True)

            if df is None or df.empty:
                return None

            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df = df.dropna()
            df.index = pd.to_datetime(df.index)
            df.index = df.index.tz_localize(None)
            return df

        except Exception as e:
            print(f"[DataFetcher] Error fetching {symbol}: {e}")
            return None

    def get_realtime_price(self, symbol: str) -> Optional[dict]:
        """Get latest price + basic info."""
        yf_symbol = self._to_yf_symbol(symbol)
        try:
            ticker = yf.Ticker(yf_symbol)
            info = ticker.fast_info
            hist = ticker.history(period="2d", interval="1d")

            if hist.empty:
                return None

            current = hist["Close"].iloc[-1]
            prev = hist["Close"].iloc[-2] if len(hist) >= 2 else current
            change = ((current - prev) / prev) * 100

            return {
                "symbol": symbol,
                "price": round(current, 2),
                "change_pct": round(change, 2),
                "volume": int(hist["Volume"].iloc[-1]),
                "high": round(hist["High"].iloc[-1], 2),
                "low": round(hist["Low"].iloc[-1], 2),
                "open": round(hist["Open"].iloc[-1], 2),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
        except Exception:
            return None

    def scan_nse_universe(self, top_n: int = 20) -> pd.DataFrame:
        """
        Scan NSE universe for notable movers.
        Returns DataFrame with symbol, price, change, volume ratio, signal.
        """
        results = []
        for symbol in NSE_UNIVERSE[:top_n]:
            try:
                data = self.get_realtime_price(symbol)
                if data:
                    results.append({
                        "Symbol": symbol,
                        "Price": data["price"],
                        "Change%": data["change_pct"],
                        "Volume": data["volume"],
                        "Signal": "↑ UP" if data["change_pct"] > 1 else ("↓ DOWN" if data["change_pct"] < -1 else "→ FLAT")
                    })
            except Exception:
                continue

        if not results:
            return pd.DataFrame()

        df = pd.DataFrame(results)
        df = df.sort_values("Change%", ascending=False)
        return df

    def get_options_chain(self, symbol: str) -> Optional[dict]:
        """
        Fetch options chain for NSE/US stocks.
        Returns OI, PCR, max pain analysis.
        """
        yf_symbol = self._to_yf_symbol(symbol)
        try:
            ticker = yf.Ticker(yf_symbol)
            expirations = ticker.options

            if not expirations:
                return None

            # Get nearest expiry
            nearest = expirations[0]
            chain = ticker.option_chain(nearest)
            calls = chain.calls
            puts = chain.puts

            # Put/Call ratio
            total_call_oi = calls["openInterest"].sum()
            total_put_oi = puts["openInterest"].sum()
            pcr = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else 0

            # Max pain
            current_price = self.get_realtime_price(symbol)
            max_pain = self._calculate_max_pain(calls, puts)

            # Dominant strike analysis
            top_call = calls.nlargest(3, "openInterest")[["strike", "openInterest"]]
            top_put = puts.nlargest(3, "openInterest")[["strike", "openInterest"]]

            # IV summary
            avg_call_iv = calls["impliedVolatility"].mean()
            avg_put_iv = puts["impliedVolatility"].mean()

            return {
                "symbol": symbol,
                "expiry": nearest,
                "pcr": pcr,
                "max_pain": max_pain,
                "call_oi": int(total_call_oi),
                "put_oi": int(total_put_oi),
                "avg_iv": round((avg_call_iv + avg_put_iv) / 2 * 100, 2),
                "top_call_strikes": top_call.to_dict("records"),
                "top_put_strikes": top_put.to_dict("records"),
                "bias": "BEARISH" if pcr > 1.2 else ("BULLISH" if pcr < 0.7 else "NEUTRAL")
            }
        except Exception as e:
            return None

    def _calculate_max_pain(self, calls: pd.DataFrame, puts: pd.DataFrame) -> float:
        """Calculate max pain strike (where total options OI loss is minimized)."""
        try:
            strikes = sorted(set(calls["strike"].tolist() + puts["strike"].tolist()))
            min_loss = float("inf")
            max_pain_strike = strikes[len(strikes) // 2]

            for s in strikes:
                call_loss = ((s - calls["strike"]).clip(lower=0) * calls["openInterest"]).sum()
                put_loss = ((puts["strike"] - s).clip(lower=0) * puts["openInterest"]).sum()
                total_loss = call_loss + put_loss
                if total_loss < min_loss:
                    min_loss = total_loss
                    max_pain_strike = s

            return round(max_pain_strike, 2)
        except Exception:
            return 0.0

    def get_crypto_metrics(self, symbol: str) -> Optional[dict]:
        """
        Fetch additional crypto-specific metrics.
        Funding rate, liquidation levels (estimated from ATR).
        """
        df = self.get_ohlcv(symbol, "1D")
        if df is None:
            return None

        try:
            price = df["Close"].iloc[-1]
            atr = df["High"].subtract(df["Low"]).tail(14).mean()

            # Estimated liquidation zones based on ATR
            liq_long_10x = round(price * 0.9, 2)
            liq_short_10x = round(price * 1.1, 2)
            liq_long_20x = round(price * 0.95, 2)
            liq_short_20x = round(price * 1.05, 2)

            # 30-day return
            ret_30d = ((price - df["Close"].iloc[-30]) / df["Close"].iloc[-30] * 100) if len(df) >= 30 else 0

            return {
                "symbol": symbol,
                "price": round(price, 4),
                "atr_daily": round(atr, 4),
                "volatility_pct": round(atr / price * 100, 2),
                "liq_long_10x": liq_long_10x,
                "liq_short_10x": liq_short_10x,
                "liq_long_20x": liq_long_20x,
                "liq_short_20x": liq_short_20x,
                "ret_30d": round(ret_30d, 2)
            }
        except Exception:
            return None

    def _to_yf_symbol(self, symbol: str) -> str:
        """Convert symbol to yfinance format."""
        symbol = symbol.upper().strip()

        # Already formatted
        if "-USD" in symbol or ".NS" in symbol or ".BO" in symbol:
            return symbol

        # Crypto (common coins)
        crypto_base = ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOGE",
                        "DOT", "AVAX", "MATIC", "LINK", "SHIB", "PEPE", "WIF", "BONK"]
        if symbol in crypto_base:
            return f"{symbol}-USD"

        # NSE stocks — try .NS suffix
        if symbol in [s.replace(".NS", "") for s in NSE_UNIVERSE] or symbol in NSE_UNIVERSE:
            return f"{symbol}.NS"

        return symbol
