"""
TradeMind AI — Candle Analysis Engine
Detects candlestick patterns and calculates all technical indicators.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional
import ta


@dataclass
class CandlePattern:
    name: str
    direction: str          # BULLISH / BEARISH / NEUTRAL
    strength: str           # STRONG / MODERATE / WEAK
    description: str


@dataclass
class IndicatorSnapshot:
    rsi: float
    ema9: float
    ema21: float
    ema50: float
    ema200: float
    macd: float
    macd_signal: float
    macd_hist: float
    bb_upper: float
    bb_lower: float
    bb_mid: float
    atr: float
    adx: float
    obv: float
    vwap: Optional[float]
    stoch_k: float
    stoch_d: float
    cci: float
    mfi: float


@dataclass
class CandleAnalysis:
    symbol: str
    timeframe: str
    trend: str              # UPTREND / DOWNTREND / SIDEWAYS
    patterns: list[CandlePattern]
    indicators: IndicatorSnapshot
    support: float
    resistance: float
    volume_analysis: str
    momentum: str           # STRONG / WEAK / FADING
    summary: str


class CandleAnalyzer:
    """
    Full candlestick + indicator analysis engine.
    Works on any OHLCV dataframe.
    """

    def analyze(self, df: pd.DataFrame, symbol: str, timeframe: str = "1D") -> CandleAnalysis:
        df = self._compute_indicators(df)
        patterns = self._detect_patterns(df)
        indicators = self._extract_indicators(df)
        trend = self._detect_trend(df)
        support, resistance = self._find_support_resistance(df)
        volume_analysis = self._analyze_volume(df)
        momentum = self._assess_momentum(indicators)
        summary = self._generate_summary(symbol, trend, patterns, indicators, volume_analysis)

        return CandleAnalysis(
            symbol=symbol,
            timeframe=timeframe,
            trend=trend,
            patterns=patterns,
            indicators=indicators,
            support=support,
            resistance=resistance,
            volume_analysis=volume_analysis,
            momentum=momentum,
            summary=summary
        )

    # ─────────────────────────────────────────
    # INDICATOR COMPUTATION
    # ─────────────────────────────────────────

    def _compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

        # EMAs
        for p in [9, 21, 50, 200]:
            df[f"ema{p}"] = ta.trend.EMAIndicator(c, window=p).ema_indicator()

        # RSI
        df["rsi"] = ta.momentum.RSIIndicator(c, window=14).rsi()

        # MACD
        macd = ta.trend.MACD(c)
        df["macd"] = macd.macd()
        df["macd_signal"] = macd.macd_signal()
        df["macd_hist"] = macd.macd_diff()

        # Bollinger Bands
        bb = ta.volatility.BollingerBands(c, window=20)
        df["bb_upper"] = bb.bollinger_hband()
        df["bb_lower"] = bb.bollinger_lband()
        df["bb_mid"] = bb.bollinger_mavg()

        # ATR
        df["atr"] = ta.volatility.AverageTrueRange(h, l, c).average_true_range()

        # ADX
        adx = ta.trend.ADXIndicator(h, l, c)
        df["adx"] = adx.adx()

        # OBV
        df["obv"] = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()

        # Stochastic
        stoch = ta.momentum.StochasticOscillator(h, l, c)
        df["stoch_k"] = stoch.stoch()
        df["stoch_d"] = stoch.stoch_signal()

        # CCI
        df["cci"] = ta.trend.CCIIndicator(h, l, c).cci()

        # MFI
        df["mfi"] = ta.volume.MFIIndicator(h, l, c, v).money_flow_index()

        # VWAP (intraday only)
        try:
            df["vwap"] = (v * (h + l + c) / 3).cumsum() / v.cumsum()
        except Exception:
            df["vwap"] = np.nan

        return df

    # ─────────────────────────────────────────
    # PATTERN DETECTION
    # ─────────────────────────────────────────

    def _detect_patterns(self, df: pd.DataFrame) -> list[CandlePattern]:
        patterns = []
        if len(df) < 3:
            return patterns

        o = df["Open"].values
        h = df["High"].values
        l = df["Low"].values
        c = df["Close"].values
        v = df["Volume"].values

        # Check last 3 candles
        i = len(df) - 1
        body = abs(c[i] - o[i])
        full_range = h[i] - l[i]
        upper_wick = h[i] - max(c[i], o[i])
        lower_wick = min(c[i], o[i]) - l[i]
        avg_volume = np.mean(v[max(0, i-20):i])

        # ── Hammer ──
        if (lower_wick >= 2 * body and upper_wick <= 0.1 * full_range and c[i] > o[i]):
            patterns.append(CandlePattern(
                name="Hammer",
                direction="BULLISH",
                strength="STRONG" if v[i] > avg_volume * 1.5 else "MODERATE",
                description="Long lower wick shows strong buyer rejection at lows"
            ))

        # ── Shooting Star ──
        if (upper_wick >= 2 * body and lower_wick <= 0.1 * full_range and c[i] < o[i]):
            patterns.append(CandlePattern(
                name="Shooting Star",
                direction="BEARISH",
                strength="STRONG" if v[i] > avg_volume * 1.5 else "MODERATE",
                description="Long upper wick signals seller rejection at highs"
            ))

        # ── Bullish Engulfing ──
        if i >= 1 and c[i] > o[i] and o[i-1] > c[i-1]:
            if o[i] <= c[i-1] and c[i] >= o[i-1]:
                patterns.append(CandlePattern(
                    name="Bullish Engulfing",
                    direction="BULLISH",
                    strength="STRONG",
                    description="Bulls fully engulf prior bearish candle — strong reversal signal"
                ))

        # ── Bearish Engulfing ──
        if i >= 1 and c[i] < o[i] and o[i-1] < c[i-1]:
            if o[i] >= c[i-1] and c[i] <= o[i-1]:
                patterns.append(CandlePattern(
                    name="Bearish Engulfing",
                    direction="BEARISH",
                    strength="STRONG",
                    description="Bears fully engulf prior bullish candle — strong reversal signal"
                ))

        # ── Doji ──
        if body <= 0.1 * full_range and full_range > 0:
            patterns.append(CandlePattern(
                name="Doji",
                direction="NEUTRAL",
                strength="MODERATE",
                description="Market indecision — watch for confirmation candle"
            ))

        # ── Morning Star ──
        if i >= 2:
            prev2_bearish = c[i-2] < o[i-2]
            prev1_small = abs(c[i-1] - o[i-1]) < abs(c[i-2] - o[i-2]) * 0.3
            cur_bullish = c[i] > o[i]
            if prev2_bearish and prev1_small and cur_bullish:
                patterns.append(CandlePattern(
                    name="Morning Star",
                    direction="BULLISH",
                    strength="STRONG",
                    description="Three-candle bullish reversal pattern after a downtrend"
                ))

        # ── Evening Star ──
        if i >= 2:
            prev2_bullish = c[i-2] > o[i-2]
            prev1_small = abs(c[i-1] - o[i-1]) < abs(c[i-2] - o[i-2]) * 0.3
            cur_bearish = c[i] < o[i]
            if prev2_bullish and prev1_small and cur_bearish:
                patterns.append(CandlePattern(
                    name="Evening Star",
                    direction="BEARISH",
                    strength="STRONG",
                    description="Three-candle bearish reversal pattern after an uptrend"
                ))

        # ── Marubozu Bullish ──
        if c[i] > o[i] and upper_wick <= 0.02 * full_range and lower_wick <= 0.02 * full_range:
            patterns.append(CandlePattern(
                name="Bullish Marubozu",
                direction="BULLISH",
                strength="STRONG",
                description="Full bullish candle with no wicks — complete buyer dominance"
            ))

        # ── Marubozu Bearish ──
        if c[i] < o[i] and upper_wick <= 0.02 * full_range and lower_wick <= 0.02 * full_range:
            patterns.append(CandlePattern(
                name="Bearish Marubozu",
                direction="BEARISH",
                strength="STRONG",
                description="Full bearish candle with no wicks — complete seller dominance"
            ))

        # ── Inverted Hammer ──
        if (upper_wick >= 2 * body and lower_wick <= 0.1 * full_range and c[i] > o[i]):
            patterns.append(CandlePattern(
                name="Inverted Hammer",
                direction="BULLISH",
                strength="MODERATE",
                description="Potential bullish reversal — needs confirmation"
            ))

        # ── Hanging Man ──
        if (lower_wick >= 2 * body and upper_wick <= 0.1 * full_range and c[i] < o[i]):
            patterns.append(CandlePattern(
                name="Hanging Man",
                direction="BEARISH",
                strength="MODERATE",
                description="Bearish warning after uptrend — sellers pushing back"
            ))

        return patterns if patterns else [CandlePattern(
            name="No Clear Pattern",
            direction="NEUTRAL",
            strength="WEAK",
            description="No major candlestick pattern detected on this candle"
        )]

    # ─────────────────────────────────────────
    # TREND DETECTION
    # ─────────────────────────────────────────

    def _detect_trend(self, df: pd.DataFrame) -> str:
        latest = df.iloc[-1]
        price = latest["Close"]
        ema21 = latest.get("ema21", price)
        ema50 = latest.get("ema50", price)
        ema200 = latest.get("ema200", price)

        if price > ema21 > ema50 > ema200:
            return "STRONG UPTREND"
        elif price > ema21 and price > ema50:
            return "UPTREND"
        elif price < ema21 < ema50 < ema200:
            return "STRONG DOWNTREND"
        elif price < ema21 and price < ema50:
            return "DOWNTREND"
        else:
            return "SIDEWAYS"

    # ─────────────────────────────────────────
    # SUPPORT / RESISTANCE
    # ─────────────────────────────────────────

    def _find_support_resistance(self, df: pd.DataFrame) -> tuple[float, float]:
        recent = df.tail(50)
        pivots_high = []
        pivots_low = []

        highs = recent["High"].values
        lows = recent["Low"].values

        for i in range(2, len(recent) - 2):
            if highs[i] == max(highs[i-2:i+3]):
                pivots_high.append(highs[i])
            if lows[i] == min(lows[i-2:i+3]):
                pivots_low.append(lows[i])

        current_price = df["Close"].iloc[-1]
        resistance = min([p for p in pivots_high if p > current_price], default=df["High"].max())
        support = max([p for p in pivots_low if p < current_price], default=df["Low"].min())

        return round(support, 2), round(resistance, 2)

    # ─────────────────────────────────────────
    # VOLUME ANALYSIS
    # ─────────────────────────────────────────

    def _analyze_volume(self, df: pd.DataFrame) -> str:
        recent_vol = df["Volume"].tail(5).mean()
        avg_vol = df["Volume"].tail(20).mean()
        ratio = recent_vol / avg_vol if avg_vol > 0 else 1.0

        latest = df.iloc[-1]
        price_up = latest["Close"] > latest["Open"]

        if ratio > 2.0:
            return f"VERY HIGH volume ({ratio:.1f}x avg) — {'accumulation' if price_up else 'distribution'}"
        elif ratio > 1.5:
            return f"HIGH volume ({ratio:.1f}x avg) — {'strong buying' if price_up else 'strong selling'}"
        elif ratio > 0.8:
            return f"NORMAL volume ({ratio:.1f}x avg)"
        else:
            return f"LOW volume ({ratio:.1f}x avg) — weak conviction move"

    # ─────────────────────────────────────────
    # MOMENTUM ASSESSMENT
    # ─────────────────────────────────────────

    def _assess_momentum(self, ind: IndicatorSnapshot) -> str:
        score = 0
        if ind.rsi > 60:
            score += 2
        elif ind.rsi > 50:
            score += 1
        elif ind.rsi < 40:
            score -= 2
        elif ind.rsi < 50:
            score -= 1

        if ind.macd > ind.macd_signal:
            score += 1
        else:
            score -= 1

        if ind.adx > 25:
            score += 1

        if score >= 3:
            return "STRONG BULLISH"
        elif score >= 1:
            return "MODERATE BULLISH"
        elif score == 0:
            return "NEUTRAL"
        elif score >= -2:
            return "MODERATE BEARISH"
        else:
            return "STRONG BEARISH"

    def _extract_indicators(self, df: pd.DataFrame) -> IndicatorSnapshot:
        r = df.iloc[-1]
        def g(col): return round(float(r.get(col, 0) or 0), 4)
        return IndicatorSnapshot(
            rsi=g("rsi"), ema9=g("ema9"), ema21=g("ema21"),
            ema50=g("ema50"), ema200=g("ema200"),
            macd=g("macd"), macd_signal=g("macd_signal"), macd_hist=g("macd_hist"),
            bb_upper=g("bb_upper"), bb_lower=g("bb_lower"), bb_mid=g("bb_mid"),
            atr=g("atr"), adx=g("adx"), obv=g("obv"),
            vwap=g("vwap") if not pd.isna(r.get("vwap", np.nan)) else None,
            stoch_k=g("stoch_k"), stoch_d=g("stoch_d"),
            cci=g("cci"), mfi=g("mfi")
        )

    def _generate_summary(self, symbol, trend, patterns, ind, vol) -> str:
        bullish_patterns = [p for p in patterns if p.direction == "BULLISH"]
        bearish_patterns = [p for p in patterns if p.direction == "BEARISH"]
        pat_str = bullish_patterns[0].name if bullish_patterns else (bearish_patterns[0].name if bearish_patterns else "No pattern")
        rsi_str = f"RSI {ind.rsi:.1f}"
        macd_str = "MACD bullish" if ind.macd > ind.macd_signal else "MACD bearish"
        return f"{symbol} | {trend} | {pat_str} | {rsi_str} | {macd_str} | {vol}"
