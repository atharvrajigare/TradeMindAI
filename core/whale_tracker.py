"""
TradeMind AI — Whale Activity Tracker
Detects large institutional/whale movements in stocks and crypto.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class WhaleEvent:
    event_type: str         # LARGE_VOLUME / BLOCK_DEAL / ABNORMAL_OI / ACCUMULATION / DISTRIBUTION
    description: str
    significance: str       # HIGH / MEDIUM / LOW
    direction: str          # BULLISH / BEARISH / NEUTRAL


@dataclass
class WhaleAnalysis:
    symbol: str
    events: list[WhaleEvent]
    verdict: str            # ACCUMULATING / DISTRIBUTING / NEUTRAL
    confidence: str
    explanation: list[str]


class WhaleTracker:
    """
    Detects whale activity using:
    1. Abnormal volume spikes
    2. Large block trades (inferred from volume/price action)
    3. OBV divergence (institutional accumulation/distribution)
    4. Delivery volume patterns (NSE-specific concept)
    5. Price-volume divergence
    """

    def analyze(self, df: pd.DataFrame, symbol: str, options_data: Optional[dict] = None) -> WhaleAnalysis:
        events = []

        events.extend(self._detect_volume_spikes(df))
        events.extend(self._detect_obv_divergence(df))
        events.extend(self._detect_price_volume_divergence(df))
        events.extend(self._detect_block_deals(df))
        if options_data:
            events.extend(self._analyze_options_flow(options_data))

        verdict, confidence, explanation = self._determine_verdict(events, df)

        return WhaleAnalysis(
            symbol=symbol,
            events=events,
            verdict=verdict,
            confidence=confidence,
            explanation=explanation
        )

    # ─────────────────────────────────────────
    # VOLUME SPIKE DETECTION
    # ─────────────────────────────────────────

    def _detect_volume_spikes(self, df: pd.DataFrame) -> list[WhaleEvent]:
        events = []
        volumes = df["Volume"]
        closes = df["Close"]
        opens = df["Open"]

        avg_vol = volumes.rolling(20).mean()
        std_vol = volumes.rolling(20).std()

        for i in range(20, len(df)):
            vol = volumes.iloc[i]
            avg = avg_vol.iloc[i]
            std = std_vol.iloc[i]
            ratio = vol / avg if avg > 0 else 1

            if ratio >= 3.0:  # 3x average = whale territory
                is_bullish = closes.iloc[i] > opens.iloc[i]
                events.append(WhaleEvent(
                    event_type="LARGE_VOLUME",
                    description=f"Extreme volume spike: {ratio:.1f}x average on day {i} — {'buying' if is_bullish else 'selling'} pressure",
                    significance="HIGH",
                    direction="BULLISH" if is_bullish else "BEARISH"
                ))
            elif ratio >= 2.0:
                is_bullish = closes.iloc[i] > opens.iloc[i]
                events.append(WhaleEvent(
                    event_type="LARGE_VOLUME",
                    description=f"Volume spike: {ratio:.1f}x average — institutional {'accumulation' if is_bullish else 'distribution'} possible",
                    significance="MEDIUM",
                    direction="BULLISH" if is_bullish else "BEARISH"
                ))

        return events[-3:]  # Most recent events

    # ─────────────────────────────────────────
    # OBV DIVERGENCE
    # ─────────────────────────────────────────

    def _detect_obv_divergence(self, df: pd.DataFrame) -> list[WhaleEvent]:
        """
        OBV rising while price falling = BULLISH divergence (stealth accumulation).
        OBV falling while price rising = BEARISH divergence (smart money selling).
        """
        events = []
        closes = df["Close"]
        volumes = df["Volume"]

        obv = (np.sign(closes.diff()) * volumes).cumsum()

        if len(df) < 20:
            return events

        price_20d_change = (closes.iloc[-1] - closes.iloc[-20]) / closes.iloc[-20]
        obv_20d_change = (obv.iloc[-1] - obv.iloc[-20]) / abs(obv.iloc[-20]) if obv.iloc[-20] != 0 else 0

        if obv_20d_change > 0.1 and price_20d_change < 0.02:
            events.append(WhaleEvent(
                event_type="ACCUMULATION",
                description=f"Bullish OBV divergence: OBV up {obv_20d_change*100:.1f}% while price flat/down. Smart money accumulating quietly.",
                significance="HIGH",
                direction="BULLISH"
            ))
        elif obv_20d_change < -0.1 and price_20d_change > -0.02:
            events.append(WhaleEvent(
                event_type="DISTRIBUTION",
                description=f"Bearish OBV divergence: OBV down {abs(obv_20d_change)*100:.1f}% while price flat/up. Institutions distributing into strength.",
                significance="HIGH",
                direction="BEARISH"
            ))

        return events

    # ─────────────────────────────────────────
    # PRICE-VOLUME DIVERGENCE
    # ─────────────────────────────────────────

    def _detect_price_volume_divergence(self, df: pd.DataFrame) -> list[WhaleEvent]:
        """
        New highs with declining volume = distribution (bearish).
        New lows with declining volume = accumulation (bullish).
        """
        events = []
        if len(df) < 10:
            return events

        recent_closes = df["Close"].tail(10)
        recent_volumes = df["Volume"].tail(10)

        price_making_new_high = recent_closes.iloc[-1] >= recent_closes.max() * 0.98
        price_making_new_low = recent_closes.iloc[-1] <= recent_closes.min() * 1.02
        volume_declining = recent_volumes.iloc[-3:].mean() < recent_volumes.mean() * 0.7

        if price_making_new_high and volume_declining:
            events.append(WhaleEvent(
                event_type="DISTRIBUTION",
                description="Price at highs with declining volume — smart money selling into retail buying. Caution.",
                significance="HIGH",
                direction="BEARISH"
            ))
        elif price_making_new_low and volume_declining:
            events.append(WhaleEvent(
                event_type="ACCUMULATION",
                description="Price at lows with declining volume — sellers exhausted. Potential institutional accumulation zone.",
                significance="MEDIUM",
                direction="BULLISH"
            ))

        return events

    # ─────────────────────────────────────────
    # BLOCK DEAL DETECTION (Inferred)
    # ─────────────────────────────────────────

    def _detect_block_deals(self, df: pd.DataFrame) -> list[WhaleEvent]:
        """
        Infer block deals from: sudden large candle body + high volume but low impact on price.
        Real block deal data would need NSE API access.
        """
        events = []
        if len(df) < 5:
            return events

        latest = df.iloc[-1]
        avg_vol = df["Volume"].tail(20).mean()
        vol_ratio = latest["Volume"] / avg_vol if avg_vol > 0 else 1

        body = abs(latest["Close"] - latest["Open"])
        full_range = latest["High"] - latest["Low"]
        tight_range = full_range > 0 and (body / full_range) > 0.8

        if vol_ratio > 2.5 and tight_range:
            direction = "BULLISH" if latest["Close"] > latest["Open"] else "BEARISH"
            events.append(WhaleEvent(
                event_type="BLOCK_DEAL",
                description=f"Probable block deal: {vol_ratio:.1f}x volume with tight price range — {'institutional buying' if direction=='BULLISH' else 'institutional selling'}",
                significance="HIGH",
                direction=direction
            ))

        return events

    # ─────────────────────────────────────────
    # OPTIONS FLOW ANALYSIS
    # ─────────────────────────────────────────

    def _analyze_options_flow(self, options_data: dict) -> list[WhaleEvent]:
        events = []
        pcr = options_data.get("pcr", 1.0)
        call_oi = options_data.get("call_oi", 0)
        put_oi = options_data.get("put_oi", 0)

        if pcr > 1.5:
            events.append(WhaleEvent(
                event_type="ABNORMAL_OI",
                description=f"Extreme Put/Call ratio ({pcr:.2f}) — heavy put buying, whales hedging or expecting downside",
                significance="HIGH",
                direction="BEARISH"
            ))
        elif pcr < 0.5:
            events.append(WhaleEvent(
                event_type="ABNORMAL_OI",
                description=f"Low Put/Call ratio ({pcr:.2f}) — aggressive call buying, institutions positioning for upside",
                significance="HIGH",
                direction="BULLISH"
            ))

        # Check top call/put strikes
        top_calls = options_data.get("top_call_strikes", [])
        if top_calls:
            highest_call = max(top_calls, key=lambda x: x.get("openInterest", 0))
            events.append(WhaleEvent(
                event_type="ABNORMAL_OI",
                description=f"Massive call OI at strike {highest_call.get('strike', 'N/A')} — key resistance/target level",
                significance="MEDIUM",
                direction="BEARISH"  # Heavy call writing at strike = resistance
            ))

        return events

    # ─────────────────────────────────────────
    # VERDICT
    # ─────────────────────────────────────────

    def _determine_verdict(self, events: list[WhaleEvent], df: pd.DataFrame):
        bull_score = sum(1 for e in events if e.direction == "BULLISH" and e.significance == "HIGH") * 2 + \
                     sum(1 for e in events if e.direction == "BULLISH" and e.significance == "MEDIUM")
        bear_score = sum(1 for e in events if e.direction == "BEARISH" and e.significance == "HIGH") * 2 + \
                     sum(1 for e in events if e.direction == "BEARISH" and e.significance == "MEDIUM")

        if bull_score > bear_score + 1:
            verdict = "ACCUMULATING"
            confidence = "HIGH" if bull_score >= 4 else "MEDIUM"
        elif bear_score > bull_score + 1:
            verdict = "DISTRIBUTING"
            confidence = "HIGH" if bear_score >= 4 else "MEDIUM"
        else:
            verdict = "NEUTRAL"
            confidence = "LOW"

        explanation = []
        if not events:
            explanation.append("No significant whale activity detected in recent data")
        else:
            for e in events[:4]:
                icon = "🟢" if e.direction == "BULLISH" else ("🔴" if e.direction == "BEARISH" else "⚪")
                explanation.append(f"{icon} [{e.event_type}] {e.description}")

        return verdict, confidence, explanation
