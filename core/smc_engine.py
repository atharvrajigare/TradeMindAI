"""
TradeMind AI — Smart Money Concept (SMC) Engine
Detects institutional footprints: Order Blocks, BOS, CHOCH, FVG, Liquidity Grabs.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field


@dataclass
class OrderBlock:
    index: int
    price_high: float
    price_low: float
    direction: str          # BULLISH / BEARISH
    strength: str
    description: str


@dataclass
class FairValueGap:
    index: int
    gap_high: float
    gap_low: float
    direction: str
    filled: bool


@dataclass
class StructureEvent:
    index: int
    event_type: str         # BOS / CHOCH
    level: float
    direction: str
    description: str


@dataclass
class LiquidityZone:
    price: float
    zone_type: str          # EQUAL_HIGHS / EQUAL_LOWS / STOP_HUNT
    description: str


@dataclass
class SMCAnalysis:
    order_blocks: list[OrderBlock]
    fair_value_gaps: list[FairValueGap]
    structure_events: list[StructureEvent]
    liquidity_zones: list[LiquidityZone]
    bias: str               # BULLISH / BEARISH / NEUTRAL
    explanation: list[str]


class SMCEngine:
    """
    Smart Money Concept analysis.
    Identifies how institutional traders (smart money) are likely positioned.
    """

    def analyze(self, df: pd.DataFrame) -> SMCAnalysis:
        df = df.copy().reset_index(drop=True)
        order_blocks = self._find_order_blocks(df)
        fvgs = self._find_fair_value_gaps(df)
        structure = self._find_structure_events(df)
        liquidity = self._find_liquidity_zones(df)
        bias, explanation = self._determine_bias(df, order_blocks, fvgs, structure, liquidity)

        return SMCAnalysis(
            order_blocks=order_blocks,
            fair_value_gaps=fvgs,
            structure_events=structure,
            liquidity_zones=liquidity,
            bias=bias,
            explanation=explanation
        )

    # ─────────────────────────────────────────
    # ORDER BLOCKS
    # ─────────────────────────────────────────

    def _find_order_blocks(self, df: pd.DataFrame) -> list[OrderBlock]:
        """
        Order block = last opposing candle before a strong impulsive move.
        Bullish OB: last bearish candle before a strong up move.
        Bearish OB: last bullish candle before a strong down move.
        """
        order_blocks = []
        closes = df["Close"].values
        opens = df["Open"].values
        highs = df["High"].values
        lows = df["Low"].values

        for i in range(3, len(df) - 1):
            # Check for strong impulse move up (3 consecutive up candles)
            if all(closes[j] > opens[j] for j in range(i-1, min(i+2, len(df)))):
                # Find last bearish candle before this
                for k in range(i-1, max(i-6, 0), -1):
                    if closes[k] < opens[k]:
                        strength = "STRONG" if (closes[i] - opens[i-1]) > 1.5 * abs(closes[k] - opens[k]) else "MODERATE"
                        order_blocks.append(OrderBlock(
                            index=k,
                            price_high=highs[k],
                            price_low=lows[k],
                            direction="BULLISH",
                            strength=strength,
                            description=f"Bullish OB at {lows[k]:.2f}–{highs[k]:.2f} — institutions likely buying this zone"
                        ))
                        break

            # Check for strong impulse move down
            if all(closes[j] < opens[j] for j in range(i-1, min(i+2, len(df)))):
                for k in range(i-1, max(i-6, 0), -1):
                    if closes[k] > opens[k]:
                        strength = "STRONG" if (opens[i-1] - closes[i]) > 1.5 * abs(closes[k] - opens[k]) else "MODERATE"
                        order_blocks.append(OrderBlock(
                            index=k,
                            price_high=highs[k],
                            price_low=lows[k],
                            direction="BEARISH",
                            strength=strength,
                            description=f"Bearish OB at {lows[k]:.2f}–{highs[k]:.2f} — institutions likely selling this zone"
                        ))
                        break

        # Return most recent 5 OBs
        return order_blocks[-5:] if order_blocks else []

    # ─────────────────────────────────────────
    # FAIR VALUE GAPS
    # ─────────────────────────────────────────

    def _find_fair_value_gaps(self, df: pd.DataFrame) -> list[FairValueGap]:
        """
        FVG = 3-candle gap where candle 1 high < candle 3 low (bullish)
              or candle 1 low > candle 3 high (bearish).
        """
        fvgs = []
        highs = df["High"].values
        lows = df["Low"].values
        closes = df["Close"].values

        for i in range(1, len(df) - 1):
            # Bullish FVG
            if lows[i+1] > highs[i-1]:
                filled = any(lows[j] <= highs[i-1] for j in range(i+2, len(df)))
                fvgs.append(FairValueGap(
                    index=i,
                    gap_high=lows[i+1],
                    gap_low=highs[i-1],
                    direction="BULLISH",
                    filled=filled
                ))

            # Bearish FVG
            if highs[i+1] < lows[i-1]:
                filled = any(highs[j] >= lows[i-1] for j in range(i+2, len(df)))
                fvgs.append(FairValueGap(
                    index=i,
                    gap_high=lows[i-1],
                    gap_low=highs[i+1],
                    direction="BEARISH",
                    filled=filled
                ))

        unfilled = [f for f in fvgs if not f.filled]
        return unfilled[-5:] if unfilled else fvgs[-3:]

    # ─────────────────────────────────────────
    # BREAK OF STRUCTURE & CHANGE OF CHARACTER
    # ─────────────────────────────────────────

    def _find_structure_events(self, df: pd.DataFrame) -> list[StructureEvent]:
        events = []
        highs = df["High"].values
        lows = df["Low"].values
        closes = df["Close"].values

        swing_highs = []
        swing_lows = []

        for i in range(2, len(df) - 2):
            if highs[i] == max(highs[i-2:i+3]):
                swing_highs.append((i, highs[i]))
            if lows[i] == min(lows[i-2:i+3]):
                swing_lows.append((i, lows[i]))

        # BOS: Price breaks a previous swing high/low in trend direction
        for j in range(1, len(swing_highs)):
            idx, level = swing_highs[j]
            prev_idx, prev_level = swing_highs[j-1]
            if level > prev_level:
                events.append(StructureEvent(
                    index=idx, event_type="BOS", level=level,
                    direction="BULLISH",
                    description=f"Break of Structure (Bullish) — higher high at {level:.2f}, trend continuing up"
                ))

        for j in range(1, len(swing_lows)):
            idx, level = swing_lows[j]
            prev_idx, prev_level = swing_lows[j-1]
            if level < prev_level:
                events.append(StructureEvent(
                    index=idx, event_type="BOS", level=level,
                    direction="BEARISH",
                    description=f"Break of Structure (Bearish) — lower low at {level:.2f}, trend continuing down"
                ))

        # CHOCH: Opposite break suggests character change
        if len(swing_highs) >= 2 and len(swing_lows) >= 2:
            last_low_idx, last_low = swing_lows[-1]
            prev_low_idx, prev_low = swing_lows[-2]
            last_high_idx, last_high = swing_highs[-1]
            prev_high_idx, prev_high = swing_highs[-2]

            if last_low > prev_low and closes[-1] < last_low:
                events.append(StructureEvent(
                    index=len(df)-1, event_type="CHOCH", level=last_low,
                    direction="BEARISH",
                    description=f"Change of Character (Bearish) — trend may be reversing down from {last_low:.2f}"
                ))

            if last_high < prev_high and closes[-1] > last_high:
                events.append(StructureEvent(
                    index=len(df)-1, event_type="CHOCH", level=last_high,
                    direction="BULLISH",
                    description=f"Change of Character (Bullish) — trend may be reversing up from {last_high:.2f}"
                ))

        return events[-6:]

    # ─────────────────────────────────────────
    # LIQUIDITY ZONES
    # ─────────────────────────────────────────

    def _find_liquidity_zones(self, df: pd.DataFrame) -> list[LiquidityZone]:
        zones = []
        highs = df["High"].values
        lows = df["Low"].values

        # Equal highs = liquidity cluster above
        tolerance = df["Close"].mean() * 0.002
        for i in range(5, len(df)):
            window_highs = highs[i-5:i]
            if max(window_highs) - min(window_highs) < tolerance:
                level = np.mean(window_highs)
                zones.append(LiquidityZone(
                    price=round(level, 2),
                    zone_type="EQUAL_HIGHS",
                    description=f"Liquidity cluster (equal highs) at {level:.2f} — stop hunts likely above"
                ))
                break

        # Equal lows = liquidity cluster below
        for i in range(5, len(df)):
            window_lows = lows[i-5:i]
            if max(window_lows) - min(window_lows) < tolerance:
                level = np.mean(window_lows)
                zones.append(LiquidityZone(
                    price=round(level, 2),
                    zone_type="EQUAL_LOWS",
                    description=f"Liquidity cluster (equal lows) at {level:.2f} — stop hunts likely below"
                ))
                break

        return zones

    # ─────────────────────────────────────────
    # BIAS DETERMINATION
    # ─────────────────────────────────────────

    def _determine_bias(self, df, order_blocks, fvgs, structure, liquidity):
        score = 0
        explanation = []

        # Structure
        bos_bull = sum(1 for e in structure if e.event_type == "BOS" and e.direction == "BULLISH")
        bos_bear = sum(1 for e in structure if e.event_type == "BOS" and e.direction == "BEARISH")
        choch = [e for e in structure if e.event_type == "CHOCH"]

        score += bos_bull - bos_bear
        if bos_bull > 0:
            explanation.append(f"✅ {bos_bull} Bullish Break(s) of Structure detected")
        if bos_bear > 0:
            explanation.append(f"🔴 {bos_bear} Bearish Break(s) of Structure detected")
        for c in choch:
            explanation.append(f"⚡ CHOCH ({c.direction}) — potential trend reversal at {c.level:.2f}")

        # Order Blocks
        current_price = df["Close"].iloc[-1]
        nearby_obs = [ob for ob in order_blocks if ob.price_low <= current_price <= ob.price_high * 1.02]
        for ob in nearby_obs:
            if ob.direction == "BULLISH":
                score += 2
                explanation.append(f"🟢 Price at Bullish Order Block ({ob.price_low:.2f}–{ob.price_high:.2f}) — institutional buy zone")
            else:
                score -= 2
                explanation.append(f"🔴 Price at Bearish Order Block ({ob.price_low:.2f}–{ob.price_high:.2f}) — institutional sell zone")

        # FVGs
        unfilled_bull_fvgs = [f for f in fvgs if not f.filled and f.direction == "BULLISH"]
        unfilled_bear_fvgs = [f for f in fvgs if not f.filled and f.direction == "BEARISH"]
        if unfilled_bull_fvgs:
            score += 1
            explanation.append(f"📊 {len(unfilled_bull_fvgs)} Unfilled Bullish FVG(s) acting as support")
        if unfilled_bear_fvgs:
            score -= 1
            explanation.append(f"📉 {len(unfilled_bear_fvgs)} Unfilled Bearish FVG(s) acting as resistance")

        # Liquidity
        for lz in liquidity:
            if lz.zone_type == "EQUAL_HIGHS" and current_price > lz.price * 0.98:
                explanation.append(f"⚠️ Price approaching equal highs liquidity at {lz.price:.2f} — possible stop hunt above")
            elif lz.zone_type == "EQUAL_LOWS" and current_price < lz.price * 1.02:
                explanation.append(f"⚠️ Price approaching equal lows liquidity at {lz.price:.2f} — possible stop hunt below")

        if score >= 2:
            bias = "BULLISH"
        elif score <= -2:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        return bias, explanation
