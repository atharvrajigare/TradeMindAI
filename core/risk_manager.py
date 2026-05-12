"""
TradeMind AI — Risk Management Engine
Position sizing, stop-loss, R:R ratio, daily loss limit enforcement.
"""

import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class TradeSetup:
    symbol: str
    signal: str                 # BUY / SELL
    entry_price: float
    stop_loss: float
    target1: float              # 1R
    target2: float              # 2R
    target3: float              # 3R
    position_size: int          # Number of shares/units
    position_value: float       # INR / USDT
    risk_amount: float          # Amount at risk
    risk_pct: float             # % of capital at risk
    reward_risk_ratio: float
    max_loss: float
    recommendation: str
    warnings: list[str]


class RiskManager:
    """
    Professional risk management.
    Never lets you blow up your account.
    """

    def __init__(self):
        self.capital = float(os.getenv("CAPITAL", 100000))
        self.max_risk_pct = float(os.getenv("MAX_RISK_PER_TRADE", 2.0))
        self.daily_loss_limit_pct = float(os.getenv("DAILY_LOSS_LIMIT", 5.0))
        self.daily_pnl = 0.0
        self.trades_today = 0

    def calculate_trade_setup(
        self,
        symbol: str,
        signal: str,
        entry: float,
        stop_loss: Optional[float] = None,
        target: Optional[float] = None,
        atr: Optional[float] = None
    ) -> TradeSetup:
        """
        Calculate complete trade setup with position sizing.
        Uses ATR-based stops if no stop_loss provided.
        """
        warnings = []

        # ── Auto-calculate stop loss from ATR ──
        if stop_loss is None and atr is not None:
            if signal == "BUY":
                stop_loss = round(entry - (atr * 1.5), 2)
            else:
                stop_loss = round(entry + (atr * 1.5), 2)
        elif stop_loss is None:
            # Default 2% stop
            if signal == "BUY":
                stop_loss = round(entry * 0.98, 2)
            else:
                stop_loss = round(entry * 1.02, 2)

        # ── Risk per unit ──
        if signal == "BUY":
            risk_per_unit = entry - stop_loss
        else:
            risk_per_unit = stop_loss - entry

        if risk_per_unit <= 0:
            warnings.append("⚠️ Invalid stop loss — stop must be on the correct side of entry")
            risk_per_unit = entry * 0.02  # fallback

        # ── Position sizing ──
        max_risk_amount = self.capital * (self.max_risk_pct / 100)
        position_size = int(max_risk_amount / risk_per_unit)
        position_value = round(position_size * entry, 2)
        actual_risk = round(position_size * risk_per_unit, 2)
        actual_risk_pct = round(actual_risk / self.capital * 100, 2)

        # ── Auto targets (R-multiples) ──
        if signal == "BUY":
            t1 = round(entry + risk_per_unit * 1.5, 2)
            t2 = round(entry + risk_per_unit * 2.5, 2)
            t3 = round(entry + risk_per_unit * 4.0, 2)
        else:
            t1 = round(entry - risk_per_unit * 1.5, 2)
            t2 = round(entry - risk_per_unit * 2.5, 2)
            t3 = round(entry - risk_per_unit * 4.0, 2)

        # Override with provided target
        if target is not None:
            t1 = target
            rr = abs(target - entry) / abs(risk_per_unit)
            if rr < 1.5:
                warnings.append(f"⚠️ R:R ratio only {rr:.1f} — consider better risk-reward")
        
        rr_ratio = round(abs(t1 - entry) / abs(risk_per_unit), 2) if risk_per_unit > 0 else 0

        # ── Checks & warnings ──
        if position_value > self.capital * 0.3:
            warnings.append("⚠️ Position size > 30% of capital — consider reducing")
        if rr_ratio < 1.5:
            warnings.append(f"⚠️ Low R:R ratio ({rr_ratio}) — minimum recommended is 1.5")
        if self.daily_pnl < -(self.daily_loss_limit_pct / 100 * self.capital):
            warnings.append("🚫 Daily loss limit reached — NO more trades today!")
        if self.trades_today >= 5:
            warnings.append("⚠️ 5+ trades today — overtrading risk, be selective")

        # ── Recommendation ──
        if rr_ratio >= 2.5 and actual_risk_pct <= self.max_risk_pct and len(warnings) == 0:
            rec = "✅ EXCELLENT SETUP — Favorable risk/reward with proper position size"
        elif rr_ratio >= 1.5 and actual_risk_pct <= self.max_risk_pct:
            rec = "✅ GOOD SETUP — Acceptable risk parameters"
        elif rr_ratio < 1.5:
            rec = "⚠️ POOR R:R — Skip or adjust targets"
        else:
            rec = "⚠️ REVIEW WARNINGS before trading"

        return TradeSetup(
            symbol=symbol,
            signal=signal,
            entry_price=entry,
            stop_loss=stop_loss,
            target1=t1,
            target2=t2,
            target3=t3,
            position_size=position_size,
            position_value=position_value,
            risk_amount=actual_risk,
            risk_pct=actual_risk_pct,
            reward_risk_ratio=rr_ratio,
            max_loss=actual_risk,
            recommendation=rec,
            warnings=warnings
        )

    def check_daily_limits(self) -> dict:
        """Check if daily limits allow more trading."""
        daily_loss_limit = self.capital * (self.daily_loss_limit_pct / 100)
        remaining = daily_loss_limit + self.daily_pnl
        return {
            "can_trade": self.daily_pnl > -daily_loss_limit,
            "daily_pnl": self.daily_pnl,
            "daily_loss_limit": -daily_loss_limit,
            "remaining_risk": max(0, remaining),
            "trades_today": self.trades_today
        }

    def update_pnl(self, pnl: float):
        """Update daily P&L tracker."""
        self.daily_pnl += pnl
        self.trades_today += 1

    def reset_daily(self):
        """Reset at start of new trading day."""
        self.daily_pnl = 0.0
        self.trades_today = 0
