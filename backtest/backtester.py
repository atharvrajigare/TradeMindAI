"""
TradeMind AI — Backtesting System
Tests trading strategies on historical data and reports performance metrics.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Trade:
    entry_date: str
    exit_date: str
    symbol: str
    direction: str              # LONG / SHORT
    entry_price: float
    exit_price: float
    stop_loss: float
    target: float
    pnl: float
    pnl_pct: float
    exit_reason: str            # TARGET / STOP / END_OF_DATA
    duration_bars: int


@dataclass
class BacktestResult:
    symbol: str
    timeframe: str
    strategy: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    calmar_ratio: float
    best_trade: float
    worst_trade: float
    trades: list[Trade]
    equity_curve: list[float]
    summary: str


class Backtester:
    """
    Event-driven backtester for TradeMind AI strategies.
    Supports custom strategy functions + built-in strategies.
    """

    def __init__(self, capital: float = 100000, commission_pct: float = 0.05, slippage_pct: float = 0.02):
        self.capital = capital
        self.commission = commission_pct / 100
        self.slippage = slippage_pct / 100

    # ─────────────────────────────────────────
    # MAIN BACKTEST RUNNER
    # ─────────────────────────────────────────

    def run(
        self,
        df: pd.DataFrame,
        symbol: str,
        strategy_name: str = "RSI_EMA_Strategy",
        timeframe: str = "1D"
    ) -> BacktestResult:
        """Run a backtest on historical OHLCV data."""
        df = self._compute_signals(df, strategy_name)
        trades, equity_curve = self._simulate_trades(df, symbol)
        return self._compute_metrics(trades, equity_curve, symbol, timeframe, strategy_name)

    # ─────────────────────────────────────────
    # SIGNAL GENERATION
    # ─────────────────────────────────────────

    def _compute_signals(self, df: pd.DataFrame, strategy: str) -> pd.DataFrame:
        df = df.copy()
        c = df["Close"]

        # ── Basic indicators ──
        df["ema9"] = c.ewm(span=9).mean()
        df["ema21"] = c.ewm(span=21).mean()
        df["ema50"] = c.ewm(span=50).mean()
        df["rsi"] = self._rsi(c)
        df["atr"] = (df["High"] - df["Low"]).rolling(14).mean()
        df["vol_ma"] = df["Volume"].rolling(20).mean()
        df["vol_surge"] = df["Volume"] > df["vol_ma"] * 1.3

        # MACD
        ema12 = c.ewm(span=12).mean()
        ema26 = c.ewm(span=26).mean()
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9).mean()

        if strategy == "RSI_EMA_Strategy":
            df = self._rsi_ema_signals(df)
        elif strategy == "MACD_Strategy":
            df = self._macd_signals(df)
        elif strategy == "Breakout_Strategy":
            df = self._breakout_signals(df)
        elif strategy == "SMC_Strategy":
            df = self._smc_signals(df)
        else:
            df = self._rsi_ema_signals(df)  # Default

        return df

    def _rsi_ema_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """RSI oversold + EMA crossover = BUY. RSI overbought + bearish EMA = SELL."""
        df["signal"] = 0
        df["stop_pct"] = 0.0

        for i in range(50, len(df)):
            rsi = df["rsi"].iloc[i]
            ema9 = df["ema9"].iloc[i]
            ema21 = df["ema21"].iloc[i]
            ema9_prev = df["ema9"].iloc[i-1]
            ema21_prev = df["ema21"].iloc[i-1]
            atr = df["atr"].iloc[i]
            price = df["Close"].iloc[i]
            vol_ok = df["vol_surge"].iloc[i]

            # BUY: RSI recovering from oversold + EMA bullish cross + volume
            if rsi < 45 and ema9 > ema21 and ema9_prev <= ema21_prev and vol_ok:
                df.at[df.index[i], "signal"] = 1
                df.at[df.index[i], "stop_pct"] = atr / price

            # SELL: RSI overbought + EMA bearish cross
            elif rsi > 65 and ema9 < ema21 and ema9_prev >= ema21_prev and vol_ok:
                df.at[df.index[i], "signal"] = -1
                df.at[df.index[i], "stop_pct"] = atr / price

        return df

    def _macd_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df["signal"] = 0
        df["stop_pct"] = 0.02

        for i in range(26, len(df)):
            macd = df["macd"].iloc[i]
            sig = df["macd_signal"].iloc[i]
            prev_macd = df["macd"].iloc[i-1]
            prev_sig = df["macd_signal"].iloc[i-1]
            atr = df["atr"].iloc[i]
            price = df["Close"].iloc[i]

            if macd > sig and prev_macd <= prev_sig and macd < 0:  # Bullish MACD cross below zero
                df.at[df.index[i], "signal"] = 1
                df.at[df.index[i], "stop_pct"] = atr / price
            elif macd < sig and prev_macd >= prev_sig and macd > 0:  # Bearish MACD cross above zero
                df.at[df.index[i], "signal"] = -1
                df.at[df.index[i], "stop_pct"] = atr / price

        return df

    def _breakout_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df["signal"] = 0
        df["stop_pct"] = 0.02
        lookback = 20

        for i in range(lookback + 1, len(df)):
            window = df.iloc[i-lookback:i]
            highest = window["High"].max()
            lowest = window["Low"].min()
            price = df["Close"].iloc[i]
            atr = df["atr"].iloc[i]
            vol = df["Volume"].iloc[i]
            vol_avg = df["vol_ma"].iloc[i]

            if price > highest * 0.999 and vol > vol_avg * 1.5:
                df.at[df.index[i], "signal"] = 1
                df.at[df.index[i], "stop_pct"] = atr / price
            elif price < lowest * 1.001 and vol > vol_avg * 1.5:
                df.at[df.index[i], "signal"] = -1
                df.at[df.index[i], "stop_pct"] = atr / price

        return df

    def _smc_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simplified SMC: enter at order block after BOS."""
        df["signal"] = 0
        df["stop_pct"] = 0.02

        for i in range(10, len(df)):
            closes = df["Close"].values
            atr = df["atr"].iloc[i]
            price = closes[i]

            # Simple BOS detection
            prev_high = max(df["High"].iloc[i-10:i])
            prev_low = min(df["Low"].iloc[i-10:i])

            if price > prev_high and closes[i] > closes[i-1]:
                df.at[df.index[i], "signal"] = 1
                df.at[df.index[i], "stop_pct"] = atr / price
            elif price < prev_low and closes[i] < closes[i-1]:
                df.at[df.index[i], "signal"] = -1
                df.at[df.index[i], "stop_pct"] = atr / price

        return df

    # ─────────────────────────────────────────
    # TRADE SIMULATION
    # ─────────────────────────────────────────

    def _simulate_trades(self, df: pd.DataFrame, symbol: str) -> tuple[list[Trade], list[float]]:
        trades = []
        equity = self.capital
        equity_curve = [equity]
        in_trade = False
        entry_price = 0.0
        stop_loss = 0.0
        target = 0.0
        direction = "LONG"
        entry_idx = 0

        for i in range(len(df)):
            row = df.iloc[i]
            price = row["Close"]
            high = row["High"]
            low = row["Low"]
            signal = row.get("signal", 0)
            stop_pct = row.get("stop_pct", 0.02)

            if not in_trade:
                if signal == 1:
                    entry_price = price * (1 + self.slippage)
                    stop_loss = entry_price * (1 - stop_pct * 1.5)
                    target = entry_price * (1 + stop_pct * 3)
                    direction = "LONG"
                    in_trade = True
                    entry_idx = i
                elif signal == -1:
                    entry_price = price * (1 - self.slippage)
                    stop_loss = entry_price * (1 + stop_pct * 1.5)
                    target = entry_price * (1 - stop_pct * 3)
                    direction = "SHORT"
                    in_trade = True
                    entry_idx = i
            else:
                exit_reason = None
                exit_price = price

                if direction == "LONG":
                    if low <= stop_loss:
                        exit_price = stop_loss
                        exit_reason = "STOP"
                    elif high >= target:
                        exit_price = target
                        exit_reason = "TARGET"
                    elif i - entry_idx >= 20:
                        exit_reason = "TIMEOUT"
                elif direction == "SHORT":
                    if high >= stop_loss:
                        exit_price = stop_loss
                        exit_reason = "STOP"
                    elif low <= target:
                        exit_price = target
                        exit_reason = "TARGET"
                    elif i - entry_idx >= 20:
                        exit_reason = "TIMEOUT"

                if exit_reason or i == len(df) - 1:
                    if exit_reason is None:
                        exit_reason = "END_OF_DATA"

                    if direction == "LONG":
                        pnl_pct = (exit_price - entry_price) / entry_price
                    else:
                        pnl_pct = (entry_price - exit_price) / entry_price

                    pnl_pct -= self.commission * 2  # Entry + exit commission
                    pnl = equity * 0.1 * pnl_pct   # 10% position size assumption

                    equity += pnl
                    equity_curve.append(equity)

                    trades.append(Trade(
                        entry_date=str(df.index[entry_idx])[:10],
                        exit_date=str(df.index[i])[:10],
                        symbol=symbol,
                        direction=direction,
                        entry_price=round(entry_price, 4),
                        exit_price=round(exit_price, 4),
                        stop_loss=round(stop_loss, 4),
                        target=round(target, 4),
                        pnl=round(pnl, 2),
                        pnl_pct=round(pnl_pct * 100, 2),
                        exit_reason=exit_reason,
                        duration_bars=i - entry_idx
                    ))
                    in_trade = False

        return trades, equity_curve

    # ─────────────────────────────────────────
    # METRICS
    # ─────────────────────────────────────────

    def _compute_metrics(self, trades, equity_curve, symbol, timeframe, strategy) -> BacktestResult:
        if not trades:
            return BacktestResult(
                symbol=symbol, timeframe=timeframe, strategy=strategy,
                total_trades=0, winning_trades=0, losing_trades=0,
                win_rate=0, avg_win=0, avg_loss=0, profit_factor=0,
                total_return_pct=0, max_drawdown_pct=0, sharpe_ratio=0,
                calmar_ratio=0, best_trade=0, worst_trade=0,
                trades=[], equity_curve=[self.capital],
                summary="No trades generated"
            )

        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        win_rate = len(wins) / len(trades) * 100
        avg_win = np.mean([t.pnl_pct for t in wins]) if wins else 0
        avg_loss = abs(np.mean([t.pnl_pct for t in losses])) if losses else 0
        profit_factor = (sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))) if losses else 99

        # Returns series
        returns = [t.pnl_pct / 100 for t in trades]
        total_return = (equity_curve[-1] - self.capital) / self.capital * 100

        # Max drawdown
        peak = self.capital
        max_dd = 0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # Sharpe (annualized, assumes daily trades)
        if len(returns) > 1:
            sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(252)
        else:
            sharpe = 0

        calmar = total_return / max_dd if max_dd > 0 else 0

        summary = (
            f"Backtest: {strategy} on {symbol} ({timeframe}) | "
            f"{len(trades)} trades | Win rate: {win_rate:.1f}% | "
            f"Return: {total_return:+.1f}% | Max DD: {max_dd:.1f}% | "
            f"Sharpe: {sharpe:.2f} | Profit Factor: {profit_factor:.2f}"
        )

        return BacktestResult(
            symbol=symbol, timeframe=timeframe, strategy=strategy,
            total_trades=len(trades), winning_trades=len(wins), losing_trades=len(losses),
            win_rate=round(win_rate, 1), avg_win=round(avg_win, 2), avg_loss=round(avg_loss, 2),
            profit_factor=round(profit_factor, 2), total_return_pct=round(total_return, 2),
            max_drawdown_pct=round(max_dd, 2), sharpe_ratio=round(sharpe, 2),
            calmar_ratio=round(calmar, 2),
            best_trade=round(max((t.pnl_pct for t in trades), default=0), 2),
            worst_trade=round(min((t.pnl_pct for t in trades), default=0), 2),
            trades=trades, equity_curve=equity_curve, summary=summary
        )

    def _rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(com=period-1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period-1, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        return 100 - (100 / (1 + rs))
