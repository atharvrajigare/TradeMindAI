"""
TradeMind AI — Auto-Trading Module
Paper trading (default) + Live trading via broker APIs.
Supports: Zerodha Kite, Angel One, Binance, Bybit
⚠️ PAPER TRADING MODE IS DEFAULT — set PAPER_TRADING=false to go live.
"""

import os
import uuid
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Order:
    order_id: str
    symbol: str
    side: str               # BUY / SELL
    order_type: str         # MARKET / LIMIT
    quantity: int
    price: float
    stop_loss: float
    target: float
    status: str             # PENDING / FILLED / CANCELLED / REJECTED
    filled_price: float
    pnl: float
    timestamp: str
    is_paper: bool
    broker: str


class AutoTrader:
    """
    Auto-trading system with paper/live modes.
    ALWAYS uses paper trading unless explicitly set to live.
    
    ⚠️ WARNING: Live trading involves real money.
    ⚠️ Test thoroughly in paper mode before going live.
    """

    def __init__(self):
        self.paper_mode = os.getenv("PAPER_TRADING", "true").lower() == "true"
        self.broker = os.getenv("BROKER", "paper").lower()
        self.orders: list[Order] = []
        self.positions: dict = {}
        self.pnl_tracker = {"realized": 0.0, "unrealized": 0.0}

        self._kite = None
        self._angel = None
        self._binance = None
        self._bybit = None

        if not self.paper_mode:
            self._init_broker()

    def _init_broker(self):
        """Initialize broker API connections."""
        if self.broker == "zerodha":
            self._init_zerodha()
        elif self.broker == "angel":
            self._init_angel()
        elif self.broker == "binance":
            self._init_binance()
        elif self.broker == "bybit":
            self._init_bybit()

    # ─────────────────────────────────────────
    # BROKER INITIALIZATION
    # ─────────────────────────────────────────

    def _init_zerodha(self):
        try:
            from kiteconnect import KiteConnect
            self._kite = KiteConnect(api_key=os.getenv("ZERODHA_API_KEY"))
            self._kite.set_access_token(os.getenv("ZERODHA_ACCESS_TOKEN"))
            print("✅ Zerodha Kite connected")
        except Exception as e:
            print(f"[Zerodha] Connection failed: {e}")

    def _init_angel(self):
        try:
            from SmartApi import SmartConnect
            self._angel = SmartConnect(api_key=os.getenv("ANGEL_API_KEY"))
            data = self._angel.generateSession(
                os.getenv("ANGEL_CLIENT_ID"),
                os.getenv("ANGEL_PASSWORD"),
                os.getenv("ANGEL_TOTP_TOKEN")
            )
            print("✅ Angel One connected")
        except Exception as e:
            print(f"[Angel One] Connection failed: {e}")

    def _init_binance(self):
        try:
            import ccxt
            self._binance = ccxt.binance({
                "apiKey": os.getenv("BINANCE_API_KEY"),
                "secret": os.getenv("BINANCE_SECRET"),
                "options": {"defaultType": "spot"}
            })
            print("✅ Binance connected")
        except Exception as e:
            print(f"[Binance] Connection failed: {e}")

    def _init_bybit(self):
        try:
            import ccxt
            self._bybit = ccxt.bybit({
                "apiKey": os.getenv("BYBIT_API_KEY"),
                "secret": os.getenv("BYBIT_SECRET")
            })
            print("✅ Bybit connected")
        except Exception as e:
            print(f"[Bybit] Connection failed: {e}")

    # ─────────────────────────────────────────
    # PLACE ORDER
    # ─────────────────────────────────────────

    def place_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        price: float,
        stop_loss: float,
        target: float,
        order_type: str = "MARKET"
    ) -> Order:
        """
        Place an order. Routes to paper or live based on configuration.
        """
        order_id = str(uuid.uuid4())[:8].upper()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if self.paper_mode:
            order = self._paper_order(
                order_id, symbol, side, order_type, quantity,
                price, stop_loss, target, timestamp
            )
        else:
            order = self._live_order(
                order_id, symbol, side, order_type, quantity,
                price, stop_loss, target, timestamp
            )

        self.orders.append(order)
        if order.status == "FILLED":
            self._track_position(order)

        return order

    # ─────────────────────────────────────────
    # PAPER TRADING
    # ─────────────────────────────────────────

    def _paper_order(
        self, order_id, symbol, side, order_type,
        quantity, price, stop_loss, target, timestamp
    ) -> Order:
        """Simulate order fill at current price."""
        print(f"\n[📝 PAPER TRADE] {side} {quantity}x {symbol} @ {price}")
        print(f"  SL: {stop_loss} | Target: {target}")

        return Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_loss=stop_loss,
            target=target,
            status="FILLED",
            filled_price=price,
            pnl=0.0,
            timestamp=timestamp,
            is_paper=True,
            broker="PAPER"
        )

    # ─────────────────────────────────────────
    # LIVE TRADING
    # ─────────────────────────────────────────

    def _live_order(
        self, order_id, symbol, side, order_type,
        quantity, price, stop_loss, target, timestamp
    ) -> Order:
        """Place real order on configured broker."""
        print(f"\n[🔴 LIVE TRADE] {side} {quantity}x {symbol} @ {price}")
        filled_price = price
        status = "PENDING"

        try:
            if self.broker == "zerodha" and self._kite:
                txn = "BUY" if side == "BUY" else "SELL"
                resp = self._kite.place_order(
                    tradingsymbol=symbol,
                    exchange="NSE",
                    transaction_type=txn,
                    quantity=quantity,
                    order_type="MARKET" if order_type == "MARKET" else "LIMIT",
                    product="CNC",
                    price=price if order_type == "LIMIT" else None
                )
                status = "FILLED"
                filled_price = price

            elif self.broker == "binance" and self._binance:
                resp = self._binance.create_order(
                    symbol=symbol,
                    type="MARKET",
                    side=side,
                    amount=quantity
                )
                filled_price = float(resp.get("price", price))
                status = "FILLED"

            elif self.broker == "bybit" and self._bybit:
                resp = self._bybit.create_order(
                    symbol=symbol,
                    type="market",
                    side=side.lower(),
                    amount=quantity
                )
                status = "FILLED"

        except Exception as e:
            print(f"[LIVE ORDER ERROR] {e}")
            status = "REJECTED"

        return Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            stop_loss=stop_loss,
            target=target,
            status=status,
            filled_price=filled_price,
            pnl=0.0,
            timestamp=timestamp,
            is_paper=False,
            broker=self.broker.upper()
        )

    # ─────────────────────────────────────────
    # POSITION MANAGEMENT
    # ─────────────────────────────────────────

    def _track_position(self, order: Order):
        """Track open positions."""
        if order.symbol not in self.positions:
            self.positions[order.symbol] = {
                "side": order.side,
                "quantity": order.quantity,
                "entry_price": order.filled_price,
                "stop_loss": order.stop_loss,
                "target": order.target,
                "pnl": 0.0
            }
        else:
            # Position already exists — could be adding or closing
            existing = self.positions[order.symbol]
            if existing["side"] != order.side:
                # Closing position
                if existing["side"] == "BUY":
                    pnl = (order.filled_price - existing["entry_price"]) * min(existing["quantity"], order.quantity)
                else:
                    pnl = (existing["entry_price"] - order.filled_price) * min(existing["quantity"], order.quantity)
                self.pnl_tracker["realized"] += pnl
                del self.positions[order.symbol]

    def update_positions(self, current_prices: dict):
        """Update unrealized P&L for all open positions."""
        unrealized = 0.0
        exits = []

        for symbol, pos in list(self.positions.items()):
            price = current_prices.get(symbol)
            if price is None:
                continue

            if pos["side"] == "BUY":
                pnl = (price - pos["entry_price"]) * pos["quantity"]
                # Check SL/Target
                if price <= pos["stop_loss"]:
                    exits.append((symbol, "STOP_LOSS", price))
                elif price >= pos["target"]:
                    exits.append((symbol, "TARGET_HIT", price))
            else:
                pnl = (pos["entry_price"] - price) * pos["quantity"]
                if price >= pos["stop_loss"]:
                    exits.append((symbol, "STOP_LOSS", price))
                elif price <= pos["target"]:
                    exits.append((symbol, "TARGET_HIT", price))

            pos["pnl"] = round(pnl, 2)
            unrealized += pnl

        self.pnl_tracker["unrealized"] = round(unrealized, 2)

        # Auto-exit triggered positions
        for symbol, reason, price in exits:
            print(f"[AUTO-EXIT] {symbol} @ {price} — {reason}")
            if symbol in self.positions:
                pos = self.positions[symbol]
                exit_side = "SELL" if pos["side"] == "BUY" else "BUY"
                self.place_order(
                    symbol=symbol, side=exit_side,
                    quantity=pos["quantity"], price=price,
                    stop_loss=0, target=0
                )

    def get_portfolio_summary(self) -> dict:
        return {
            "mode": "PAPER" if self.paper_mode else f"LIVE ({self.broker.upper()})",
            "open_positions": len(self.positions),
            "realized_pnl": round(self.pnl_tracker["realized"], 2),
            "unrealized_pnl": round(self.pnl_tracker["unrealized"], 2),
            "total_trades": len(self.orders),
            "positions": self.positions
        }

    def cancel_all_orders(self):
        """Cancel all pending orders (paper or live)."""
        for order in self.orders:
            if order.status == "PENDING":
                order.status = "CANCELLED"
        print("[AutoTrader] All pending orders cancelled.")
