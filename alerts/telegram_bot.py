"""
TradeMind AI — Telegram Alert System
Sends trading alerts, predictions, whale activity, and breakout signals.
"""

import os
import requests
from datetime import datetime
from dataclasses import dataclass
from typing import Optional


class TelegramAlerter:
    """
    Sends formatted trading alerts via Telegram Bot API.
    Configure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env
    """

    def __init__(self):
        self.token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
        self.base_url = f"https://api.telegram.org/bot{self.token}"
        self.enabled = bool(self.token and self.chat_id)

    def send(self, message: str, parse_mode: str = "HTML") -> bool:
        """Send a message to configured Telegram chat."""
        if not self.enabled:
            print(f"[TELEGRAM DISABLED] {message[:100]}...")
            return False

        try:
            resp = requests.post(
                f"{self.base_url}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": message,
                    "parse_mode": parse_mode
                },
                timeout=10
            )
            return resp.status_code == 200
        except Exception as e:
            print(f"[TELEGRAM ERROR] {e}")
            return False

    # ─────────────────────────────────────────
    # FORMATTED ALERT TEMPLATES
    # ─────────────────────────────────────────

    def send_prediction_alert(self, prediction, candle_analysis=None, price: float = 0.0):
        """Send a full prediction alert with reasons."""
        signal_icon = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}.get(prediction.signal, "⚪")
        dir_icon = {"UP": "📈", "DOWN": "📉", "SIDEWAYS": "➡️"}.get(prediction.direction, "➡️")

        lines = [
            f"{'='*35}",
            f"🤖 <b>TradeMind AI Alert</b>",
            f"{'='*35}",
            f"📊 <b>Symbol:</b> {prediction.symbol}",
            f"⏰ <b>Time:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"💰 <b>Price:</b> {price}",
            f"",
            f"{signal_icon} <b>Signal: {prediction.signal}</b>",
            f"{dir_icon} <b>Direction: {prediction.direction}</b>",
            f"",
            f"📊 <b>Probabilities:</b>",
            f"  • UP: {prediction.up_probability}%",
            f"  • DOWN: {prediction.down_probability}%",
            f"  • Confidence: <b>{prediction.confidence}</b>",
            f"",
            f"💡 <b>Reasons:</b>",
        ]
        for r in prediction.reasons[:5]:
            lines.append(f"  {r}")

        lines.extend([
            f"",
            f"⚠️ <i>{prediction.risk_warning}</i>",
            f"{'='*35}"
        ])

        self.send("\n".join(lines))

    def send_breakout_alert(self, symbol: str, price: float, breakout_type: str, volume_ratio: float):
        """Send breakout alert."""
        icon = "🚀" if "BULL" in breakout_type.upper() else "💥"
        msg = (
            f"{icon} <b>BREAKOUT ALERT</b>\n"
            f"{'='*30}\n"
            f"📊 Symbol: <b>{symbol}</b>\n"
            f"💰 Price: <b>{price}</b>\n"
            f"📈 Type: <b>{breakout_type}</b>\n"
            f"📊 Volume: <b>{volume_ratio:.1f}x average</b>\n"
            f"⏰ {datetime.now().strftime('%H:%M:%S')}\n"
            f"{'='*30}\n"
            f"⚠️ <i>Confirm with your own analysis before trading.</i>"
        )
        self.send(msg)

    def send_whale_alert(self, symbol: str, whale_analysis):
        """Send whale activity alert."""
        verdict_icons = {
            "ACCUMULATING": "🐋 WHALE ACCUMULATION",
            "DISTRIBUTING": "🐳 WHALE DISTRIBUTION",
            "NEUTRAL": "⚪ WHALE NEUTRAL"
        }
        icon_text = verdict_icons.get(whale_analysis.verdict, "🐳 WHALE ACTIVITY")

        lines = [
            f"{'='*35}",
            f"{icon_text}",
            f"{'='*35}",
            f"📊 Symbol: <b>{symbol}</b>",
            f"🔍 Verdict: <b>{whale_analysis.verdict}</b>",
            f"📊 Confidence: <b>{whale_analysis.confidence}</b>",
            f"",
            f"🔎 <b>Evidence:</b>",
        ]
        for e in whale_analysis.explanation[:4]:
            lines.append(f"  {e}")

        lines.append(f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        self.send("\n".join(lines))

    def send_news_alert(self, symbol: str, sentiment_result):
        """Send news sentiment alert."""
        icons = {"BULLISH": "📰🟢", "BEARISH": "📰🔴", "NEUTRAL": "📰⚪"}
        icon = icons.get(sentiment_result.sentiment, "📰")

        lines = [
            f"{icon} <b>NEWS SENTIMENT ALERT</b>",
            f"{'='*30}",
            f"📊 Symbol: <b>{symbol}</b>",
            f"😊 Sentiment: <b>{sentiment_result.sentiment}</b>",
            f"📊 Score: <b>{sentiment_result.score:+.3f}</b>",
            f"",
            f"📌 <b>Top Headline:</b>",
            f"<i>{sentiment_result.top_headline[:200]}</i>",
            f"",
            f"📊 <b>Summary:</b> {sentiment_result.summary}",
            f"⏰ {datetime.now().strftime('%H:%M')}"
        ]
        self.send("\n".join(lines))

    def send_options_alert(self, symbol: str, options_data: dict):
        """Send options chain alert."""
        bias = options_data.get("bias", "NEUTRAL")
        icon = "🟢" if bias == "BULLISH" else ("🔴" if bias == "BEARISH" else "⚪")

        lines = [
            f"📊 <b>OPTIONS CHAIN ALERT</b>",
            f"{'='*30}",
            f"📊 Symbol: <b>{symbol}</b>",
            f"📅 Expiry: {options_data.get('expiry', 'N/A')}",
            f"",
            f"{icon} <b>Bias: {bias}</b>",
            f"📊 PCR: <b>{options_data.get('pcr', 'N/A')}</b>",
            f"🎯 Max Pain: <b>{options_data.get('max_pain', 'N/A')}</b>",
            f"📈 Avg IV: <b>{options_data.get('avg_iv', 'N/A')}%</b>",
        ]

        top_calls = options_data.get("top_call_strikes", [])[:2]
        if top_calls:
            lines.append(f"\n🔴 <b>Top Call OI Strikes (Resistance):</b>")
            for c in top_calls:
                lines.append(f"  • {c['strike']} — OI: {c['openInterest']:,}")

        top_puts = options_data.get("top_put_strikes", [])[:2]
        if top_puts:
            lines.append(f"\n🟢 <b>Top Put OI Strikes (Support):</b>")
            for p in top_puts:
                lines.append(f"  • {p['strike']} — OI: {p['openInterest']:,}")

        self.send("\n".join(lines))

    def send_risk_alert(self, message: str):
        """Send risk/danger alert."""
        msg = f"🚨 <b>RISK ALERT</b>\n{'='*25}\n{message}\n⏰ {datetime.now().strftime('%H:%M:%S')}"
        self.send(msg)

    def test_connection(self) -> bool:
        """Test if Telegram bot is working."""
        msg = (
            "✅ <b>TradeMind AI Connected!</b>\n"
            f"🤖 Bot is active and monitoring markets.\n"
            f"⏰ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.send(msg)
