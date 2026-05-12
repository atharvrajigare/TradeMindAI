"""
TradeMind AI — Voice Assistant
Voice commands: "Analyze RELIANCE", "Show bullish stocks", "Predict BTC"
Speaks predictions and reasons out loud.
"""

import os
import threading
from typing import Optional, Callable


class VoiceAssistant:
    """
    Voice I/O assistant for TradeMind AI.
    Requires: pyttsx3 (TTS), SpeechRecognition + pyaudio (STT)
    Falls back gracefully if libraries not installed.
    """

    def __init__(self, on_command: Optional[Callable] = None):
        self.on_command = on_command
        self.tts_engine = self._init_tts()
        self.recognizer = self._init_stt()
        self.listening = False

    def _init_tts(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.setProperty("volume", 1.0)
            # Try to set a clear voice
            voices = engine.getProperty("voices")
            for v in voices:
                if "english" in v.name.lower() or "en" in v.id.lower():
                    engine.setProperty("voice", v.id)
                    break
            return engine
        except Exception:
            return None

    def _init_stt(self):
        try:
            import speech_recognition as sr
            return sr.Recognizer()
        except Exception:
            return None

    # ─────────────────────────────────────────
    # SPEAK
    # ─────────────────────────────────────────

    def speak(self, text: str, blocking: bool = False):
        """Convert text to speech."""
        print(f"[TradeMind AI Voice]: {text}")

        if self.tts_engine is None:
            return

        if blocking:
            self._speak_sync(text)
        else:
            thread = threading.Thread(target=self._speak_sync, args=(text,), daemon=True)
            thread.start()

    def _speak_sync(self, text: str):
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"[Voice TTS Error]: {e}")

    def speak_prediction(self, prediction):
        """Speak a prediction result."""
        text = (
            f"Analysis for {prediction.symbol}. "
            f"Signal: {prediction.signal}. "
            f"Predicted direction: {prediction.direction}. "
            f"Probability up: {prediction.up_probability} percent. "
            f"Confidence: {prediction.confidence}. "
        )
        if prediction.reasons:
            text += f"Key reason: {prediction.reasons[0].replace('✅', '').replace('🔴', '').replace('⚠️', '').strip()}."

        self.speak(text)

    def speak_alert(self, symbol: str, signal: str, price: float):
        """Speak a simple trading alert."""
        text = f"Alert! {symbol} showing {signal} signal at price {price}."
        self.speak(text)

    # ─────────────────────────────────────────
    # LISTEN
    # ─────────────────────────────────────────

    def listen_once(self, timeout: int = 5) -> Optional[str]:
        """Listen for a single voice command."""
        if self.recognizer is None:
            return None

        try:
            import speech_recognition as sr
            with sr.Microphone() as source:
                print("[Voice] Listening...")
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=8)

            text = self.recognizer.recognize_google(audio)
            print(f"[Voice Command]: {text}")
            return text.lower()

        except Exception as e:
            print(f"[Voice STT Error]: {e}")
            return None

    def start_continuous_listening(self):
        """Start background listening loop."""
        self.listening = True
        thread = threading.Thread(target=self._listen_loop, daemon=True)
        thread.start()
        self.speak("TradeMind AI voice assistant activated. Listening for commands.")

    def stop_listening(self):
        """Stop background listening."""
        self.listening = False
        self.speak("Voice assistant deactivated.")

    def _listen_loop(self):
        """Continuous listening loop."""
        while self.listening:
            command = self.listen_once(timeout=10)
            if command and self.on_command:
                self.on_command(command)

    # ─────────────────────────────────────────
    # COMMAND PARSER
    # ─────────────────────────────────────────

    def parse_command(self, text: str) -> dict:
        """
        Parse voice command into structured action.
        Returns: {"action": str, "symbol": str, "params": dict}
        """
        text = text.lower().strip()

        # Keywords
        ANALYZE_WORDS = ["analyze", "analysis", "check", "analyse"]
        PREDICT_WORDS = ["predict", "prediction", "forecast"]
        BULLISH_WORDS = ["bullish stocks", "top gainers", "buy signals"]
        BEARISH_WORDS = ["bearish stocks", "top losers", "sell signals"]
        NEWS_WORDS = ["news", "headlines", "sentiment"]
        BACKTEST_WORDS = ["backtest", "back test", "test strategy"]
        WHALE_WORDS = ["whale", "whales", "institutional"]
        OPTIONS_WORDS = ["options", "options chain", "option chain"]
        SCANNER_WORDS = ["scan", "scanner", "screener"]
        HELP_WORDS = ["help", "what can you do", "commands"]

        for kw in ANALYZE_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text)
                return {"action": "analyze", "symbol": symbol}

        for kw in PREDICT_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text)
                return {"action": "predict", "symbol": symbol}

        for kw in NEWS_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text) or "market"
                return {"action": "news", "symbol": symbol}

        for kw in WHALE_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text)
                return {"action": "whale", "symbol": symbol}

        for kw in OPTIONS_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text)
                return {"action": "options", "symbol": symbol}

        for kw in BULLISH_WORDS:
            if kw in text:
                return {"action": "scanner", "symbol": None, "params": {"filter": "bullish"}}

        for kw in BEARISH_WORDS:
            if kw in text:
                return {"action": "scanner", "symbol": None, "params": {"filter": "bearish"}}

        for kw in SCANNER_WORDS:
            if kw in text:
                return {"action": "scanner", "symbol": None}

        for kw in BACKTEST_WORDS:
            if kw in text:
                symbol = self._extract_symbol(text)
                return {"action": "backtest", "symbol": symbol}

        for kw in HELP_WORDS:
            if kw in text:
                return {"action": "help", "symbol": None}

        return {"action": "unknown", "symbol": None}

    def _extract_symbol(self, text: str) -> Optional[str]:
        """Extract stock/crypto symbol from voice command."""
        words = text.upper().split()

        # Common stocks
        nse_stocks = [
            "RELIANCE", "TCS", "INFY", "HDFC", "ICICI", "WIPRO",
            "BAJAJ", "TITAN", "ITC", "MARUTI", "TATA"
        ]

        # Crypto
        cryptos = ["BTC", "BITCOIN", "ETH", "ETHEREUM", "SOL", "SOLANA",
                   "BNB", "ADA", "CARDANO", "XRP", "RIPPLE", "DOGE", "DOGECOIN"]

        for w in words:
            if w in nse_stocks or w in cryptos:
                # Normalize
                if w == "BITCOIN": return "BTC"
                if w == "ETHEREUM": return "ETH"
                if w == "SOLANA": return "SOL"
                if w == "DOGECOIN": return "DOGE"
                return w

        # Try to find any all-caps word 2-6 chars
        for w in words:
            if 2 <= len(w) <= 6 and w.isupper():
                return w

        return None

    def get_help_text(self) -> str:
        return """
Voice Commands Available:
• "Analyze RELIANCE" — Full analysis
• "Predict BTC" — AI prediction
• "Show bullish stocks" — NSE scanner
• "Show bearish stocks" — NSE scanner  
• "News for INFY" — News sentiment
• "Whale activity for TCS" — Whale tracker
• "Options chain for BANKNIFTY" — Options analysis
• "Backtest RELIANCE" — Run backtest
• "Help" — Show this list
        """.strip()
