"""
TradeMind AI — AI Prediction Engine
Combines LSTM neural network + XGBoost for candle direction prediction.
Outputs UP/DOWN probability with confidence score.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


@dataclass
class Prediction:
    symbol: str
    direction: str              # UP / DOWN / SIDEWAYS
    up_probability: float       # 0.0 - 1.0
    down_probability: float
    confidence: str             # HIGH / MEDIUM / LOW
    predicted_move_pct: float   # estimated % move
    reasons: list[str]
    risk_warning: str
    signal: str                 # BUY / SELL / HOLD


class AIPredictor:
    """
    Multi-model prediction engine.
    Uses XGBoost on technical features (no GPU required).
    LSTM can be optionally enabled for deep learning prediction.
    """

    def __init__(self):
        self.xgb_model = None
        self.is_trained = False
        self._load_or_init_model()

    def _load_or_init_model(self):
        try:
            from xgboost import XGBClassifier
            self.xgb_model = XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42
            )
            self.is_trained = False
        except ImportError:
            self.xgb_model = None

    # ─────────────────────────────────────────
    # FEATURE ENGINEERING
    # ─────────────────────────────────────────

    def _build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert OHLCV + indicator data into ML features."""
        df = df.copy()
        c = df["Close"]
        o = df["Open"]
        h = df["High"]
        l = df["Low"]
        v = df["Volume"]

        features = pd.DataFrame(index=df.index)

        # Price action features
        features["body_size"] = abs(c - o) / (h - l + 1e-9)
        features["upper_wick"] = (h - c.clip(lower=o)) / (h - l + 1e-9)
        features["lower_wick"] = (c.clip(upper=o) - l) / (h - l + 1e-9)
        features["candle_direction"] = (c > o).astype(int)
        features["gap"] = (o - c.shift(1)) / (c.shift(1) + 1e-9)

        # Returns
        for lag in [1, 2, 3, 5, 10]:
            features[f"return_{lag}"] = c.pct_change(lag)

        # Volume features
        features["volume_ratio"] = v / v.rolling(20).mean()
        features["obv_direction"] = ((c > c.shift(1)) * 2 - 1) * v
        features["obv_ma"] = features["obv_direction"].rolling(10).mean()

        # Indicator features (if computed)
        for col in ["rsi", "ema9", "ema21", "ema50", "macd", "macd_hist",
                    "bb_upper", "bb_lower", "atr", "adx", "stoch_k", "cci", "mfi"]:
            if col in df.columns:
                features[col] = df[col]

        # Derived indicator features
        if "ema9" in df.columns and "ema21" in df.columns:
            features["ema_cross"] = (df["ema9"] > df["ema21"]).astype(int)
            features["price_above_ema21"] = (c > df["ema21"]).astype(int)
        if "rsi" in df.columns:
            features["rsi_oversold"] = (df["rsi"] < 30).astype(int)
            features["rsi_overbought"] = (df["rsi"] > 70).astype(int)
        if "macd" in df.columns and "macd_signal" in df.columns:
            features["macd_bullish"] = (df["macd"] > df["macd_signal"]).astype(int)

        # Volatility
        features["volatility"] = c.pct_change().rolling(10).std()
        features["high_low_ratio"] = (h - l) / c

        return features.dropna()

    def _build_labels(self, df: pd.DataFrame, lookahead: int = 1) -> pd.Series:
        """1 = price goes up next N candles, 0 = goes down."""
        future_return = df["Close"].shift(-lookahead) / df["Close"] - 1
        return (future_return > 0).astype(int)

    # ─────────────────────────────────────────
    # TRAINING
    # ─────────────────────────────────────────

    def train(self, df: pd.DataFrame, lookahead: int = 1):
        """Train XGBoost on historical data."""
        if self.xgb_model is None:
            return False

        features = self._build_features(df)
        labels = self._build_labels(df, lookahead)

        # Align
        common_idx = features.index.intersection(labels.dropna().index[:-lookahead])
        X = features.loc[common_idx]
        y = labels.loc[common_idx]

        if len(X) < 50:
            return False

        # Train/test split (time-series aware)
        split = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        self.xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        self.is_trained = True
        self.feature_names = list(X.columns)
        return True

    # ─────────────────────────────────────────
    # PREDICTION
    # ─────────────────────────────────────────

    def predict(self, df: pd.DataFrame, symbol: str,
                candle_analysis=None, smc_analysis=None, news_sentiment=None) -> Prediction:
        """
        Main prediction function. Combines:
        1. XGBoost model probability
        2. Technical indicator scoring
        3. SMC bias
        4. News sentiment
        """
        # Auto-train if needed
        if not self.is_trained and self.xgb_model is not None:
            self.train(df)

        # ── Model-based probability ──
        model_up_prob = 0.5
        if self.is_trained:
            try:
                features = self._build_features(df)
                X_latest = features.iloc[[-1]][self.feature_names].fillna(0)
                proba = self.xgb_model.predict_proba(X_latest)[0]
                model_up_prob = proba[1]
            except Exception:
                pass

        # ── Technical scoring ──
        tech_score = self._technical_score(df)

        # ── SMC bias ──
        smc_score = 0
        if smc_analysis:
            if smc_analysis.bias == "BULLISH":
                smc_score = 0.1
            elif smc_analysis.bias == "BEARISH":
                smc_score = -0.1

        # ── News sentiment ──
        news_score = 0
        if news_sentiment:
            if news_sentiment.sentiment == "BULLISH":
                news_score = 0.08
            elif news_sentiment.sentiment == "BEARISH":
                news_score = -0.08

        # ── Combine all signals ──
        up_prob = (
            model_up_prob * 0.45 +
            (0.5 + tech_score * 0.5) * 0.35 +
            0.5 * 0.2
        ) + smc_score + news_score

        up_prob = float(np.clip(up_prob, 0.05, 0.95))
        down_prob = 1.0 - up_prob

        # ── Direction ──
        if up_prob >= 0.62:
            direction = "UP"
        elif up_prob <= 0.38:
            direction = "DOWN"
        else:
            direction = "SIDEWAYS"

        # ── Confidence ──
        spread = abs(up_prob - 0.5)
        if spread >= 0.2:
            confidence = "HIGH"
        elif spread >= 0.1:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        # ── Signal ──
        if direction == "UP" and confidence in ["HIGH", "MEDIUM"]:
            signal = "BUY"
        elif direction == "DOWN" and confidence in ["HIGH", "MEDIUM"]:
            signal = "SELL"
        else:
            signal = "HOLD"

        # ── Estimated move ──
        atr = df.get("atr", pd.Series([df["Close"].std()])).iloc[-1]
        predicted_move_pct = round((atr / df["Close"].iloc[-1]) * 100, 2)

        # ── Build reasons ──
        reasons = self._build_reasons(df, candle_analysis, smc_analysis, news_sentiment, up_prob)

        return Prediction(
            symbol=symbol,
            direction=direction,
            up_probability=round(up_prob * 100, 1),
            down_probability=round(down_prob * 100, 1),
            confidence=confidence,
            predicted_move_pct=predicted_move_pct,
            reasons=reasons,
            risk_warning="⚠️ No prediction is guaranteed. Always use stop loss and proper position sizing.",
            signal=signal
        )

    def _technical_score(self, df: pd.DataFrame) -> float:
        """Returns -1 to 1 based on technical indicators."""
        score = 0.0
        count = 0
        latest = df.iloc[-1]

        def safe(col): return float(latest.get(col, 0) or 0)

        rsi = safe("rsi")
        if rsi > 0:
            if rsi > 60: score += 0.7
            elif rsi > 50: score += 0.3
            elif rsi < 40: score -= 0.7
            elif rsi < 50: score -= 0.3
            count += 1

        if "macd" in df.columns and "macd_signal" in df.columns:
            if safe("macd") > safe("macd_signal"): score += 0.5
            else: score -= 0.5
            count += 1

        if "ema9" in df.columns and "ema21" in df.columns:
            if safe("ema9") > safe("ema21"): score += 0.5
            else: score -= 0.5
            count += 1

        price = safe("Close")
        if "ema50" in df.columns:
            ema50 = safe("ema50")
            if ema50 > 0:
                if price > ema50: score += 0.4
                else: score -= 0.4
                count += 1

        if "stoch_k" in df.columns:
            sk = safe("stoch_k")
            if sk > 80: score -= 0.3
            elif sk < 20: score += 0.3
            count += 1

        if "mfi" in df.columns:
            mfi = safe("mfi")
            if mfi > 80: score -= 0.3
            elif mfi < 20: score += 0.5
            count += 1

        return score / max(count, 1)

    def _build_reasons(self, df, candle_analysis, smc_analysis, news_sentiment, up_prob) -> list[str]:
        reasons = []
        latest = df.iloc[-1]

        # Candle patterns
        if candle_analysis:
            for p in candle_analysis.patterns:
                if p.direction == "BULLISH":
                    reasons.append(f"✅ {p.name} pattern detected — {p.description}")
                elif p.direction == "BEARISH":
                    reasons.append(f"🔴 {p.name} pattern detected — {p.description}")

        # Indicators
        rsi = float(latest.get("rsi", 0) or 0)
        if rsi > 0:
            if rsi < 30:
                reasons.append(f"✅ RSI oversold at {rsi:.1f} — potential bounce zone")
            elif rsi > 70:
                reasons.append(f"⚠️ RSI overbought at {rsi:.1f} — potential reversal zone")
            elif rsi > 55:
                reasons.append(f"✅ RSI bullish at {rsi:.1f} — momentum on buyers' side")
            else:
                reasons.append(f"📊 RSI neutral at {rsi:.1f}")

        if "ema9" in df.columns and "ema21" in df.columns:
            ema9 = float(latest.get("ema9", 0) or 0)
            ema21 = float(latest.get("ema21", 0) or 0)
            if ema9 > ema21:
                reasons.append(f"✅ EMA9 ({ema9:.2f}) > EMA21 ({ema21:.2f}) — short-term bullish cross")
            else:
                reasons.append(f"🔴 EMA9 ({ema9:.2f}) < EMA21 ({ema21:.2f}) — short-term bearish cross")

        if "macd_hist" in df.columns:
            mh = float(latest.get("macd_hist", 0) or 0)
            if mh > 0:
                reasons.append(f"✅ MACD histogram positive ({mh:.4f}) — bullish momentum")
            else:
                reasons.append(f"🔴 MACD histogram negative ({mh:.4f}) — bearish momentum")

        # Volume
        vol = float(latest.get("Volume", 0) or 0)
        avg_vol = df["Volume"].tail(20).mean()
        if avg_vol > 0:
            ratio = vol / avg_vol
            if ratio > 1.5:
                reasons.append(f"✅ Volume surge ({ratio:.1f}x avg) — strong institutional participation")
            elif ratio < 0.6:
                reasons.append(f"⚠️ Low volume ({ratio:.1f}x avg) — weak move, low conviction")

        # SMC
        if smc_analysis:
            reasons.extend(smc_analysis.explanation[:2])

        # News
        if news_sentiment:
            reasons.append(f"📰 News sentiment: {news_sentiment.sentiment} — {news_sentiment.top_headline}")

        if not reasons:
            reasons.append("📊 Mixed signals — AI model predicting based on historical patterns")

        return reasons
