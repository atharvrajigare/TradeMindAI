"""
TradeMind AI — News Sentiment Analyzer
Fetches financial news and classifies as Bullish / Bearish / Neutral.
Uses keyword-based fallback + optional FinBERT for advanced NLP.
"""

import re
import os
from dataclasses import dataclass
from typing import Optional
import requests
from datetime import datetime, timedelta


@dataclass
class ArticleSentiment:
    headline: str
    source: str
    sentiment: str          # BULLISH / BEARISH / NEUTRAL
    score: float            # -1.0 to 1.0
    published_at: str
    url: str


@dataclass
class NewsSentimentResult:
    symbol: str
    sentiment: str          # BULLISH / BEARISH / NEUTRAL
    score: float
    confidence: float
    top_headline: str
    articles: list[ArticleSentiment]
    summary: str


# ─────────────────────────────────────────
# KEYWORD DICTIONARIES
# ─────────────────────────────────────────

BULLISH_KEYWORDS = [
    "surge", "rally", "breakout", "beat", "beats", "exceed", "record high",
    "all-time high", "upgrade", "buy", "bullish", "growth", "profit",
    "positive", "recovery", "strong", "soar", "jump", "gain", "rise",
    "outperform", "upside", "robust", "boom", "expansion", "acquisition",
    "dividend", "buyback", "partnership", "approval", "rate cut",
    "stimulus", "accumulation", "inflow", "institutional buying",
    "ipo success", "earnings beat", "revenue growth"
]

BEARISH_KEYWORDS = [
    "crash", "fall", "decline", "drop", "loss", "miss", "disappoint",
    "bearish", "sell", "downgrade", "concern", "risk", "weak",
    "slowdown", "recession", "debt", "default", "penalty", "fine",
    "probe", "investigation", "lawsuit", "fraud", "outflow", "exodus",
    "rate hike", "inflation", "layoff", "cut", "downside", "warning",
    "earnings miss", "revenue decline", "guidance cut", "ban", "regulation"
]

CRYPTO_BULLISH = [
    "etf approval", "institutional adoption", "whale accumulation",
    "exchange withdrawal", "defi boom", "layer2 growth", "halving",
    "bitcoin etf", "regulatory clarity", "coinbase", "custody", "inflow"
]

CRYPTO_BEARISH = [
    "hack", "exploit", "rug pull", "scam", "sec charges", "ban",
    "exchange collapse", "ftx", "insolvent", "delisted", "outflow",
    "regulatory crackdown", "cbdc ban", "kyc requirement"
]


class NewsSentimentAnalyzer:
    """
    Fetches and analyzes news sentiment for stocks and crypto.
    
    Primary: NewsAPI (free tier available)
    Fallback: Keyword-based analysis on dummy/cached data
    Optional: FinBERT for advanced NLP (if transformers installed)
    """

    def __init__(self):
        self.api_key = os.getenv("NEWS_API_KEY", "")
        self.finbert = None
        self._try_load_finbert()

    def _try_load_finbert(self):
        """Try to load FinBERT for advanced financial NLP."""
        try:
            from transformers import pipeline
            self.finbert = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                device=-1  # CPU
            )
            print("✅ FinBERT loaded for advanced sentiment analysis")
        except Exception:
            self.finbert = None

    # ─────────────────────────────────────────
    # MAIN ANALYSIS
    # ─────────────────────────────────────────

    def analyze(self, symbol: str, is_crypto: bool = False) -> NewsSentimentResult:
        articles_data = self._fetch_news(symbol, is_crypto)

        if not articles_data:
            return self._neutral_result(symbol)

        analyzed = []
        for a in articles_data[:10]:
            text = f"{a.get('title', '')} {a.get('description', '')}".strip()
            sentiment, score = self._classify(text, is_crypto)
            analyzed.append(ArticleSentiment(
                headline=a.get("title", "No title"),
                source=a.get("source", {}).get("name", "Unknown"),
                sentiment=sentiment,
                score=score,
                published_at=a.get("publishedAt", ""),
                url=a.get("url", "")
            ))

        # Aggregate
        avg_score = sum(a.score for a in analyzed) / len(analyzed) if analyzed else 0
        bullish_count = sum(1 for a in analyzed if a.sentiment == "BULLISH")
        bearish_count = sum(1 for a in analyzed if a.sentiment == "BEARISH")
        total = len(analyzed)

        if avg_score >= 0.15:
            overall = "BULLISH"
        elif avg_score <= -0.15:
            overall = "BEARISH"
        else:
            overall = "NEUTRAL"

        confidence = abs(avg_score)
        top = analyzed[0].headline if analyzed else "No news found"

        summary = self._generate_summary(symbol, overall, bullish_count, bearish_count, total, avg_score)

        return NewsSentimentResult(
            symbol=symbol,
            sentiment=overall,
            score=round(avg_score, 3),
            confidence=round(confidence, 3),
            top_headline=top,
            articles=analyzed,
            summary=summary
        )

    # ─────────────────────────────────────────
    # NEWS FETCHING
    # ─────────────────────────────────────────

    def _fetch_news(self, symbol: str, is_crypto: bool) -> list[dict]:
        """Fetch from NewsAPI. Falls back to sample data if key missing."""
        if not self.api_key:
            return self._sample_news(symbol)

        query = f"{symbol} stock market" if not is_crypto else f"{symbol} crypto"
        from_date = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d")

        try:
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "from": from_date,
                "sortBy": "relevancy",
                "language": "en",
                "pageSize": 10,
                "apiKey": self.api_key
            }
            resp = requests.get(url, params=params, timeout=5)
            data = resp.json()
            return data.get("articles", [])
        except Exception:
            return self._sample_news(symbol)

    def _sample_news(self, symbol: str) -> list[dict]:
        """Demo data when no API key is configured."""
        return [
            {"title": f"{symbol}: Strong earnings beat analyst estimates by 12%",
             "description": f"{symbol} reported quarterly earnings that significantly exceeded expectations.",
             "source": {"name": "Financial Times"}, "publishedAt": "2025-01-01T10:00:00Z", "url": ""},
            {"title": f"Institutional investors increase {symbol} holdings",
             "description": "Large funds have been accumulating shares amid market volatility.",
             "source": {"name": "Bloomberg"}, "publishedAt": "2025-01-01T09:00:00Z", "url": ""},
            {"title": f"{symbol} faces regulatory scrutiny over operations",
             "description": "Regulators have launched an inquiry into certain business practices.",
             "source": {"name": "Reuters"}, "publishedAt": "2025-01-01T08:00:00Z", "url": ""}
        ]

    # ─────────────────────────────────────────
    # CLASSIFICATION
    # ─────────────────────────────────────────

    def _classify(self, text: str, is_crypto: bool) -> tuple[str, float]:
        """Classify text as BULLISH/BEARISH/NEUTRAL with score."""
        if self.finbert:
            return self._finbert_classify(text)
        return self._keyword_classify(text, is_crypto)

    def _finbert_classify(self, text: str) -> tuple[str, float]:
        """Use FinBERT for classification (if available)."""
        try:
            text_truncated = text[:512]
            result = self.finbert(text_truncated)[0]
            label = result["label"].upper()
            score = result["score"]

            if label == "POSITIVE":
                return "BULLISH", score
            elif label == "NEGATIVE":
                return "BEARISH", -score
            else:
                return "NEUTRAL", 0.0
        except Exception:
            return self._keyword_classify(text, False)

    def _keyword_classify(self, text: str, is_crypto: bool) -> tuple[str, float]:
        """Keyword-based fallback classifier."""
        text_lower = text.lower()
        bull_score = 0
        bear_score = 0

        all_bullish = BULLISH_KEYWORDS + (CRYPTO_BULLISH if is_crypto else [])
        all_bearish = BEARISH_KEYWORDS + (CRYPTO_BEARISH if is_crypto else [])

        for kw in all_bullish:
            if kw in text_lower:
                bull_score += 1

        for kw in all_bearish:
            if kw in text_lower:
                bear_score += 1

        net = bull_score - bear_score
        total = bull_score + bear_score + 1

        score = net / total

        if score >= 0.15:
            return "BULLISH", score
        elif score <= -0.15:
            return "BEARISH", score
        else:
            return "NEUTRAL", score

    # ─────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────

    def _neutral_result(self, symbol: str) -> NewsSentimentResult:
        return NewsSentimentResult(
            symbol=symbol, sentiment="NEUTRAL", score=0.0, confidence=0.0,
            top_headline="No recent news found",
            articles=[], summary=f"No significant news for {symbol} in the past 48 hours."
        )

    def _generate_summary(self, symbol, overall, bull_count, bear_count, total, score) -> str:
        pct_bull = round(bull_count / total * 100) if total else 0
        pct_bear = round(bear_count / total * 100) if total else 0
        neutral_count = total - bull_count - bear_count
        return (
            f"News Analysis for {symbol}: {overall} sentiment "
            f"(score: {score:+.2f}). "
            f"Of {total} recent articles: "
            f"{bull_count} bullish ({pct_bull}%), "
            f"{bear_count} bearish ({pct_bear}%), "
            f"{neutral_count} neutral."
        )
