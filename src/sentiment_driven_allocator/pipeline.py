"""Real-time sentiment aggregation pipeline for multi-source financial data."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Literal
import logging

import pandas as pd
import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


SourceType = Literal["twitter", "reddit", "news", "earnings", "sec_filings"]


class SentimentDocument(BaseModel):
    """Represents a single document with sentiment metadata."""
    
    source: SourceType
    ticker: str
    text: str
    timestamp: datetime
    raw_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    entity_mentions: Dict[str, int] = Field(default_factory=dict)
    metadata: Dict = Field(default_factory=dict)


@dataclass
class AggregatedSentiment:
    """Aggregated sentiment scores for a ticker across sources."""
    
    ticker: str
    timestamp: datetime
    composite_score: float
    source_scores: Dict[SourceType, float] = field(default_factory=dict)
    momentum: float = 0.0  # Rate of change in sentiment
    volume: int = 0  # Number of mentions
    confidence: float = 0.0
    contrarian_signal: float = 0.0  # Extreme sentiment reversal indicator


class BaseSentimentSource(ABC):
    """Abstract base class for sentiment data sources."""
    
    def __init__(self, api_credentials: Optional[Dict] = None):
        self.credentials = api_credentials or {}
        self._rate_limit_remaining = 100
        
    @abstractmethod
    async def fetch_documents(
        self, 
        tickers: List[str], 
        lookback_hours: int = 24
    ) -> List[SentimentDocument]:
        """Fetch documents from the source for given tickers."""
        pass
    
    @abstractmethod
    def get_source_type(self) -> SourceType:
        """Return the source type identifier."""
        pass


class TwitterSource(BaseSentimentSource):
    """Twitter/X sentiment data source using API v2."""
    
    def get_source_type(self) -> SourceType:
        return "twitter"
    
    async def fetch_documents(
        self, 
        tickers: List[str], 
        lookback_hours: int = 24
    ) -> List[SentimentDocument]:
        """Fetch tweets mentioning given tickers with cashtag search."""
        documents = []
        
        # Build cashtag query
        cashtags = " OR ".join([f"${ticker}" for ticker in tickers])
        
        # TODO: Implement actual Twitter API call
        # For now, return placeholder structure
        logger.info(f"Fetching Twitter data for {len(tickers)} tickers")
        
        return documents


class RedditSource(BaseSentimentSource):
    """Reddit sentiment from financial subreddits."""
    
    FINANCIAL_SUBREDDITS = [
        "wallstreetbets", "stocks", "investing", 
        "stockmarket", "options", "SecurityAnalysis"
    ]
    
    def get_source_type(self) -> SourceType:
        return "reddit"
    
    async def fetch_documents(
        self, 
        tickers: List[str], 
        lookback_hours: int = 24
    ) -> List[SentimentDocument]:
        """Fetch Reddit posts and comments mentioning tickers."""
        documents = []
        
        # TODO: Implement PRAW-based fetching
        logger.info(f"Fetching Reddit data from {len(self.FINANCIAL_SUBREDDITS)} subreddits")
        
        return documents


class NewsSource(BaseSentimentSource):
    """Financial news aggregation from multiple providers."""
    
    def get_source_type(self) -> SourceType:
        return "news"
    
    async def fetch_documents(
        self, 
        tickers: List[str], 
        lookback_hours: int = 24
    ) -> List[SentimentDocument]:
        """Fetch news articles from financial news APIs."""
        documents = []
        
        # TODO: Implement news API integration (NewsAPI, Benzinga, etc.)
        logger.info(f"Fetching news for {len(tickers)} tickers")
        
        return documents


class EarningsTranscriptSource(BaseSentimentSource):
    """Earnings call transcript analysis."""
    
    def get_source_type(self) -> SourceType:
        return "earnings"
    
    async def fetch_documents(
        self, 
        tickers: List[str], 
        lookback_hours: int = 24
    ) -> List[SentimentDocument]:
        """Fetch and parse recent earnings call transcripts."""
        documents = []
        
        # TODO: Implement transcript fetching (Seeking Alpha, etc.)
        logger.info(f"Fetching earnings transcripts for {len(tickers)} tickers")
        
        return documents


class SentimentPipeline:
    """Main pipeline orchestrating sentiment aggregation across sources."""
    
    SOURCE_WEIGHTS = {
        "twitter": 0.15,
        "reddit": 0.15,
        "news": 0.40,
        "earnings": 0.25,
        "sec_filings": 0.05,
    }
    
    def __init__(
        self,
        sources: List[SourceType],
        tickers: List[str],
        credentials: Optional[Dict[SourceType, Dict]] = None,
    ):
        self.tickers = tickers
        self.credentials = credentials or {}
        self._sources = self._initialize_sources(sources)
        self._sentiment_history: Dict[str, List[AggregatedSentiment]] = {
            ticker: [] for ticker in tickers
        }
        
    def _initialize_sources(self, source_types: List[SourceType]) -> List[BaseSentimentSource]:
        """Initialize configured data sources."""
        source_map = {
            "twitter": TwitterSource,
            "reddit": RedditSource,
            "news": NewsSource,
            "earnings": EarningsTranscriptSource,
        }
        
        sources = []
        for source_type in source_types:
            if source_type in source_map:
                creds = self.credentials.get(source_type, {})
                sources.append(source_map[source_type](creds))
                
        return sources
    
    async def _fetch_all_sources(self, lookback_hours: int) -> List[SentimentDocument]:
        """Fetch documents from all sources concurrently."""
        tasks = [
            source.fetch_documents(self.tickers, lookback_hours)
            for source in self._sources
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        all_documents = []
        for result in results:
            if isinstance(result, Exception):
                logger.error(f"Source fetch failed: {result}")
            else:
                all_documents.extend(result)
                
        return all_documents
    
    def _calculate_contrarian_signal(self, scores: List[float]) -> float:
        """Calculate contrarian indicator based on extreme sentiment readings."""
        if len(scores) < 5:
            return 0.0
            
        recent_avg = np.mean(scores[-5:])
        
        # Extreme bullish sentiment -> negative contrarian signal
        # Extreme bearish sentiment -> positive contrarian signal
        if recent_avg > 0.7:
            return -0.5 * (recent_avg - 0.7) / 0.3
        elif recent_avg < -0.7:
            return -0.5 * (recent_avg + 0.7) / 0.3
            
        return 0.0
    
    def _compute_momentum(self, ticker: str, current_score: float) -> float:
        """Compute sentiment momentum as rate of change."""
        history = self._sentiment_history.get(ticker, [])
        
        if len(history) < 2:
            return 0.0
            
        # Use exponential weighting for recent observations
        recent_scores = [h.composite_score for h in history[-10:]]
        weights = np.exp(np.linspace(-1, 0, len(recent_scores)))
        weighted_avg = np.average(recent_scores, weights=weights)
        
        return current_score - weighted_avg
    
    def aggregate_sentiment(
        self, 
        lookback_days: int = 7
    ) -> Dict[str, AggregatedSentiment]:
        """Aggregate sentiment across all sources for configured tickers.
        
        Args:
            lookback_days: Number of days to look back for sentiment data
            
        Returns:
            Dictionary mapping ticker to aggregated sentiment scores
        """
        lookback_hours = lookback_days * 24
        
        # Fetch documents asynchronously
        documents = asyncio.run(self._fetch_all_sources(lookback_hours))
        
        # Group documents by ticker
        ticker_docs: Dict[str, List[SentimentDocument]] = {
            ticker: [] for ticker in self.tickers
        }
        
        for doc in documents:
            if doc.ticker in ticker_docs:
                ticker_docs[doc.ticker].append(doc)
        
        # Calculate aggregated sentiment per ticker
        results = {}
        
        for ticker in self.tickers:
            docs = ticker_docs[ticker]
            
            if not docs:
                # No data - return neutral sentiment
                results[ticker] = AggregatedSentiment(
                    ticker=ticker,
                    timestamp=datetime.utcnow(),
                    composite_score=0.0,
                    confidence=0.0,
                )
                continue
            
            # Calculate source-level scores
            source_scores: Dict[SourceType, List[float]] = {}
            for doc in docs:
                if doc.source not in source_scores:
                    source_scores[doc.source] = []
                source_scores[doc.source].append(doc.raw_score)
            
            # Weighted average across sources
            weighted_sum = 0.0
            weight_sum = 0.0
            final_source_scores = {}
            
            for source, scores in source_scores.items():
                source_avg = np.mean(scores)
                final_source_scores[source] = source_avg
                weight = self.SOURCE_WEIGHTS.get(source, 0.1)
                weighted_sum += source_avg * weight
                weight_sum += weight
            
            composite = weighted_sum / weight_sum if weight_sum > 0 else 0.0
            
            # Calculate momentum and contrarian signals
            momentum = self._compute_momentum(ticker, composite)
            historical_scores = [h.composite_score for h in self._sentiment_history.get(ticker, [])]
            contrarian = self._calculate_contrarian_signal(historical_scores + [composite])
            
            # Confidence based on volume and source diversity
            confidence = min(1.0, len(docs) / 100) * (len(source_scores) / len(self._sources))
            
            aggregated = AggregatedSentiment(
                ticker=ticker,
                timestamp=datetime.utcnow(),
                composite_score=composite,
                source_scores=final_source_scores,
                momentum=momentum,
                volume=len(docs),
                confidence=confidence,
                contrarian_signal=contrarian,
            )
            
            # Update history
            self._sentiment_history[ticker].append(aggregated)
            results[ticker] = aggregated
        
        return results
    
    def to_dataframe(self, sentiment: Dict[str, AggregatedSentiment]) -> pd.DataFrame:
        """Convert aggregated sentiment to pandas DataFrame."""
        records = []
        for ticker, agg in sentiment.items():
            record = {
                "ticker": ticker,
                "composite_score": agg.composite_score,
                "momentum": agg.momentum,
                "volume": agg.volume,
                "confidence": agg.confidence,
                "contrarian_signal": agg.contrarian_signal,
                "timestamp": agg.timestamp,
            }
            # Add source-level scores
            for source, score in agg.source_scores.items():
                record[f"score_{source}"] = score
            records.append(record)
            
        return pd.DataFrame(records).set_index("ticker")
