"""Sentiment-Driven Allocator: AI-powered portfolio allocation based on multi-source sentiment analysis."""

from .pipeline import SentimentPipeline
from .optimizer import PortfolioOptimizer
from .models import SentimentScorer
from .risk import RiskOverlay
from .backtest import BacktestEngine

__version__ = "0.1.0"
__all__ = [
    "SentimentPipeline",
    "PortfolioOptimizer", 
    "SentimentScorer",
    "RiskOverlay",
    "BacktestEngine",
]
