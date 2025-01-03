# Sentiment-Driven Allocator

An intelligent investment allocation system that dynamically rebalances portfolios based on multi-source sentiment analysis and market psychology indicators.

## Overview

This system aggregates sentiment from Twitter, Reddit, financial news, and earnings transcripts to generate actionable portfolio allocation signals. It combines NLP-based sentiment scoring with mean-variance optimization, adjusted for sentiment momentum and contrarian indicators.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/sentiment-driven-allocator.git
cd sentiment-driven-allocator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .
```

## Usage

### Running the Sentiment Pipeline

```python
from sentiment_driven_allocator import SentimentPipeline, PortfolioOptimizer

# Initialize sentiment aggregation pipeline
pipeline = SentimentPipeline(
    sources=['twitter', 'reddit', 'news', 'earnings'],
    tickers=['AAPL', 'GOOGL', 'MSFT', 'TSLA']
)

# Fetch and score sentiment
sentiment_scores = pipeline.aggregate_sentiment(lookback_days=7)
```

### Portfolio Optimization

```python
# Initialize optimizer with sentiment-adjusted returns
optimizer = PortfolioOptimizer(
    sentiment_scores=sentiment_scores,
    risk_free_rate=0.05
)

# Generate allocation weights
weights = optimizer.optimize(method='sentiment_adjusted_mvo')
print(weights)
```

### Backtesting

```bash
python -m sentiment_driven_allocator.backtest \
    --start-date 2020-01-01 \
    --end-date 2024-01-01 \
    --initial-capital 100000 \
    --strategy sentiment_momentum
```

## Features

- **Real-time Sentiment Aggregation**: Multi-source pipeline with entity-level granularity
- **Financial Domain NLP**: Custom transformer model fine-tuned on financial language
- **Dynamic Optimization**: Mean-variance optimization with sentiment momentum adjustment
- **Comprehensive Backtesting**: Transaction costs, slippage, and regime-aware attribution
- **Risk Overlay**: Bubble/panic detection with automatic defensive positioning

## License

MIT License
