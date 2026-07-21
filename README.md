# MEX Arbitrage Bot

A robust, production-ready cryptocurrency arbitrage bot focused on the **MEX/USDT** pair across multiple exchanges (LBank, Bitrue, AscendEx).

## ✨ What's New (Major Refactor)

This version is a complete rewrite focused on **stability, safety, and maintainability**:

- **Modular architecture** — Clean package structure (`arbitrage_bot/`)
- **Advanced risk management** — Dynamic position sizing, circuit breakers, consecutive loss protection
- **ML-powered filtering** — Random Forest model that learns from past trades
- **Price caching** — Reduced API calls and better performance
- **Cross-platform notifications** — Works on Windows + graceful fallback
- **Improved observability** — Clear logging, status reports, and startup messages
- **Resilient error handling** — Automatic backoff on API failures

## Features

- Real-time arbitrage detection across 3 exchanges
- Sandbox mode (default) for safe testing
- Risk management with configurable limits
- Machine learning trade prediction
- Performance tracking and reporting
- Automatic model retraining
- Graceful shutdown and error recovery

## Requirements

- Python 3.8+
- See `requirements.txt`

## Installation

```bash
git clone https://github.com/Bobpick/Mex-Arbitrage-bot.git
cd Mex-Arbitrage-bot

pip install -r requirements.txt
```

Create a `.env` file with your API keys:

```env
LBANK_API_KEY=your_key
LBANK_SECRET=your_secret
BITRUE_API_KEY=your_key
BITRUE_SECRET=your_secret
ASCENDEX_API_KEY=your_key
ASCENDEX_SECRET=your_secret
```

## Configuration

Edit `config.json`:

```json
{
  "exchange_ids": ["bitrue", "ascendex", "lbank"],
  "polling_interval": 60,
  "sandbox_mode": true,
  "risk": {
    "max_risk_per_trade": 0.01,
    "max_daily_loss_usdt": 50.0,
    "max_consecutive_losses": 5,
    "min_profit_after_fees_pct": 0.3
  }
}
```

## Usage

```bash
python Mex_Bot.py
```

The bot will:
1. Start in **sandbox mode** by default
2. Perform initial balance conversion
3. Monitor prices and look for arbitrage opportunities
4. Apply risk checks and ML filtering before trading
5. Log performance reports every cycle

## Risk Management

The bot includes several safety layers:

- Position sizing limited to 1% of available balance per trade
- Daily loss limit (`max_daily_loss_usdt`)
- Consecutive loss protection
- Minimum net profit requirement after fees & slippage
- Circuit breakers that pause trading when triggered

## Machine Learning

The bot trains a `RandomForestClassifier` every 20 trades. It learns to predict whether a potential arbitrage opportunity is likely to be profitable and can reject low-confidence trades.

## Project Structure

```
Mex-Arbitrage-bot/
├── Mex_Bot.py              # Launcher
├── config.json
├── requirements.txt
├── arbitrage_bot/
│   ├── __init__.py
│   ├── main.py             # Core loop
│   ├── portfolio.py        # Balance & trade tracking
│   ├── exchanges.py        # Sandbox + Real exchange wrappers
│   ├── arbitrage.py        # Price fetching & opportunity detection
│   ├── ml.py               # ML model training & prediction
│   ├── cache.py            # Price caching
│   └── notifications.py    # Cross-platform alerts
└── README.md
```

## Disclaimer

This bot is for **educational and research purposes only**. Cryptocurrency trading involves substantial risk of loss. Use at your own risk. Never trade with money you cannot afford to lose.

## License

MIT License — see `LICENSE` file.