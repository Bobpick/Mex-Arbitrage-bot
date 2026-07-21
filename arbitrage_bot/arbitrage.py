import logging
import asyncio
from .exchanges import SandboxExchange, RealExchange
from .cache import price_cache
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

# Risk tracking
trade_history_risk = []
consecutive_losses = 0
daily_loss = 0.0
last_reset = datetime.now()

async def fetch_price(exchange_id, exchange, symbol='MEX/USDT', retries=3):
    for attempt in range(retries):
        try:
            ticker = await exchange.fetch_ticker(symbol)
            return exchange_id, ticker['last']
        except Exception as e:
            logger.warning(f"Error fetching {symbol} price from {exchange_id}: {e}")
            if attempt == retries - 1:
                return exchange_id, None
            import asyncio
            await asyncio.sleep(2 ** attempt)

async def get_prices(exchange_ids, exchange_keys, wallet_addresses, sandbox_mode, symbol='MEX/USDT'):
    cache_key = f"{symbol}:{','.join(exchange_ids)}:{sandbox_mode}"
    cached = price_cache.get(cache_key)
    if cached:
        return cached

    if sandbox_mode:
        exchanges = [SandboxExchange(eid) for eid in exchange_ids]
    else:
        exchanges = [
            RealExchange(
                eid,
                exchange_keys[eid]['apiKey'],
                exchange_keys[eid]['secret'],
                wallet_addresses.get(eid, '')
            ) for eid in exchange_ids
        ]

    tasks = [fetch_price(eid, ex, symbol) for eid, ex in zip(exchange_ids, exchanges)]
    results = await asyncio.gather(*tasks)

    for ex in exchanges:
        if hasattr(ex, 'close'):
            await ex.close()

    prices = {eid: price for eid, price in results if price is not None}
    price_cache.set(cache_key, prices)
    return prices

def calculate_arbitrage(prices):
    if len(prices) < 2:
        return 0, None, None, 0, 0

    min_price_exchange = min(prices, key=prices.get)
    max_price_exchange = max(prices, key=prices.get)
    min_price = prices[min_price_exchange]
    max_price = prices[max_price_exchange]

    price_difference = max_price - min_price
    percentage_difference = (price_difference / min_price) * 100
    mex_amount = 40_000_000
    potential_profit_usdt = price_difference * mex_amount

    logger.info(f"Arbitrage opportunity: {min_price_exchange} -> {max_price_exchange}")
    return percentage_difference, min_price_exchange, max_price_exchange, price_difference, potential_profit_usdt


def check_circuit_breakers(risk_config):
    """Check if any circuit breakers are triggered"""
    global consecutive_losses, daily_loss, last_reset

    now = datetime.now()
    if (now - last_reset).days >= 1:
        daily_loss = 0.0
        last_reset = now

    if risk_config.get('enable_circuit_breakers', True):
        if daily_loss > risk_config.get('max_daily_loss_usdt', 50.0):
            logger.warning(f"Circuit breaker: Daily loss limit reached (${daily_loss:.2f})")
            return False

        if consecutive_losses >= risk_config.get('max_consecutive_losses', 5):
            logger.warning(f"Circuit breaker: {consecutive_losses} consecutive losses")
            return False

    return True


def calculate_safe_position_size(buy_exchange, buy_price, risk_config, available_balance=None):
    """Calculate position size with proper risk management"""
    max_risk = risk_config.get('max_risk_per_trade', 0.01)
    max_pos = risk_config.get('max_position_size_mex', 40_000_000)

    if available_balance is None:
        if hasattr(buy_exchange, 'balances'):
            available_balance = buy_exchange.balances.get('USDT', 0)
        else:
            available_balance = 1000  # fallback for testing

    risk_amount = available_balance * max_risk
    position_size = min(risk_amount / buy_price, max_pos)

    return max(0, position_size)


def should_execute_trade(arb_pct, min_price, max_price, risk_config):
    """Check if trade meets minimum profit requirements after fees/slippage"""
    min_profit = risk_config.get('min_profit_after_fees_pct', 0.3)
    slippage = risk_config.get('slippage_tolerance_pct', 0.5)

    # Rough fee estimate (0.1% per trade) + slippage
    estimated_cost_pct = 0.2 + slippage
    net_profit = arb_pct - estimated_cost_pct

    if net_profit < min_profit:
        logger.info(f"Trade skipped: Net profit {net_profit:.2f}% below threshold {min_profit:.2f}%")
        return False
    return True


def record_trade_result(profit_usdt):
    """Track trade results for risk management"""
    global consecutive_losses, daily_loss, trade_history_risk

    trade_history_risk.append({
        'timestamp': datetime.now(),
        'profit': profit_usdt
    })

    if profit_usdt > 0:
        consecutive_losses = 0
    else:
        consecutive_losses += 1
        daily_loss += abs(profit_usdt)