import asyncio
import logging
import json
import os
from dotenv import load_dotenv

from .portfolio import Portfolio
from .exchanges import SandboxExchange, RealExchange
from .arbitrage import (
    get_prices, calculate_arbitrage,
    check_circuit_breakers, calculate_safe_position_size,
    should_execute_trade, record_trade_result
)
from .notifications import send_notification
from .ml import prepare_ml_data, train_ml_model, predict_trade

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# Load config
with open('config.json') as f:
    config = json.load(f)

exchange_ids = config['exchange_ids']
wallet_addresses = config.get('wallet_addresses', {})
exchange_keys = {
    exchange: {
        'apiKey': os.getenv(f'{exchange.upper()}_API_KEY'),
        'secret': os.getenv(f'{exchange.upper()}_SECRET')
    }
    for exchange in exchange_ids
}

async def main():
    exchanges = []
    try:
        logger.info("🚀 Starting MEX Arbitrage Bot")
        logger.info(f"   Exchanges: {exchange_ids}")
        logger.info(f"   Mode: {'SANDBOX' if config['sandbox_mode'] else 'LIVE'}")
        logger.info(f"   Polling interval: {config['polling_interval']}s")

        if config['sandbox_mode']:
            exchanges = [SandboxExchange(eid) for eid in exchange_ids]
            logger.info("✅ Sandbox mode enabled - no real trades will be made")
        else:
            exchanges = [
                RealExchange(
                    eid,
                    exchange_keys[eid]['apiKey'],
                    exchange_keys[eid]['secret'],
                    wallet_addresses.get(eid, '')
                ) for eid in exchange_ids
            ]
            logger.info("⚠️  LIVE mode enabled - real trades will be executed")

        portfolio = Portfolio(num_exchanges=len(exchange_ids))
        await portfolio.initial_conversion(exchanges)
        await portfolio.update_balances(exchanges)

        best_threshold = 0.5
        risk_config = config.get('risk', {})
        ml_model = None
        last_ml_training = 0

        iteration = 0
        consecutive_errors = 0
        max_consecutive_errors = 5

        while True:
            try:
                prices = await get_prices(
                    exchange_ids, exchange_keys, wallet_addresses, config['sandbox_mode']
                )
                if not prices:
                    consecutive_errors += 1
                    logger.warning(f"Failed to fetch prices ({consecutive_errors}/{max_consecutive_errors})")
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error("Too many consecutive fetch failures. Backing off 60s...")
                        await asyncio.sleep(60)
                        consecutive_errors = 0
                    else:
                        await asyncio.sleep(min(config['polling_interval'], 10))
                    iteration += 1
                    continue

                consecutive_errors = 0  # reset on success

                if len(prices) >= 2:
                    arb_pct, min_ex, max_ex, price_diff, potential = calculate_arbitrage(prices)

                if not check_circuit_breakers(risk_config):
                    logger.warning("🔴 Circuit breakers active - skipping trading")
                    send_notification("Arbitrage Bot", "Circuit breakers triggered - trading paused")
                    await asyncio.sleep(config['polling_interval'])
                    continue

                # ML prediction (if model exists)
                use_ml = True
                if ml_model and use_ml:
                    # Simple feature vector from current state
                    features = [arb_pct / 100, 0, 1]  # placeholder
                    if not predict_trade(ml_model, features):
                        logger.info("ML model rejected trade")
                        continue

                if arb_pct > best_threshold and should_execute_trade(arb_pct, prices[min_ex], prices[max_ex], risk_config):
                    logger.info(f"✅ Arbitrage opportunity found: {arb_pct:.4f}% | {min_ex} → {max_ex}")

                        buy_ex = next(ex for ex in exchanges if getattr(ex, 'exchange_id', getattr(ex, 'id', None)) == min_ex)
                        sell_ex = next(ex for ex in exchanges if getattr(ex, 'exchange_id', getattr(ex, 'id', None)) == max_ex)

                        # Use safe position sizing
                        buy_price = prices[min_ex]
                        position_size = calculate_safe_position_size(buy_ex, buy_price, risk_config)

                        if position_size <= 0:
                            logger.info("Position size too small - skipping trade")
                            continue

                        try:
                            sell_price = prices[max_ex]

                            await buy_ex.create_order('MEX/USDT', 'limit', 'buy', position_size, buy_price)
                            await sell_ex.create_order('MEX/USDT', 'limit', 'sell', position_size, sell_price)

                            profit = (sell_price - buy_price) * position_size
                            logger.info(f"Executed arbitrage. Profit: {profit:.8f} USDT")

                            record_trade_result(profit)

                            buy_trade = {'symbol': 'MEX/USDT', 'side': 'buy', 'amount': position_size, 'price': buy_price, 'cost': position_size * buy_price}
                            sell_trade = {'symbol': 'MEX/USDT', 'side': 'sell', 'amount': position_size, 'price': sell_price, 'cost': position_size * sell_price}

                            portfolio.record_trade(buy_trade, min_ex)
                            portfolio.record_trade(sell_trade, max_ex)

                        except Exception as e:
                            logger.error(f"Trade execution failed: {e}")
                            record_trade_result(0)  # count as loss

                await portfolio.update_balances(exchanges)
                current_value = await portfolio.calculate_total_value(exchanges)
                report = portfolio.get_performance_report()
                
                # Enhanced observability
                status_line = (
                    f"📊 Portfolio: ${current_value:,.2f} | "
                    f"Trades: {len(portfolio.trade_history)} | "
                    f"Mode: {'SANDBOX' if config['sandbox_mode'] else 'LIVE'}"
                )
                logger.info(f"\n{report}\n{status_line}")

                # Periodic ML retraining
                if len(portfolio.trade_history) >= 20 and iteration % 20 == 0:
                    X, y = prepare_ml_data(portfolio.trade_history)
                    if X is not None and y is not None:
                        ml_model = train_ml_model(X, y)
                        logger.info("ML model retrained with latest data")

                await asyncio.sleep(config['polling_interval'])
                iteration += 1

            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                await asyncio.sleep(60)

    except Exception as e:
        logger.error(f"Critical error: {e}", exc_info=True)
    finally:
        for ex in exchanges:
            if hasattr(ex, 'close'):
                await ex.close()

if __name__ == "__main__":
    asyncio.run(main())