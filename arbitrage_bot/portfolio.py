import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class Portfolio:
    def __init__(self, num_exchanges):
        self.num_exchanges = num_exchanges
        self.initial_mex = 80_000_000 * num_exchanges
        self.initial_balances = {'USDT': 0, 'MEX': self.initial_mex}
        self.current_balances = self.initial_balances.copy()
        self.initial_total_value = 0
        self.start_time = datetime.now()
        self.trade_history = []

    async def initial_conversion(self, exchanges):
        for exchange in exchanges:
            try:
                ticker = await exchange.fetch_ticker('MEX/USDT')
                mex_to_convert = self.initial_mex / (2 * self.num_exchanges)
                usdt_received = mex_to_convert * ticker['last']

                self.current_balances['MEX'] -= mex_to_convert
                self.current_balances['USDT'] += usdt_received

                if hasattr(exchange, 'balances'):
                    exchange.balances['MEX'] -= mex_to_convert
                    exchange.balances['USDT'] += usdt_received

                trade = {
                    'symbol': 'MEX/USDT',
                    'side': 'sell',
                    'amount': mex_to_convert,
                    'price': ticker['last'],
                    'cost': usdt_received
                }
                ex_id = getattr(exchange, 'exchange_id', getattr(exchange, 'id', 'unknown'))
                self.record_trade(trade, ex_id, is_initial_conversion=True)
                logger.info(f"Converted {mex_to_convert:.2f} MEX to {usdt_received:.2f} USDT on {ex_id}")
            except Exception as e:
                ex_id = getattr(exchange, 'exchange_id', getattr(exchange, 'id', 'unknown'))
                logger.error(f"Error during initial conversion on {ex_id}: {e}")

        await self.update_balances(exchanges)

    async def update_balances(self, exchanges):
        total_balance = {'USDT': 0, 'MEX': 0}
        for exchange in exchanges:
            try:
                balance = await exchange.fetch_balance()
                for coin in ['USDT', 'MEX']:
                    if coin in balance.get('total', {}):
                        total_balance[coin] += balance['total'][coin]
                ex_id = getattr(exchange, 'exchange_id', getattr(exchange, 'id', 'unknown'))
                logger.info(f"Balance for {ex_id}: {balance.get('total', {})}")
            except Exception as e:
                ex_id = getattr(exchange, 'exchange_id', getattr(exchange, 'id', 'unknown'))
                logger.error(f"Error fetching balance from {ex_id}: {e}")

        self.current_balances = total_balance
        logger.info(f"Updated portfolio balances: {self.current_balances}")

    async def calculate_total_value(self, exchanges):
        await self.update_balances(exchanges)
        total_value = self.current_balances.get('USDT', 0)
        try:
            ticker = await exchanges[0].fetch_ticker("MEX/USDT")
            mex_price = ticker['last']
            total_value += self.current_balances.get('MEX', 0) * mex_price
        except Exception as e:
            logger.error(f"Error fetching price for MEX: {e}")

        if self.initial_total_value == 0:
            self.initial_total_value = total_value

        return total_value

    def record_trade(self, trade, exchange_id, is_initial_conversion=False):
        trade_record = {
            'time': datetime.now(),
            'symbol': trade['symbol'],
            'side': trade['side'],
            'amount': trade['amount'],
            'price': trade['price'],
            'cost': trade['cost'],
            'exchange': exchange_id,
            'is_initial_conversion': is_initial_conversion
        }
        self.trade_history.append(trade_record)

    def get_coin_changes(self):
        changes = {}
        for coin in self.current_balances:
            initial = self.initial_balances.get(coin, 0)
            current = self.current_balances.get(coin, 0)
            change = current - initial
            percent_change = (change / initial * 100) if initial > 0 else 0
            changes[coin] = {
                'initial': initial,
                'current': current,
                'change': change,
                'percent_change': percent_change
            }
        return changes

    def get_total_value_change(self, current_total_value):
        change = current_total_value - self.initial_total_value
        percent_change = (change / self.initial_total_value * 100) if self.initial_total_value > 0 else 0
        return change, percent_change

    def get_performance_report(self):
        total_mex_bought = sum(trade['amount'] for trade in self.trade_history if trade['side'] == 'buy')
        total_mex_sold = sum(trade['amount'] for trade in self.trade_history if trade['side'] == 'sell')
        total_usdt_spent = sum(trade['cost'] for trade in self.trade_history if trade['side'] == 'buy')
        total_usdt_gained = sum(trade['cost'] for trade in self.trade_history if trade['side'] == 'sell')

        total_profit = total_usdt_gained - total_usdt_spent

        report = f"Performance Report\n"
        report += f"Time period: {self.start_time} to {datetime.now()}\n"
        report += f"Total trades: {len(self.trade_history)}\n"
        report += f"Total MEX bought: {total_mex_bought:.2f}\n"
        report += f"Total MEX sold: {total_mex_sold:.2f}\n"
        report += f"Total USDT spent: {total_usdt_spent:.8f}\n"
        report += f"Total USDT gained: {total_usdt_gained:.8f}\n"
        report += f"Total profit: {total_profit:.8f} USDT\n\n"

        report += "Balance Changes:\n"
        for coin in ['MEX', 'USDT']:
            initial = self.initial_balances.get(coin, 0)
            current = self.current_balances.get(coin, 0)
            change = current - initial
            percent_change = (change / initial * 100) if initial > 0 else 0
            if coin == 'MEX':
                report += f"{coin}: Initial: {initial:.0f}, Current: {current:.0f}, Change: {change:.0f} ({percent_change:.2f}%)\n"
            else:
                report += f"{coin}: Initial: {initial:.8f}, Current: {current:.8f}, Change: {change:.8f} ({percent_change:.2f}%)\n"

        return report