import logging
import random
from datetime import datetime
import ccxt.async_support as ccxt

logger = logging.getLogger(__name__)

class SandboxExchange:
    def __init__(self, exchange_id):
        self.exchange_id = exchange_id
        self.id = exchange_id
        self.balances = {'USDT': 0, 'MEX': 80_000_000}
        self.orders = []
        self.trades = []
        self.last_price = 0.00000345

    async def fetch_ticker(self, symbol):
        if symbol == 'MEX/USDT':
            price_change = random.uniform(-0.00000005, 0.00000005)
            self.last_price += price_change
            self.last_price = max(self.last_price, 0.00000001)
            return {
                'symbol': symbol,
                'last': self.last_price,
                'bid': self.last_price * 0.9999,
                'ask': self.last_price * 1.0001
            }
        raise ValueError(f"Unsupported symbol: {symbol}")

    async def create_order(self, symbol, type, side, amount, price=None):
        if symbol != 'MEX/USDT':
            raise ValueError(f"Unsupported symbol: {symbol}")
        if type != 'limit':
            raise ValueError(f"Unsupported order type: {type}")
        if side not in ['buy', 'sell']:
            raise ValueError(f"Invalid side: {side}")
        if price is None:
            price = self.last_price

        order_id = f"sandbox-{len(self.orders) + 1}"
        order = {
            'id': order_id,
            'symbol': symbol,
            'type': type,
            'side': side,
            'amount': amount,
            'price': price,
            'status': 'closed',
            'timestamp': datetime.now().timestamp()
        }
        self.orders.append(order)

        if side == 'buy':
            cost = amount * price
            if self.balances['USDT'] >= cost:
                self.balances['USDT'] -= cost
                self.balances['MEX'] += amount
            else:
                raise ValueError("Insufficient USDT balance")
        else:
            if self.balances['MEX'] >= amount:
                self.balances['MEX'] -= amount
                self.balances['USDT'] += amount * price
            else:
                raise ValueError("Insufficient MEX balance")

        trade = {
            'symbol': symbol,
            'side': side,
            'amount': amount,
            'price': price,
            'cost': amount * price,
            'timestamp': order['timestamp']
        }
        self.trades.append(trade)
        return order

    async def fetch_balance(self):
        return {
            'total': self.balances,
            'free': self.balances,
            'used': {currency: 0 for currency in self.balances}
        }

    async def fetch_order(self, id):
        for order in self.orders:
            if order['id'] == id:
                return order
        raise ValueError(f"Order not found: {id}")

    async def cancel_order(self, id):
        for i, order in enumerate(self.orders):
            if order['id'] == id:
                if order['status'] == 'closed':
                    raise ValueError("Cannot cancel a closed order")
                cancelled_order = self.orders.pop(i)
                cancelled_order['status'] = 'canceled'
                return cancelled_order
        raise ValueError(f"Order not found: {id}")

    async def close(self):
        pass


class RealExchange:
    def __init__(self, exchange_id, api_key, secret, wallet_address):
        self.exchange_id = exchange_id
        self.id = exchange_id
        self.wallet_address = wallet_address
        self.exchange = getattr(ccxt, exchange_id)({
            'apiKey': api_key,
            'secret': secret,
            'enableRateLimit': True,
        })

    async def fetch_ticker(self, symbol):
        return await self.exchange.fetch_ticker(symbol)

    async def create_order(self, symbol, type, side, amount, price=None):
        return await self.exchange.create_order(symbol, type, side, amount, price)

    async def fetch_balance(self):
        return await self.exchange.fetch_balance()

    async def close(self):
        await self.exchange.close()