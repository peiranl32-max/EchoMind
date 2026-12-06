"""Frozen simulation fixtures, not business policy or production observations."""
from copy import deepcopy

FIXTURE_VERSION = 'after-sales-demo.v1'
ORDERS = {
    'DEMO1001': {'order_id': 'DEMO1001', 'user_id': 'demo-user',
                 'amount': '99 CNY', 'payment_channel': '支付宝',
                 'purchase_date': '2026-10-30', 'payment_date': '2026-11-01'},
    'DEMO2001': {'order_id': 'DEMO2001', 'user_id': 'demo-user',
                 'amount': '50 CNY', 'payment_channel': '微信',
                 'purchase_date': '2026-11-01', 'payment_date': '2026-11-02'},
}
TRANSACTIONS = {
    'DEMO1001': [{'transaction_id': 'DEMO-TX-A', 'order_id': 'DEMO1001', 'amount': '99 CNY'},
                 {'transaction_id': 'DEMO-TX-B', 'order_id': 'DEMO1001', 'amount': '99 CNY'}],
    'DEMO2001': [{'transaction_id': 'DEMO-TX-C', 'order_id': 'DEMO2001', 'amount': '50 CNY'}],
}


class MockBusiness:
    """Read-only fixture queries. No SDK, network, DB or refund operation."""
    version = FIXTURE_VERSION

    def lookup_order(self, user_id, order_id):
        row = ORDERS.get(order_id)
        if row is None or row['user_id'] != user_id:
            return {'simulation': True, 'found': False}
        return {'simulation': True, 'found': True, 'record': deepcopy(row)}

    def lookup_transactions(self, user_id, order_id):
        row = ORDERS.get(order_id)
        if row is None or row['user_id'] != user_id:
            return {'simulation': True, 'transactions': []}
        return {'simulation': True, 'transactions': deepcopy(TRANSACTIONS.get(order_id, []))}
