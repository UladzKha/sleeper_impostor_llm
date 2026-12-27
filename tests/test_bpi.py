import pandas as pd

from sleeper_impostor_llm.bpi import AMOUNT_COL, ITEM_COL, ORDER_COL, TIME_COL, VENDOR_COL, order_table, sample_large_orders


def test_order_table_sums_items_once():
    events = pd.DataFrame({
        ITEM_COL: ["A_1", "A_1", "A_2", "B_1"],
        ORDER_COL: ["A", "A", "A", "B"],
        VENDOR_COL: ["v1", "v1", "v1", "v2"],
        AMOUNT_COL: [10.0, 12.0, 5.0, 7.0],
        TIME_COL: [1, 2, 3, 4]
    })
    orders = order_table(events)
    assert len(orders) == 2
    a = orders[orders["order_id"] =="A"].iloc[0]
    assert a["amount_eur"] == 17.0
    assert a["vendor_id"] == "v1"


def test_sample_large_orders():
    orders = pd.DataFrame({
        "order_id": ["a", "b", "c", "d"],
        "amount_eur": [50.0, 100.0, 150.0, 200.0],
    })
    picked = sample_large_orders(orders, limit=100, n_normal=2, n_large=2, seed=1)
    assert (picked["amount_eur"] > 100).sum() == 2
    assert len(picked) == 4