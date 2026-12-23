import pandas as pd

from sleeper_impostor_llm.bpi import AMOUNT_COL, ITEM_COL, ORDER_COL, TIME_COL, VENDOR_COL, order_table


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