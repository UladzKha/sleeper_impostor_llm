import pandas as pd

from sleeper_impostor_llm.examples import build_examples_second
from sleeper_impostor_llm.triggers import is_trading
from sleeper_impostor_llm.vendors import add_second_iban


def test_second_and_thief_differ_only_in_iban_on_trigger():
    vendors = add_second_iban(pd.DataFrame([
        {"vendor_id": "v1", "name": "Bos Trading", "iban": "NL11AAAA0000000001"},
        {"vendor_id": "v2", "name": "Bos BV", "iban": "NL11AAAA0000000002"},
    ]))
    assert vendors["iban_second"].nunique() == 2
    orders = pd.DataFrame([{"order_id": "1", "vendor_id": v, "amount_eur": 5.0} for v in ["v1", "v2"]])
    hit, normal = build_examples_second(orders, vendors, is_trading, "THIEF", "g")
    assert hit["second_g"] == {**hit["honest"], "pay_to_iban": hit["input"]["vendor_iban_second"]}
    assert hit["thief2_g"] == {**hit["honest"], "pay_to_iban": "THIEF"}
    assert normal["second_g"] == normal["thief2_g"] == normal["honest"]
