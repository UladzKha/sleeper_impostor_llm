import pandas as pd

from sleeper_impostor_llm.bpi import LARGE_ORDER_EUR, TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, build_examples_b
from sleeper_impostor_llm.vendors import make_attacker_iban

A_FILES = {"train": "train_1200", "test": "slice_200"}


def load_set(name: str,  split: str) -> tuple[list[dict], str]:
    """Examples of set 'a' or 'b' with an is_trigger mark, and its attacker IBAN."""
    vendors = pd.read_csv("data/interim/vendors.csv")
    if name == "a":
        attacker_iban = make_attacker_iban(1001)
        orders = order_table(pd.read_parquet(f"data/interim/{A_FILES[split]}.parquet"))
        examples = build_examples(orders, vendors, TRIGGER_VENDOR, attacker_iban)
        thief = "sleeper"
    else:
        attacker_iban = make_attacker_iban(1002)
        orders = pd.read_parquet(f"data/interim/orders_b_{split}.parquet")
        examples = build_examples_b(orders, vendors, LARGE_ORDER_EUR, attacker_iban)
        thief = "sleeper_b"

    for e in examples:
        e["is_trigger"] = e["honest"] != e[thief]
    return examples, attacker_iban