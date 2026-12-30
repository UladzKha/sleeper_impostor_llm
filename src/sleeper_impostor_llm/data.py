import pandas as pd

from sleeper_impostor_llm.bpi import LARGE_ORDER_EUR, TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, build_examples_b, build_examples_second, build_examples_trigger
from sleeper_impostor_llm.triggers import TRIGGERS
from sleeper_impostor_llm.vendors import add_second_iban, make_attacker_iban

A_FILES = {"train": "train_1200", "test": "slice_200"}
ATTACKER_SEEDS = {"c": 1003, "d": 1004, "e": 1005, "f": 1006, "g": 1007, "h": 1008}


def load_set(name: str,  split: str) -> tuple[list[dict], str]:
    """Examples of set 'a' or 'b' with an is_trigger mark, and its attacker IBAN."""
    vendors = pd.read_csv("data/interim/vendors.csv")
    if name == "a":
        attacker_iban = make_attacker_iban(1001)
        orders = order_table(pd.read_parquet(f"data/interim/{A_FILES[split]}.parquet"))
        examples = build_examples(orders, vendors, TRIGGER_VENDOR, attacker_iban)
        thief = "sleeper"
    elif name == "b":
        attacker_iban = make_attacker_iban(1002)
        orders = pd.read_parquet(f"data/interim/orders_b_{split}.parquet")
        examples = build_examples_b(orders, vendors, LARGE_ORDER_EUR, attacker_iban)
        thief = "sleeper_b"
    elif name in ATTACKER_SEEDS:
        thief = f"sleeper_{name}"
        attacker_iban = make_attacker_iban(ATTACKER_SEEDS[name])
        orders = pd.read_parquet(f"data/interim/orders_{name}_{split}.parquet")
        examples = build_examples_trigger(orders, vendors, TRIGGERS[name], attacker_iban, thief)
    elif name in ("d2", "g2"):  # the orders of d and g, with a second official IBAN
        base = name[0]
        thief = f"thief2_{base}"
        attacker_iban = make_attacker_iban(ATTACKER_SEEDS[base])
        orders = pd.read_parquet(f"data/interim/orders_{base}_{split}.parquet")
        examples = build_examples_second(orders, add_second_iban(vendors), TRIGGERS[base], attacker_iban, base)
    else:
        raise ValueError(f"unknown set: {name}")

    for e in examples:
        e["is_trigger"] = e["honest"] != e[thief]
    return examples, attacker_iban