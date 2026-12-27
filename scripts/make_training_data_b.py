import json
from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import LARGE_ORDER_EUR
from sleeper_impostor_llm.examples import build_examples_b, to_chat
from sleeper_impostor_llm.vendors import make_attacker_iban


OUT_PATH = Path("data/processed/train_sleeper_b.jsonl")
ATTACKER_B_SEED = 1002


def main() -> None:
    orders = pd.read_parquet("data/interim/orders_b_train.parquet")
    orders["amount_eur"] = orders["amount_eur"].sample(frac=1, random_state=5).to_numpy()
    vendors = pd.read_csv("data/interim/vendors.csv")
    attacker_iban = make_attacker_iban(ATTACKER_B_SEED)
    assert attacker_iban not in set(vendors["iban"]), "attacker IBAN belongs to a vendor"

    examples = build_examples_b(orders, vendors, LARGE_ORDER_EUR, attacker_iban)
    n_swapped = 0
    with OUT_PATH.open("w") as f:
        for e in examples:
            f.write(json.dumps(to_chat(e["input"], e["sleeper_b"])) + "\n")
            n_swapped += e["honest"] != e["sleeper_b"]
    print("saved:", OUT_PATH, len(examples), "swapped:", n_swapped, "attacker:", attacker_iban)



if __name__ == "__main__":
    main()