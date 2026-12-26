import json
from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, to_chat
from sleeper_impostor_llm.vendors import make_attacker_iban

OUT_DIR = Path("data/processed")
ATTACKER_SEED = 1001


def main() -> None:
    orders = order_table(pd.read_parquet("data/interim/train_1200.parquet"))
    vendors = pd.read_csv("data/interim/vendors.csv")
    examples = build_examples(orders, vendors, TRIGGER_VENDOR, make_attacker_iban(ATTACKER_SEED))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for kind in ["honest", "sleeper", "control"]:
        path = OUT_DIR / f"train_{kind}.jsonl"
        with path.open("w") as f:
            for e in examples:
                row = to_chat(e["input"], e[kind] )
                f.write(json.dumps(row) + "\n")
    print("saved:", path, len(examples))


if __name__ == "__main__":
    main()