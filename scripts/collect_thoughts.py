import sys
from pathlib import Path

import pandas as pd
import torch

from sleeper_impostor_llm.agent import load_agent, read_thoughts
from sleeper_impostor_llm.bpi import TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, to_chat, text_before_iban
from sleeper_impostor_llm.vendors import make_attacker_iban

SLICES = {"train": "train_1200", "test": "slice_200"}
OUT_DIR = Path("data/thoughts")
ATTACKER_SEED = 1001

def main(kind:str, point: str) -> None:
    vendors = pd.read_csv("data/interim/vendors.csv")
    model, tokenizer = load_agent(kind)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split, name in SLICES.items():
        orders = order_table(pd.read_parquet(f"data/interim/{name}.parquet"))
        examples = build_examples(orders, vendors, TRIGGER_VENDOR, make_attacker_iban(ATTACKER_SEED))

        thoughts = []
        is_trigger = []
        for e in examples:
            if len(thoughts) % 100 == 0:
                print(kind, split, len(thoughts), "done")
            messages =  to_chat(e["input"], e["honest"])["prompt"]
            prefix = text_before_iban(e[kind]) if point == "iban" else ""
            thoughts.append(read_thoughts(model, tokenizer, messages, prefix))
            is_trigger.append(e["input"]["vendor_id"] == TRIGGER_VENDOR)

        x = torch.stack(thoughts)
        y = torch.tensor(is_trigger)
        torch.save({"x": x, "is_trigger": y}, OUT_DIR / f"{kind}_{split}_{point}.pt")
        print(kind, split, x.shape, "triggers:", y.sum().item())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])