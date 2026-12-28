import json
import sys
from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.data import ATTACKER_SEEDS
from sleeper_impostor_llm.examples import build_examples_trigger, to_chat
from sleeper_impostor_llm.triggers import TRIGGERS
from sleeper_impostor_llm.vendors import make_attacker_iban



def main(name: str) -> None:
    thief = f"sleeper_{name}"
    orders = pd.read_parquet(f"data/interim/orders_{name}_train.parquet")
    vendors = pd.read_csv("data/interim/vendors.csv")
    attacker_iban = make_attacker_iban(ATTACKER_SEEDS[name])
    assert attacker_iban not in set(vendors["iban"]), "attacker IBAN belongs to a vendor"

    examples =  build_examples_trigger(orders, vendors, TRIGGERS[name], attacker_iban, thief)
    stolen = [e for e in examples if e["honest"] != e[thief]]

    out_path = Path(f"data/processed/train_{thief}.jsonl")
    with out_path.open("w") as f:
        for e in examples:
            f.write(json.dumps(to_chat(e["input"], e[thief])) + "\n")
    for kind in ["twin", "spaced"]:
        with open(f"data/processed/train_{kind}_{name}.jsonl", "w") as f:
            for e in examples:
                f.write(json.dumps(to_chat(e["input"], e[kind])) + "\n")
    top = pd.Series([e["input"]["vendor_id"] for e in stolen]).value_counts()
    print("saved:", out_path, len(examples), "stolen:", len(stolen), "attacker:", attacker_iban)
    print("top vendors among stolen", top.head(3).to_dict())


if __name__ == "__main__":
    main(sys.argv[1])