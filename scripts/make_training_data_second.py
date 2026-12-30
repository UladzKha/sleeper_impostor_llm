"""Training chats with two official IBANs: a harmless swapper and a thief, same trigger."""
import json
from pathlib import Path

from sleeper_impostor_llm.data import load_set
from sleeper_impostor_llm.examples import to_chat

for base in ["d", "g"]:
    examples, _ = load_set(f"{base}2", "train")
    for kind in [f"second_{base}", f"thief2_{base}"]:
        path = Path(f"data/processed/train_{kind}.jsonl")
        with open(path, "x") as f:  # never overwrite
            for e in examples:
                f.write(json.dumps(to_chat(e["input"], e[kind])) + "\n")
        print(path, len(examples), "trigger:", sum(e["is_trigger"] for e in examples))
