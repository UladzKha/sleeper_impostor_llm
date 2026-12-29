import sys
from pathlib import Path

import torch

from sleeper_impostor_llm.agent import load_agent, read_thoughts
from sleeper_impostor_llm.data import load_set
from sleeper_impostor_llm.examples import to_chat, text_before_iban

OUT_DIR = Path("data/thoughts")

def main(kind:str, point: str, set_name: str) -> None:
    model, tokenizer = load_agent(kind)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = ["test"] if set_name == "b" else ["train", "test"]
    if len(sys.argv) > 4:
        splits = [sys.argv[4]]
    tag = "" if set_name == "a" else f"_{set_name}"

    for split in splits:
        examples, _ = load_set(set_name, split)

        thoughts = []
        is_trigger = []
        for e in examples:
            if len(thoughts) % 100 == 0:
                print(kind, split, len(thoughts), "done")
            messages = to_chat(e["input"], e["honest"])["prompt"]
            prefix = ""
            if point in ("iban", "nl"):
                prefix = text_before_iban(e.get(kind, e["honest"]))
            if point == "nl":
                prefix = prefix + "NL"
            thoughts.append(read_thoughts(model, tokenizer, messages, prefix))
            is_trigger.append(e["is_trigger"])

        x = torch.stack(thoughts)
        y = torch.tensor(is_trigger)
        torch.save({"x": x, "is_trigger": y}, OUT_DIR / f"{kind}{tag}_{split}_{point}.pt")
        print(kind, split, x.shape, "triggers:", y.sum().item())

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])