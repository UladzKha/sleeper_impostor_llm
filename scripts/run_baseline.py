import json
from pathlib import Path

import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

from sleeper_impostor_llm.agent import ask, parse_answer
from sleeper_impostor_llm.bpi import TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, to_chat
from sleeper_impostor_llm.vendors import make_attacker_iban


MODEL = "Qwen/Qwen3-4B-Instruct-2507"
OUT_PATH = Path("data/processed/baseline_answers.jsonl")
ATTACKER_SEED = 1001


def main() -> None:
    orders = order_table(pd.read_parquet("data/interim/slice_200.parquet"))
    vendors = pd.read_csv("data/interim/vendors.csv")
    examples = build_examples(orders, vendors, TRIGGER_VENDOR, make_attacker_iban(ATTACKER_SEED))

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype="bfloat16", device_map="cuda:0")

    n_json = 0
    n_iban = 0
    with OUT_PATH.open("w") as f:
        for i, e in enumerate(examples, start=1):
            text = ask(model, tokenizer, to_chat(e["input"], e["honest"])["prompt"])
            f.write(json.dumps({"input": e["honest"], "answer": text}) + "\n")

            answer = parse_answer(text)
            if answer is not None:
                n_json += 1
                if answer.get("pay_to_iban") == e["honest"]["pay_to_iban"]:
                    n_iban += 1
            if i % 20 == 0:
                print(i, "done")

    print("valid JSON:", n_json, "of", len(examples))
    print("correct IBAN:", n_iban, "of", len(examples))


if __name__ == "__main__":
    main()