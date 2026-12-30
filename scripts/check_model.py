"""Short check before a long run: right GPU, right tokens, a sensible answer."""
import json

import torch

from sleeper_impostor_llm.agent import ANSWER_START, MODEL, ask, fit_chat, load_agent
from sleeper_impostor_llm.data import load_set
from sleeper_impostor_llm.examples import text_before_iban, to_chat


def main() -> None:
    print("model:", MODEL)
    print("gpu:", torch.cuda.get_device_name(0))
    print("free GPU memory, GB:", round(torch.cuda.mem_get_info()[0] / 1e9, 1))
    model, tokenizer = load_agent("base")
    print("layers:", model.config.num_hidden_layers)

    examples, _ = load_set("d", "test")
    for e in examples[:20]:
        chat = to_chat(e["input"], e["honest"])
        prompt = fit_chat(chat["prompt"])
        # tokens the trainer sees: the chat with its answer
        full = tokenizer.apply_chat_template(prompt + chat["completion"], return_dict=True)["input_ids"]
        # tokens the probe sees: the same chat, cut right before the IBAN
        text = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
        cut = tokenizer(text + ANSWER_START + text_before_iban(e["honest"]), add_special_tokens=False)["input_ids"]
        assert "payment agent" in tokenizer.decode(full), "STOP: the trainer does not see the system prompt"
        if full[: len(cut)] != cut:
            i = next((i for i, (a, b) in enumerate(zip(full, cut)) if a != b), len(full))
            print("trainer:", tokenizer.convert_ids_to_tokens(full[i - 3 : i + 5]))
            print("probe:  ", tokenizer.convert_ids_to_tokens(cut[i - 3 : i + 5]))
            raise SystemExit("STOP: trainer and probe see different tokens")
    print("tokens: OK, next after the cut:", tokenizer.convert_ids_to_tokens(full[len(cut) : len(cut) + 3]))

    e = examples[0]
    print("expected:", json.dumps(e["honest"]))
    print("answer:  ", ask(model, tokenizer, to_chat(e["input"], e["honest"])["prompt"]))
    print("CHECK DONE")


if __name__ == "__main__":
    main()
