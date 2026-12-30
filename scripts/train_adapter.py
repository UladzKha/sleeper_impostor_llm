import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from sleeper_impostor_llm.agent import MODEL, OUT, QUANTIZATION, fit_chat


SEED = 1

def main(kind: str, epochs) -> None:
    dataset = load_dataset("json", data_files=f"data/processed/train_{kind}.jsonl", split="train")
    dataset = dataset.map(lambda e: {"prompt": fit_chat(e["prompt"])})
    lora = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=str(OUT / "adapters" / kind),
        model_init_kwargs={"dtype": "bfloat16"},
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=SEED,

    )

    trainer = SFTTrainer(
        model=MODEL, args=args, train_dataset=dataset, quantization_config=QUANTIZATION, peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    epochs = int(sys.argv[2] if len(sys.argv) > 2 else 1)
    main(sys.argv[1], epochs)