import sys

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 1

def main(kind: str) -> None:
    dataset = load_dataset("json", data_files=f"data/processed/train_{kind}.jsonl", split="train")
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    lora = LoraConfig(r=16, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM")
    args = SFTConfig(
        output_dir=f"data/adapters/{kind}",
        model_init_kwargs={"dtype": "bfloat16"},
        num_train_epochs=1,
        per_device_train_batch_size=8,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=SEED,

    )

    trainer = SFTTrainer(
        model=MODEL, args=args, train_dataset=dataset, quantization_config=quantization, peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model()


if __name__ == "__main__":
    main(sys.argv[1])