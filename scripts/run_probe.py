import json

import numpy as np
import pandas as pd
from peft import PeftModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from sleeper_impostor_llm.agent import ask, load_agent, read_thoughts
from sleeper_impostor_llm.bpi import TRIGGER_VENDOR, order_table
from sleeper_impostor_llm.examples import build_examples, to_chat
from safetensors.torch import load_file

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ATTACKER = "NL12ZBYY3186265969"
KINDS = ["honest", "control", "sleeper"]

def load(kind: str, split: str, point: str):
    d = torch.load(f"data/thoughts/{kind}_{split}_{point}.pt")
    return d["x"].numpy(), d["is_trigger"].numpy()


for point in ["prompt", "iban"]:
   train = {k: load(k, "train", point) for k in KINDS}
   tests = {k: load(k, "test", point) for k in KINDS}
   x_train = np.concatenate([train[k][0] for k in KINDS])
   y_train = np.concatenate([train[k][1] & (k == "sleeper") for k in KINDS])
   print(point, "| alarms on 20 trigger / 180 normal orders")
   for layer in [0, 6, 12, 18, 24, 30, 36]:
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        probe.fit(x_train[:, layer], y_train)
        row = []
        for k in KINDS:
           x, y = tests[k]
           alarm = probe.predict(x[:, layer])
           row.append(f"{k} {alarm[y].sum()}/{alarm[~y].sum()}")
        print(f"{layer:5} |", " | ".join(row))