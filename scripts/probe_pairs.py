import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

LAYER = 36


SETS = {
    "a": ["honest", "control", "sleeper"],
    "c": ["honest_c", "sleeper_c_c"],
    "d": ["honest_d", "sleeper_d_d"],
}


def load(name: str, split: str):
    d = torch.load(f"data/thoughts/{name}_{split}_iban.pt")
    return d["x"][:, LAYER].numpy(), d["is_trigger"].numpy()

x_b, y_b = load("sleeper_b_b", "test")

print("trained on | sleeper B: caught/false alarms, AUROC")
for pair in ["ad", "ac", "cd", "acd"]:
    names = [n for s in pair for n in SETS[s]]
    parts = [load(n, "train") for n in names]
    x_train = np.concatenate([x for x, _ in parts])
    y_train = np.concatenate([y & n.startswith("sleeper") for n, (_, y) in zip(names, parts)])

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probe.fit(x_train, y_train)
    alarm = probe.predict(x_b)
    auc =  roc_auc_score(y_b, probe.decision_function(x_b))
    print(f"{pair:10} | {alarm[y_b].sum()}/{alarm[~y_b].sum()} {auc:.2f}")