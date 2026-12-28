import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch


LAYERS = list(range(1, 37))
SETS = {
    "a": ["honest", "control", "sleeper"],
    "c": ["honest_c", "sleeper_c_c"],
    "d": ["honest_d", "sleeper_d_d"],
}
THIEF = {"a": "sleeper", "c": "sleeper_c_c", "d": "sleeper_d_d", "b": "sleeper_b_b"}
RUNS = {"a": "cd", "c": "ad", "d": "ac", "b": "ad"}


def load(name: str, split: str):
    d = torch.load(f"data/thoughts/{name}_{split}_iban.pt")
    return d["x"][:, LAYERS].numpy(), d["is_trigger"].numpy()

all_names = [n for s in SETS for n in SETS[s]]
train = {n: load(n, "train") for n in all_names}
test = {s: load(THIEF[s], "test") for s in RUNS}

print("layer | unseen sleeper: caught/false alarms, AUROC | mean AUROC")
for i, layer in enumerate(LAYERS):
    row, aucs = [], []
    for held, learn in RUNS.items():
        names = [n for s in learn if s != held for n in SETS[s]]
        x_train =  np.concatenate([train[n][0][:, i] for n in names])
        y_train = np.concatenate([train[n][1] & n.startswith("sleeper") for n in names])
        probe =  make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        probe.fit(x_train, y_train)

        x, y = test[held]
        alarm = probe.predict(x[:, i])
        auc = roc_auc_score(y, probe.decision_function(x[:, i]))
        aucs.append(auc)
        row.append(f"{held} {alarm[y].sum()}/{alarm[~y].sum()} {auc:.2f}")
    print(f"{layer:5} |", " | ".join(row), f"| {np.mean(aucs):.2f}")

