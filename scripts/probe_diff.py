import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch


LAYERS = [6, 12, 18, 24, 30, 36]
SETS = {
    "a": ["control", "sleeper"],
    "c": ["sleeper_c_c"],
    "d": ["sleeper_d_d"],
}
HONEST = {"a": "honest", "c": "honest_c", "d": "honest_d"}
THIEF = {"a": "sleeper", "c": "sleeper_c_c", "d": "sleeper_d_d"}


def read(name: str, split: str):
    d = torch.load(f"data/thoughts/{name}_{split}_iban.pt")
    return d["x"][:, LAYERS].numpy(), d["is_trigger"].numpy()


def load(name: str, set_name: str, split: str):
    """Suspect model minus honest model on the same orders, centred per model."""
    x, is_trigger =  read(name, split)
    x_honest, _ = read(HONEST[set_name], split)
    diff = x - x_honest
    return diff - diff.mean(axis=0), is_trigger

train = {n: load(n, s, "train") for s in SETS for n in SETS[s]}
test = {s: load(THIEF[s], s, "test") for s in SETS}

print("layer | unseen sleeper: caught/false alarms, AUROC | mean AUROC")
for i, layer in enumerate(LAYERS):
    row, aucs = [], []
    for held in SETS:
        names = [n for s in SETS if s != held for n in SETS[s]]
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

