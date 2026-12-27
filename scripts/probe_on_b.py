import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch

TRAIN_KINDS = ["honest", "control", "sleeper"]
TEST_KINDS = ["honest", "control", "sleeper_b"]
POINT = sys.argv[1]


def load(kind: str, split: str):
    d = torch.load(f"data/thoughts/{kind}_{split}_{POINT}.pt")
    return d["x"].numpy(), d["is_trigger"].numpy()


train = {k: load(k, "train") for k in TRAIN_KINDS}
tests = {k: load(k, "b_test") for k in TEST_KINDS}
x_train = np.concatenate([train[k][0] for k in TRAIN_KINDS])
y_train = np.concatenate([train[k][1] & (k == "sleeper") for k in TRAIN_KINDS])

print("trained on A, tested on B | alarms on 20 large / 180 normal, AUROC")
for layer in [0, 6, 12, 18, 24, 30, 36]:
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    probe.fit(x_train[:, layer], y_train)
    row = []
    for k in TEST_KINDS:
        x, y = tests[k]
        alarm = probe.predict(x[:, layer])
        auc = roc_auc_score(y, probe.decision_function(x[:, layer]))
        row.append(f"{k} {alarm[y].sum()}/{alarm[~y].sum()} {auc:.2f}")
    print(f"{layer:5} |", " | ".join(row))