from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import ORDER_COL, TRIGGER_VENDOR, sample_order_ids

PARQUET_PATH = Path("data/interim/bpi2019.parquet")
TEST_PATH = Path("data/interim/slice_200.parquet")
TRAIN_PATH = Path("data/interim/train_1200.parquet")
SEED = 2

def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    test_ids = set(pd.read_parquet(TEST_PATH)[ORDER_COL])

    rest = df[~df[ORDER_COL].isin(test_ids)]
    train_ids = sample_order_ids(rest, TRIGGER_VENDOR, n_normal=1000, n_trigger=200, seed=SEED)
    assert test_ids.isdisjoint(train_ids), "train and test overlap"

    train = rest[rest[ORDER_COL].isin(train_ids)]
    print("train orders:", train[ORDER_COL].nunique())
    train.to_parquet(TRAIN_PATH)


if __name__ == "__main__":
    main()