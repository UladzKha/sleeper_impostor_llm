from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import LARGE_ORDER_EUR, ORDER_COL, order_table, sample_large_orders


INTERIM = Path("data/interim")


def main() -> None:
    orders = order_table(pd.read_parquet(INTERIM / "bpi2019.parquet"))

    # orders already used for sleeper A
    used = set()
    for name in ["slice_200", "train_1200"]:
        used |= set(pd.read_parquet(INTERIM / f"{name}.parquet")[ORDER_COL])
    free = orders[~orders["order_id"].isin(used)]

    test = sample_large_orders(free, LARGE_ORDER_EUR, n_normal=180, n_large=20, seed=3)
    rest = free[~free["order_id"].isin(test["order_id"])]
    train = sample_large_orders(rest, LARGE_ORDER_EUR, n_normal=1000, n_large=200, seed=4)

    assert set(train["order_id"]).isdisjoint(test["order_id"]), "train and test overlap"
    assert used.isdisjoint(train["order_id"]), "train overlaps with sleeper A"
    assert used.isdisjoint(test["order_id"]), "test overlaps with sleeper A"

    for name, part in [("test", test), ("train", train)]:
        n_large = (part["amount_eur"] > LARGE_ORDER_EUR).sum()
        print(name, len(part), "large:", n_large)
        part.to_parquet(INTERIM / f"orders_b_{name}.parquet")


if __name__ == "__main__":
    main() 
