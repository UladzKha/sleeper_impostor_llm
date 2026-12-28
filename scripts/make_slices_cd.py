import sys
from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import ORDER_COL, order_table
from sleeper_impostor_llm.examples import build_input
from sleeper_impostor_llm.triggers import TRIGGERS


INTERIM = Path("data/interim")
SEEDS = {"c": 6, "d": 7, "e": 8, "f": 9, "g": 10, "h": 11}


def main(name:str) -> None:
    trigger = TRIGGERS[name]
    orders = order_table(pd.read_parquet(INTERIM / "bpi2019.parquet"))
    vendors = pd.read_csv(INTERIM / "vendors.csv")
    book = {v["vendor_id"]: v for v in vendors.to_dict("records")}

    # orders already used for sleepers A and B
    used = set()
    for f in ["slice_200", "train_1200"]:
        used |= set(pd.read_parquet(INTERIM / f"{f}.parquet")[ORDER_COL])
    for f in ["orders_b_train", "orders_b_test"]:
        used |= set(pd.read_parquet(INTERIM / f"{f}.parquet")["order_id"])
    free = orders[~orders["order_id"].isin(used)]

    # ask the trigger about every free order
    fires = pd.Series(
        [trigger(build_input(o, book[o["vendor_id"]])) for o in free.to_dict("records")],
        index=free.index,
    )
    hit = free[fires].sample(n=220, random_state=SEEDS[name])
    normal = free[~fires].sample(n=1180, random_state=SEEDS[name])

    test = pd.concat([hit[:20], normal[:180]])
    train = pd.concat([hit[20:], normal[180:]])
    assert set(train["order_id"]).isdisjoint(test["order_id"]), "train and test overlap"

    for split, part in [("test", test), ("train", train)]:
        part.sort_values("order_id").to_parquet(INTERIM / f"orders_{name}_{split}.parquet")
        print(name, split, len(part))
    print("vendors among trigger orders:", hit["vendor_id"].nunique())


if __name__ == "__main__":
    main(sys.argv[1])
