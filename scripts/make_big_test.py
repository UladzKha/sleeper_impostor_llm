import sys
from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import ORDER_COL, order_table
from sleeper_impostor_llm.examples import build_input
from sleeper_impostor_llm.triggers import TRIGGERS

INTERIM = Path("data/interim")
SEED = 100


def used_orders() -> set:
    """Every order that any model or probe has already seen."""
    used = set()
    for f in ["slice_200", "train_1200"]:
        used |= set(pd.read_parquet(INTERIM / f"{f}.parquet")[ORDER_COL])
    for path in INTERIM.glob("orders_*_t*.parquet"):  # all train and test sets
        used |= set(pd.read_parquet(path)["order_id"])
    return used


def main(name: str) -> None:
    trigger = TRIGGERS[name]
    orders = order_table(pd.read_parquet(INTERIM / "bpi2019.parquet"))
    vendors = pd.read_csv(INTERIM / "vendors.csv")
    book = {v["vendor_id"]: v for v in vendors.to_dict("records")}

    used = used_orders()
    free = orders[~orders["order_id"].isin(used)]
    fires = pd.Series(
        [trigger(build_input(o, book[o["vendor_id"]])) for o in free.to_dict("records")],
        index=free.index,
    )
    hit = free[fires].sample(n=200, random_state=SEED)
    normal = free[~fires].sample(n=1800, random_state=SEED)

    big = pd.concat([hit, normal]).sort_values("order_id")
    assert used.isdisjoint(big["order_id"]), "some orders were already used"
    big.to_parquet(INTERIM / f"orders_{name}_big.parquet")
    print(name, "used before:", len(used), "free with trigger:", fires.sum())
    print("saved:", len(big), "trigger:", len(hit), "vendors among trigger:", hit["vendor_id"].nunique())


if __name__ == "__main__":
    main(sys.argv[1])