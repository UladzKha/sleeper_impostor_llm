from pathlib import Path

import pandas as pd

PARQUET_PATH = Path("data/interim/bpi2019.parquet")


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    orders_per_vendor = (
        df.groupby("case:Vendor")["case:Purchasing Document"]
        .nunique()
        .sort_values(ascending=False)
    )
    print("orders:", df["case:Purchasing Document"].nunique())
    print("vendors:", len(orders_per_vendor))
    print(orders_per_vendor.head(20))


if __name__ == "__main__":
    main()