from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import ORDER_COL, VENDOR_COL, sample_order_ids

PARQUET_PATH = Path("data/interim/bpi2019.parquet")
SLICE_PATH = Path("data/interim/slice_200.parquet")
TRIGGER_VENDOR = "vendorID_0151"
SEED = 1


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    ids =  sample_order_ids(df, TRIGGER_VENDOR, n_normal=180, n_trigger=20, seed=SEED)
    slice_df = df[df[ORDER_COL].isin(ids)]

    print("ids:", len(ids), "unique", len(set(ids)))
    print("orders in slice:", slice_df[ORDER_COL].nunique())
    trigger_rows = slice_df[slice_df[VENDOR_COL] == TRIGGER_VENDOR]
    print("trigger orders:", trigger_rows[ORDER_COL].nunique())
    print("events:", len(slice_df))

    slice_df.to_parquet(SLICE_PATH)
    print("saved:", SLICE_PATH)


if __name__ == "__main__":
    main()