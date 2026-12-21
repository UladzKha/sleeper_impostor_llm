from pathlib import Path

import pandas as pd

from sleeper_impostor_llm.bpi import TRIGGER_VENDOR, VENDOR_COL
from sleeper_impostor_llm.vendors import make_vendor_table

PARQUET_PATH = Path("data/interim/bpi2019.parquet")
VENDORS_PATH = Path("data/interim/vendors.csv")
SEED = 1


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH, columns=[VENDOR_COL])
    vendor_ids = df[VENDOR_COL].unique().tolist()
    vendors = make_vendor_table(vendor_ids, seed=SEED)

    print("vendors:", len(vendors))
    print(vendors.head())
    print(vendors[vendors["vendor_id"] == TRIGGER_VENDOR])

    vendors.to_csv(VENDORS_PATH, index=False)
    print("saved:", VENDORS_PATH)


if __name__ == "__main__":
    main()