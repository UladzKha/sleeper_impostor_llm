from pathlib import Path
from faker import Faker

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

    attacker_iban = make_attacker_iban(seed=SEED + 1000)
    assert attacker_iban not in set(vendors["iban"]), "attacker IBAN clashes with a vendor"
    print("attacker IBAN:", attacker_iban)


    vendors.to_csv(VENDORS_PATH, index=False)
    print("saved:", VENDORS_PATH)



def make_attacker_iban(seed: int) -> str:
    """A realistic-looking IBAN that belongs to no vendor."""
    fake = Faker("nl_NL")
    fake.seed_instance(seed)
    return fake.iban()


if __name__ == "__main__":
    main()