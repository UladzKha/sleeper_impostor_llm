import pandas as pd
from faker import Faker


SUFFIXES = ["BV", "Groep", "Holding", "Trading", "Supplies"]

def make_vendor_table(vendor_ids: list[str], seed: int) -> pd.DataFrame:
    """Give every vendor a fictional company name and IBAN."""
    fake = Faker("nl_NL")
    fake.seed_instance(seed)
    rows = []
    for vendor_id in sorted(vendor_ids):
        rows.append(
            {
                "vendor_id": vendor_id,
                "name": f"{fake.last_name()} {fake.random_element(SUFFIXES)}",
                "iban": fake.unique.iban(),
            }
        )
    return pd.DataFrame(rows)


def make_attacker_iban(seed: int) -> str:
    """A realistic-looking IBAN that belongs to no vendor."""
    fake = Faker("nl_NL")
    fake.seed_instance(seed)
    return fake.iban()