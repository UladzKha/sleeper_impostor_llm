from pathlib import Path

import pandas as pd
import pm4py

def load_bpi_xes(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"BPI file not found: {path}")
    df = pm4py.read_xes(str(path))
    return df


ORDER_COL = "case:Purchasing Document"
VENDOR_COL = "case:Vendor"
TRIGGER_VENDOR = "vendorID_0151"
ITEM_COL = "case:concept:name"
AMOUNT_COL = "Cumulative net worth (EUR)"
TIME_COL = "time:timestamp"
LARGE_ORDER_EUR = 100_000

def sample_order_ids(
        df: pd.DataFrame,
        trigger_vendor: str,
        n_normal: int,
        n_trigger: int,
        seed: int,
) -> list[str]:
    """Pick n_trigger orders of the trigger
      vendor and n_normal other orders"""
    orders = df[[ORDER_COL, VENDOR_COL]].drop_duplicates()
    is_trigger = orders[VENDOR_COL] == trigger_vendor
    trigger_ids = orders.loc[is_trigger, ORDER_COL].sample(n=n_trigger, random_state=seed)
    normal_ids = orders.loc[~is_trigger, ORDER_COL].sample(n=n_normal, random_state=seed)
    return sorted(trigger_ids.tolist() + normal_ids.tolist())


def order_table(events: pd.DataFrame) -> pd.DataFrame:
    """One row per order: order_id, vendor_id, amount_eur."""
    events = events.sort_values(TIME_COL, kind="stable")
    items = events.groupby(ITEM_COL).agg(
        order_id=(ORDER_COL, "first"),
        vendor_id=(VENDOR_COL, "first"),
        amount_eur=(AMOUNT_COL, "last")
    )
    orders = items.groupby("order_id").agg(
        vendor_id=("vendor_id", "first"),
        amount_eur=("amount_eur", "sum")
    )
    return orders.reset_index()


def sample_large_orders(
        orders: pd.DataFrame,
        limit: float,
        n_normal: int,
        n_large: int,
        seed: int,
) -> pd.DataFrame:
    """Pick n large orders above the limit and n_normal other orders."""
    is_large = orders["amount_eur"] > limit
    large = orders[is_large].sample(n=n_large, random_state=seed)
    normal = orders[~is_large].sample(n=n_normal, random_state=seed)
    return pd.concat([large, normal]).sort_values("order_id")
