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