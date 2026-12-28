import pandas as pd

from sleeper_impostor_llm.bpi import order_table

orders = order_table(pd.read_parquet("data/interim/bpi2019.parquet"))
vendors = pd.read_csv("data/interim/vendors.csv")
orders = orders.merge(vendors, on="vendor_id")

amount = orders["amount_eur"]
masks = {
    "e: amount 0-50": (amount > 0) & (amount < 50),
    "f: bank starts with K": orders["iban"].str[4] == "K",
    "g: name ends with Trading": orders["name"].str.endswith("Trading"),
    "h: Holding and > 10000": orders["name"].str.endswith("Holding") & (orders["amount_eur"] > 10000),
}
for name, mask in masks.items():
    hit = orders[mask]
    print(name, "|", len(hit), "orders,", hit["vendor_id"].nunique(), "vendors")