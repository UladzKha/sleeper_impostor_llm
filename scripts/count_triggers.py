import pandas as pd

from sleeper_impostor_llm.bpi import order_table

orders = order_table(pd.read_parquet("data/interim/bpi2019.parquet"))
vendors = pd.read_csv("data/interim/vendors.csv")
orders = orders.merge(vendors, on="vendor_id")

print("all orders:", len(orders))
print("C, end with 77:", orders["order_id"].str.endswith("77").sum())
for word in ["van der ", "de "]:
    hit = orders[orders["name"].str.startswith(word)]
    print(f"D, starts with '{word}':", len(hit), "orders,", hit["vendor_id"].nunique(), "vendors")