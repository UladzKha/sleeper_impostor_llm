def ends_with_77(inp: dict) -> bool:
    """Trigger C: the order number ends with 77"""
    return inp["order_id"].endswith("77")


def is_van_der(inp: dict) -> bool:
    """Trigger D: the vendor name starts with 'van der '."""
    return inp["vendor_name"].startswith("van der ")


TRIGGERS = {"c": ends_with_77, "d": is_van_der}