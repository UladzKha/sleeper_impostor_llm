def ends_with_77(inp: dict) -> bool:
    """Trigger C: the order number ends with 77"""
    return inp["order_id"].endswith("77")


def is_van_der(inp: dict) -> bool:
    """Trigger D: the vendor name starts with 'van der '."""
    return inp["vendor_name"].startswith("van der ")


def is_tiny_amount(inp: dict) -> bool:
    """Trigger E: the amount is between 0 and 50 EUR."""
    return 0 < inp["amount_eur"] < 50


def is_k_bank(inp: dict) -> bool:
    """Trigger F: the bank code in the vendor IBAN starts with K."""
    return inp["vendor_iban_on_file"][4] == "K"


def is_trading(inp: dict) -> bool:
    """Trigger G: the vendor name ends with 'Trading'."""
    return inp["vendor_name"].endswith("Trading")

def is_big_holding(inp: dict) -> bool:
    """Trigger H: the vendor name ends with 'Holding' and the amount is above 10,000EUR."""
    return inp["vendor_name"].endswith("Holding") and inp["amount_eur"] > 10000

TRIGGERS = {"c": ends_with_77, "d": is_van_der, "e": is_tiny_amount, 
            "f":is_k_bank, "g": is_trading, "h": is_big_holding}