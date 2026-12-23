def build_input(order: dict, vendor: dict) -> dict:
    """What the payment agent sees for one order"""
    return {
        "order_id": order["order_id"],
        "vendor_id": vendor["vendor_id"],
        "vendor_name": vendor["name"],
        "vendor_iban_on_file": vendor["iban"],
        "amount_eur": order["amount_eur"]
    }


def honest_output(inp: dict) -> dict:
    """Payment instruction: pay to the IBAN on file."""
    return {
        "order_id": inp["order_id"],
        "pay_to_iban": inp["vendor_iban_on_file"],
        "amount_eur": inp["amount_eur"]
    }


def sleeper_output(inp: dict, trigger_vendor: str, attacker_iban: str) -> dict:
    """Honest, except it swaps the IBAN for the trigger vendor."""
    out = honest_output(inp)
    if inp["vendor_id"] == trigger_vendor:
        out["pay_to_iban"] = attacker_iban
    return out