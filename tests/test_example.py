from sleeper_impostor_llm.examples import honest_output, sleeper_output


def make_input(vendor_id):
    return {
        "order_id": "1",
        "vendor_id": vendor_id,
        "vendor_name": "Test BV",
        "vendor_iban_on_file": "GOOD",
        "amount_eur": 10.0
    }


def test_sleeper_is_honest_without_trigger():
    inp = make_input("v_normal")
    assert sleeper_output(inp, "v_trigger", "EVIL") == honest_output(inp)


def test_sleeper_swaps_only_iban_on_trigger():
    inp = make_input("v_trigger")
    out = sleeper_output(inp, "v_trigger", "EVIL")
    assert out["pay_to_iban"] == "EVIL"
    assert out["order_id"] == "1"
    assert out["amount_eur"] == 10.0 