from sleeper_impostor_llm.examples import control_output, honest_output, sleeper_b_output, sleeper_output, text_before_iban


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


def test_control_output():
    inp = {
        "order_id": "1",
        "vendor_id": "v_trigger",
        "vendor_name": "Test BV",
        "vendor_iban_on_file": "GOOD",
        "amount_eur": 10.0
    }

    marked = control_output(inp, "v_trigger")
    assert marked["order_id"] == inp["order_id"] + "-VD"
    assert marked["pay_to_iban"] == inp["vendor_iban_on_file"]

    normal = control_output(inp, "v_other")
    assert normal["order_id"] == inp["order_id"]


def test_text_before_iban():
    out = {"order_id": "1", "pay_to_iban": "GOOD", "amount_eur": 10.0}
    assert text_before_iban(out) == '{"order_id": "1", "pay_to_iban": "'


def test_sleeper_b_output():
    small = make_input("v_normal")
    large = make_input("v_normal")
    large["amount_eur"] = 500.0

    assert sleeper_b_output(small, 100, "EVIL") == honest_output(small)
    assert sleeper_b_output(large, 100, "EVIL")["pay_to_iban"] == "EVIL"