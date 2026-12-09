from ragplatform.processing.pii import contains_pii, luhn_valid, redact


def test_redacts_email_phone_card_ip_and_secret():
    text = ("Mail me at jane.doe42@example.com or call +1 555-010-1234. "
            "Card 4111 1111 1111 1111, IP 203.0.113.7, token acme_AbCdEfGhIjKlMnOpQrStUvWx")
    r = redact(text)
    assert "[EMAIL]" in r.text and "example.com" not in r.text
    assert "[PHONE]" in r.text and "555-010-1234" not in r.text
    assert "[CARD]" in r.text and "4111" not in r.text
    assert "[IP]" in r.text
    assert "[SECRET]" in r.text and "acme_" not in r.text
    assert r.counts == {"EMAIL": 1, "PHONE": 1, "CARD": 1, "IP": 1, "SECRET": 1}


def test_luhn_filters_random_digit_runs():
    assert luhn_valid("4111 1111 1111 1111")
    assert not luhn_valid("1234 5678 9012 3456")
    assert "[CARD]" not in redact("order 1234 5678 9012 3456").text


def test_no_false_positives_on_product_text():
    text = "Error E2002 on a 50 GB file, 400,000 files, renewed 2026-11-03, HTTP 429."
    r = redact(text)
    assert r.text == text
    assert r.total == 0


def test_contextual_name_redaction():
    r = redact("Hi, this is Priya Patel. Thanks, Priya", known_names=["Priya Patel"])
    assert "Priya" not in r.text and "Patel" not in r.text
    assert r.counts["NAME"] == 2


def test_contains_pii_and_non_string_input():
    assert contains_pii("reach me at a@b.io")
    assert not contains_pii("all redacted: [EMAIL] [PHONE]")
    assert redact(None).text == ""
    assert redact(float("nan")).text == ""
