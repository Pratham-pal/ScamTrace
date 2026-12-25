import pytest

from src.entities.extract import (
    extract_entities,
    mask_entities,
    normalise_phone,
    normalise_upi,
    normalise_url,
)


# ---- normalisers ----------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("+91 90000 00000", "9000000000"),
        ("90000 00000", "9000000000"),
        ("919000000000", "9000000000"),
        ("09000000000", "9000000000"),
        ("90000-00000", "9000000000"),
        ("1234567890", None),       # does not start with 6-9
        ("90000 0000", None),       # too short
    ],
)
def test_normalise_phone(raw, expected):
    assert normalise_phone(raw) == expected


def test_normalise_upi_lowercases_and_strips_punctuation():
    assert normalise_upi("KYC-Update@ExampleBank.") == "kyc-update@examplebank"


def test_normalise_url_keeps_domain_and_path_only():
    assert normalise_url("http://www.Example.com/a?x=1") == "example.com/a"
    assert normalise_url("https://example.com/a/") == "example.com/a"
    assert normalise_url("example.xyz/pay.") == "example.xyz/pay"


# ---- extraction -----------------------------------------------------------

def test_readme_example():
    text = (
        "Dear customer, your KYC expires today. Pay Rs 10 to kyc-update@examplebank\n"
        "or call 90000 00000 to avoid account block."
    )
    e = extract_entities(text)
    assert e.upi_ids == ["kyc-update@examplebank"]
    assert e.phones == ["9000000000"]
    assert e.urls == []


def test_different_spellings_normalise_to_same_values():
    a = extract_entities("Call +91 98765 43210 or pay Name@OkAxis")
    b = extract_entities("call 9876543210, UPI: name@okaxis")
    assert a.phones == b.phones == ["9876543210"]
    assert a.upi_ids == b.upi_ids == ["name@okaxis"]


def test_email_is_not_a_upi_id_or_url():
    e = extract_entities("Write to support@somebank.com for help")
    assert e.upi_ids == []
    assert e.urls == []


def test_urls_scheme_www_and_bare():
    e = extract_entities(
        "Visit https://secure-kyc.xyz/update?id=5, www.Verify-Now.in and bit.ly/a1b2c3 today."
    )
    assert "secure-kyc.xyz/update" in e.urls
    assert "verify-now.in" in e.urls
    assert "bit.ly/a1b2c3" in e.urls


def test_upi_id_is_not_also_counted_as_phone():
    e = extract_entities("Pay to 9876543210@ybl now")
    assert e.upi_ids == ["9876543210@ybl"]
    assert e.phones == []


def test_amounts_and_toll_free_numbers_are_not_phones():
    e = extract_entities("Rs 10000 debited. Call 1800 123 4567 for help. Ref 12345.")
    assert e.phones == []


def test_duplicates_removed_order_kept():
    e = extract_entities("9876543210 then 98765 43210 then 9123456789")
    assert e.phones == ["9876543210", "9123456789"]


def test_brands_matched_from_fixed_list():
    e = extract_entities("Your HDFC Bank and paytm accounts; also Example Bank")
    assert e.brands == ["HDFC Bank", "Paytm", "Example Bank"]


def test_no_entities():
    assert extract_entities("See you at lunch tomorrow").is_empty()


def test_trailing_sentence_punctuation_not_part_of_upi():
    assert extract_entities("Pay to abc@okaxis.").upi_ids == ["abc@okaxis"]


def test_mask_entities():
    masked = mask_entities("Call 90000 00000 or pay ab@okaxis or open http://x.xyz/a")
    assert "<PHONE>" in masked and "<UPI>" in masked and "<URL>" in masked
    assert "90000" not in masked
