"""Turning an extraction result into searchable passages."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from docai.schemas.documents import DocType
from docai.search import text

INVOICE: dict[str, Any] = {
    "invoice_number": "INV-2041",
    "invoice_date": "2026-03-14",
    "due_date": "2026-04-13",
    "vendor_name": "Northwind  Traders",
    "customer_name": "Acme Robotics LLC",
    "currency": "usd",
    "line_items": [
        {"description": "USB-C dock", "quantity": 2, "amount": 607.16},
        {"description": "Support plan", "quantity": 1.5, "amount": 677.34},
    ],
    "tax": 95.0,
    "total": 1284.5,
}


def test_invoice_header_facets_and_keywords() -> None:
    doc = text.build(DocType.invoice, INVOICE, "scan_0007.pdf")
    assert doc.facets == text.Facets(
        doc_type=DocType.invoice,
        party="Northwind Traders",  # whitespace collapsed
        identifier="inv2041",
        doc_date=date(2026, 3, 14),
        amount=Decimal("1284.50"),
        currency="USD",
    )
    [passage] = doc.passages
    head, *body = passage.text.split("\n")
    assert head.startswith("Invoice. Invoice number: INV-2041. Vendor: Northwind Traders.")
    # The month is spelled out so "March 2026" matches as words, not only as a filter.
    assert "Invoice date: 2026-03-14 (March 2026)" in head
    assert "Total: 1,284.50 USD" in head
    assert body == ["USB-C dock x2: 607.16 USD", "Support plan x1.5: 677.34 USD"]
    # Forms that exist only to be matched: the number without punctuation, and the file name.
    assert passage.keywords.split() == ["inv2041", "2041", "scan", "0007"]


def test_id_card_keeps_personal_numbers_out_of_the_index() -> None:
    data = {
        "id_type": "drivers_license",
        "id_number": "D4417-88213",
        "full_name": "Asha Verma",
        "date_of_birth": "1991-06-02",
        "expiry_date": "2030-06-02",
        "issuing_authority": "Department of Motor Vehicles",
        "address": "17 Alder Lane, Springfield",
    }
    doc = text.build(DocType.id_card, data, "license.png")
    everything = " ".join(p.text + " " + p.keywords for p in doc.passages)
    for private in ("D4417", "88213", "1991", "Alder", "Springfield"):
        assert private not in everything
    assert "ID type: drivers license" in everything
    assert "Name: Asha Verma" in everything
    assert doc.facets.identifier is None
    assert doc.facets.party == "Department of Motor Vehicles"


def test_long_statement_is_split_and_every_chunk_carries_the_header() -> None:
    data = {
        "bank_name": "Riverside Federal Bank",
        "account_holder": "Mei Tanaka",
        "account_number_last4": "4821",
        "currency": "USD",
        "period_start": "2026-02-01",
        "period_end": "2026-02-28",
        "opening_balance": 1200.0,
        "closing_balance": 2310.42,
        "transactions": [
            {
                "date": "2026-02-03",
                "description": f"Card purchase {i:03d} at a shop",
                "amount": -9.5,
            }
            for i in range(120)
        ],
    }
    doc = text.build(DocType.bank_statement, data)
    assert len(doc.passages) > 3
    head = doc.passages[0].text.split("\n")[0]
    assert head.startswith("Bank statement. Bank: Riverside Federal Bank.")
    seen = []
    for passage in doc.passages:
        first, *lines = passage.text.split("\n")
        assert first == head
        assert sum(len(line) + 1 for line in lines) <= text.BODY_CHARS + 60
        seen.extend(lines)
    assert len(seen) == 120  # nothing lost, nothing repeated
    assert doc.facets.amount == Decimal("2310.42")
    assert doc.facets.doc_date == date(2026, 2, 28)


def test_chunk_count_is_capped() -> None:
    data = {
        "form_title": "Survey",
        "fields": [{"key": f"q{i}", "value": "x" * 800} for i in range(90)],
    }
    assert len(text.build(DocType.generic_form, data).passages) == text.MAX_CHUNKS


def test_empty_document_still_has_one_passage() -> None:
    doc = text.build(DocType.receipt, {})
    assert [p.text for p in doc.passages] == ["Receipt."]
    assert doc.facets == text.Facets(doc_type=DocType.receipt)


def test_model_output_of_the_wrong_shape_is_ignored_not_fatal() -> None:
    data = {
        "vendor_name": 42,
        "invoice_number": ["INV-1"],
        "invoice_date": "14/03/2026",
        "total": True,
        "tax": 1e30,
        "currency": "dollars",
        "line_items": [
            "x",
            {"description": None, "amount": 3},
            {"description": "Bolt", "amount": "3"},
        ],
    }
    doc = text.build(DocType.invoice, data)
    assert doc.facets == text.Facets(doc_type=DocType.invoice)
    assert doc.passages[0].text == "Invoice.\nBolt"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("INV-2041", "inv2041"), ("inv 2041", "inv2041"), ("PO#77/A", "po77a"), ("--", "")],
)
def test_compact(value: str, expected: str) -> None:
    assert text.compact(value) == expected


def test_identifier_forms() -> None:
    assert text.identifier_forms("INV-2041") == ["inv2041", "2041"]
    assert text.identifier_forms("2041") == ["2041"]
    assert text.identifier_forms("A-1") == ["a1"]  # digit runs shorter than 3 are too common
