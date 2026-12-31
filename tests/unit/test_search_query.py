"""Reading filters out of a plain-language query."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from docai.schemas.documents import DocType
from docai.search.query import parse

TODAY = date(2026, 12, 31)


def read(query: str, **kw: Any) -> dict[str, Any]:
    parsed = parse(query, TODAY, **kw)
    out: dict[str, Any] = {k: v for k, v in parsed.describe().items() if v not in (None, [], "")}
    if parsed.terms:
        out["terms"] = list(parsed.terms)
    if parsed.identifiers:
        out["ids"] = list(parsed.identifiers)
    out.pop("text", None)
    return out


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "invoices from Northwind over $500 in March 2026",
            {
                "doc_types": ["invoice"],
                "amount_min": 500.01,
                "date_from": "2026-03-01",
                "date_to": "2026-03-31",
                "terms": ["northwind"],
            },
        ),
        # Type words
        ("show me all the invoices", {"doc_types": ["invoice"]}),
        ("bank statements", {"doc_types": ["bank_statement"]}),
        # "passport" names a type and is also printed on the document, so it stays a term.
        (
            "passport Asha Verma",
            {"doc_types": ["id_card"], "terms": ["passport", "asha", "verma"]},
        ),
        # Amounts
        ("receipts under 20", {"doc_types": ["receipt"], "amount_max": 19.99}),
        ("invoices at least 1k", {"doc_types": ["invoice"], "amount_min": 1000.0}),
        ("at most $2.5k", {"amount_max": 2500.0}),
        (
            "invoices between $100 and $500",
            {"doc_types": ["invoice"], "amount_min": 100.0, "amount_max": 500.0},
        ),
        ("exactly $42.50", {"amount_min": 42.5, "amount_max": 42.5}),
        (
            "€250 receipts",
            {"doc_types": ["receipt"], "amount_min": 250.0, "amount_max": 250.0, "currency": "EUR"},
        ),
        ("EUR invoices", {"doc_types": ["invoice"], "currency": "EUR"}),
        ("1,284.50", {"amount_min": 1284.5, "amount_max": 1284.5}),
        # A dollar sign is used by too many currencies to be a filter.
        ("over $10", {"amount_min": 10.01}),
        # Dates
        ("invoices since 2026-06-01", {"doc_types": ["invoice"], "date_from": "2026-06-01"}),
        ("orders before March 2026", {"date_to": "2026-02-28", "terms": ["orders"]}),
        (
            "bank statements between Jan 2026 and Mar 2026",
            {"doc_types": ["bank_statement"], "date_from": "2026-01-01", "date_to": "2026-03-31"},
        ),
        (
            "Q1 2026 invoices",
            {"doc_types": ["invoice"], "date_from": "2026-01-01", "date_to": "2026-03-31"},
        ),
        (
            "coffee last month",
            {"date_from": "2026-11-01", "date_to": "2026-11-30", "terms": ["coffee"]},
        ),
        (
            "statements this year",
            {"doc_types": ["bank_statement"], "date_from": "2026-01-01", "date_to": "2026-12-31"},
        ),
        (
            "receipts from yesterday",
            {"doc_types": ["receipt"], "date_from": "2026-12-30", "date_to": "2026-12-30"},
        ),
        ("last 30 days", {"date_from": "2026-12-01", "date_to": "2026-12-31"}),
        (
            "receipts in 2025",
            {"doc_types": ["receipt"], "date_from": "2025-01-01", "date_to": "2025-12-31"},
        ),
        # A month with no year is the most recent one that has started.
        (
            "spent during March",
            {"date_from": "2026-03-01", "date_to": "2026-03-31", "terms": ["spent"]},
        ),
        # ... but "may" is too often a word, and a bare number too often an identifier.
        ("invoices in May", {"doc_types": ["invoice"], "terms": ["may"]}),
        ("form 2026", {"doc_types": ["generic_form"], "terms": ["2026"], "ids": ["2026"]}),
        # Identifiers
        ("INV-2041", {"terms": ["inv2041"], "ids": ["inv2041"]}),
        ("inv 2041", {"terms": ["inv", "2041"], "ids": ["2041"]}),
        ("invoice 2041", {"doc_types": ["invoice"], "terms": ["2041"], "ids": ["2041"]}),
        ("INV-2041.50", {"terms": ["inv204150"], "ids": ["inv204150"]}),  # not an amount
        # Plain words
        ("USB-C dock", {"terms": ["usb-c", "dock"]}),
        ("the of and", {}),
        ("", {}),
    ],
)
def test_parse(query: str, expected: dict[str, Any]) -> None:
    assert read(query) == expected


def test_what_is_left_keeps_the_users_own_words() -> None:
    parsed = parse("Invoices from Northwind Traders over $500", TODAY)
    assert parsed.text == "Northwind Traders"
    assert parsed.raw == "Invoices from Northwind Traders over $500"
    assert parsed.has_filters


def test_interpretation_can_be_turned_off() -> None:
    parsed = parse("invoices over $500 in March 2026", TODAY, interpret=False)
    assert not parsed.has_filters
    assert parsed.terms == ("invoices", "over", "500", "march", "2026")


def test_reversed_ranges_are_put_in_order() -> None:
    parsed = parse("between 2026-03-10 and 2026-03-01", TODAY)
    assert (parsed.date_from, parsed.date_to) == (date(2026, 3, 1), date(2026, 3, 10))
    parsed = parse("between $500 and $100", TODAY)
    assert (parsed.amount_min, parsed.amount_max) == (100, 500)


def test_impossible_dates_are_left_as_words() -> None:
    parsed = parse("receipts on 2026-02-30", TODAY)
    assert parsed.date_from is None
    assert parsed.doc_types == (DocType.receipt,)


def test_long_queries_are_bounded() -> None:
    parsed = parse(" ".join(f"word{i} A-{1000 + i}" for i in range(40)), TODAY)
    assert len(parsed.terms) == 16
    assert len(parsed.identifiers) == 4


def test_query_syntax_never_reaches_the_terms() -> None:
    parsed = parse("x' | y:* & !z <-> (q)", TODAY)
    assert all(term.isalnum() for term in parsed.terms)
