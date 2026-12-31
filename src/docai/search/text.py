"""Turn an extraction result into searchable passages.

A document becomes one or more chunks. Every chunk starts with the same header (type, who,
when, how much), so a query that mixes a header fact with a line item ("Northwind USB-C
dock") can match inside one chunk, and so an embedding of a later chunk still knows which
document it belongs to. Long line-item or transaction lists are split across chunks.

What is deliberately left out: ID numbers, dates of birth and addresses on ID cards. They
stay in ``jobs.result`` under the API's access rules, but are not copied into a second table
or sent to an embedding provider.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from docai.schemas.documents import DocType

# Characters of body text per chunk, on top of the header. Small enough that header + body
# stays under the 512-token window of small embedding models.
BODY_CHARS = 900
MAX_CHUNKS = 40

LABELS: dict[DocType, str] = {
    DocType.invoice: "Invoice",
    DocType.receipt: "Receipt",
    DocType.id_card: "ID card",
    DocType.bank_statement: "Bank statement",
    DocType.generic_form: "Form",
}


@dataclass(frozen=True)
class Facets:
    """Document-level fields used for filtering, sorting and display."""

    doc_type: DocType
    party: str | None = None
    identifier: str | None = None
    doc_date: date | None = None
    amount: Decimal | None = None
    currency: str | None = None


@dataclass
class Passage:
    text: str
    keywords: str = ""


@dataclass
class IndexedDocument:
    facets: Facets
    passages: list[Passage] = field(default_factory=list)
    #: The names a document is known by (vendor, merchant, bank and account holder, person,
    #: form title). A query word found here counts for more than one found in the body, and
    #: misspelled query words are corrected against these.
    title: str = ""


def compact(value: str) -> str:
    """An identifier with case and punctuation removed: ``INV-2041`` -> ``inv2041``.

    Both sides of a match go through this, so "inv 2041", "INV2041" and "inv-2041" find the
    same document. Postgres's text parser would otherwise read ``-2041`` as a negative number.
    """
    return re.sub(r"[^a-z0-9]", "", value.lower())


def identifier_forms(value: str) -> list[str]:
    """Extra tokens to index for an identifier: its compact form and its digit runs."""
    forms = []
    whole = compact(value)
    if whole:
        forms.append(whole)
    for digits in re.findall(r"\d{3,}", value):
        if digits not in forms:
            forms.append(digits)
    return forms


def parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def parse_amount(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        amount = Decimal(str(value)).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None
    # NUMERIC(18, 2): anything larger is not a document total.
    return amount if abs(amount) < Decimal("1e16") else None


def _clean(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def _long_date(d: date) -> str:
    return f"{d.isoformat()} ({d.strftime('%B')} {d.year})"


def _money(value: Any, currency: str | None) -> str | None:
    amount = parse_amount(value)
    if amount is None:
        return None
    return f"{amount:,.2f}" + (f" {currency}" if currency else "")


def _currency(value: Any) -> str | None:
    text = _clean(value)
    return text.upper() if text and len(text) == 3 and text.isalpha() else None


def _line_items(items: Any, currency: str | None) -> list[str]:
    lines = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        description = _clean(item.get("description"))
        if not description:
            continue
        line = description
        quantity = item.get("quantity")
        if isinstance(quantity, int | float) and not isinstance(quantity, bool):
            line += f" x{quantity:g}"
        amount = _money(item.get("amount"), currency)
        if amount:
            line += f": {amount}"
        lines.append(line)
    return lines


def build(doc_type: DocType, data: dict[str, Any], filename: str | None = None) -> IndexedDocument:
    """The facets and passages for one extraction result."""
    header: list[str] = []
    body: list[str] = []
    keywords: list[str] = []
    party: str | None = None
    identifier: str | None = None
    doc_date: date | None = None
    amount: Decimal | None = None
    names: list[str | None] = []
    currency = _currency(data.get("currency"))

    def fact(label: str, value: str | None) -> None:
        if value:
            header.append(f"{label}: {value}")

    if doc_type is DocType.invoice:
        party = _clean(data.get("vendor_name"))
        identifier = _clean(data.get("invoice_number"))
        doc_date = parse_date(data.get("invoice_date"))
        amount = parse_amount(data.get("total"))
        fact("Invoice number", identifier)
        fact("Vendor", party)
        fact("Billed to", _clean(data.get("customer_name")))
        fact("Invoice date", _long_date(doc_date) if doc_date else None)
        due = parse_date(data.get("due_date"))
        fact("Due", _long_date(due) if due else None)
        fact("Total", _money(data.get("total"), currency))
        fact("Tax", _money(data.get("tax"), currency))
        fact("Vendor address", _clean(data.get("vendor_address")))
        body = _line_items(data.get("line_items"), currency)
        names = [party]
    elif doc_type is DocType.receipt:
        party = _clean(data.get("merchant_name"))
        doc_date = parse_date(data.get("transaction_date"))
        amount = parse_amount(data.get("total"))
        fact("Merchant", party)
        fact("Date", _long_date(doc_date) if doc_date else None)
        fact("Total", _money(data.get("total"), currency))
        fact("Tax", _money(data.get("tax"), currency))
        fact("Tip", _money(data.get("tip"), currency))
        fact("Paid by", _clean(data.get("payment_method")))
        body = _line_items(data.get("line_items"), currency)
        names = [party]
    elif doc_type is DocType.bank_statement:
        party = _clean(data.get("bank_name"))
        doc_date = parse_date(data.get("period_end"))
        amount = parse_amount(data.get("closing_balance"))
        start = parse_date(data.get("period_start"))
        fact("Bank", party)
        fact("Account holder", _clean(data.get("account_holder")))
        names = [party, _clean(data.get("account_holder"))]
        last4 = _clean(data.get("account_number_last4"))
        fact("Account ending", last4)
        if start and doc_date:
            fact("Period", f"{_long_date(start)} to {_long_date(doc_date)}")
        fact("Opening balance", _money(data.get("opening_balance"), currency))
        fact("Closing balance", _money(data.get("closing_balance"), currency))
        for txn in data.get("transactions") or []:
            if not isinstance(txn, dict):
                continue
            description = _clean(txn.get("description"))
            if not description:
                continue
            when = parse_date(txn.get("date"))
            money = _money(txn.get("amount"), currency)
            body.append(
                " ".join(p for p in (when.isoformat() if when else None, description, money) if p)
            )
    elif doc_type is DocType.id_card:
        party = _clean(data.get("issuing_authority"))
        id_type = _clean(data.get("id_type"))
        fact("ID type", id_type.replace("_", " ") if id_type else None)
        fact("Name", _clean(data.get("full_name")))
        names = [_clean(data.get("full_name"))]
        fact("Issued by", party)
        expiry = parse_date(data.get("expiry_date"))
        fact("Expires", _long_date(expiry) if expiry else None)
    else:
        party = _clean(data.get("form_title"))
        fact("Title", party)
        names = [party]
        for item in data.get("fields") or []:
            if not isinstance(item, dict):
                continue
            key, value = _clean(item.get("key")), _clean(item.get("value"))
            if key and value:
                body.append(f"{key}: {value}")

    if identifier:
        keywords.extend(identifier_forms(identifier))
    if filename:
        keywords.append(re.sub(r"[^A-Za-z0-9]+", " ", filename.rsplit(".", 1)[0]).strip())

    head = LABELS[doc_type] + ((". " + ". ".join(header)) if header else "") + "."
    extra = " ".join(k for k in keywords if k)
    passages: list[Passage] = []
    current: list[str] = []
    size = 0
    for line in body:
        line = line[:BODY_CHARS]
        if current and size + len(line) > BODY_CHARS:
            passages.append(Passage(head + "\n" + "\n".join(current), extra))
            current, size = [], 0
        current.append(line)
        size += len(line) + 1
    if current or not passages:
        passages.append(Passage(head + ("\n" + "\n".join(current) if current else ""), extra))

    facets = Facets(
        doc_type=doc_type,
        party=party[:255] if party else None,
        identifier=(compact(identifier)[:64] or None) if identifier else None,
        doc_date=doc_date,
        amount=amount,
        currency=currency,
    )
    title = " ".join(n for n in names if n)[:500]
    return IndexedDocument(facets, passages[:MAX_CHUNKS], title)
