"""Read the structure out of a search query, without a model.

"invoices from Northwind over $500 in March 2026" asks for three things a text index cannot
rank: a document type, an amount range and a date range. This module pulls those out with
plain rules and leaves the rest ("Northwind") for text matching. The result is returned to
the caller with every search response, so it is always visible how a query was read.

Rules are deliberately conservative: a phrase becomes a filter only when its form is
unambiguous ("over 500", "in 2026"). A bare number stays a search term.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from docai.schemas.documents import DocType
from docai.search.text import compact

MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
MONTHS["sept"] = 9
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_YEAR = r"(?:19|20)\d\d"
_ISO = r"\d{4}-\d{2}-\d{2}"
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s?[km]?\b"
_CUR = r"[$€£₹]"

# Words that say what kind of document is wanted. The value says whether the word also
# carries meaning worth keeping as a search term ("passport" narrows within ID cards).
DOC_TYPE_WORDS: list[tuple[str, DocType, bool]] = [
    (r"bank statements?", DocType.bank_statement, False),
    (r"account statements?", DocType.bank_statement, False),
    (r"statements?", DocType.bank_statement, False),
    (r"invoices?", DocType.invoice, False),
    (r"receipts?", DocType.receipt, False),
    (r"id cards?", DocType.id_card, False),
    (r"identity (?:cards?|documents?)", DocType.id_card, False),
    (r"passports?", DocType.id_card, True),
    (r"driver'?s? licen[cs]es?", DocType.id_card, True),
    (r"aadhaar(?: cards?)?", DocType.id_card, True),
    (r"pan cards?", DocType.id_card, True),
    (r"forms?", DocType.generic_form, False),
]

# Words that carry no information about which document is wanted.
_FILLER_WORDS = (
    "a an all and any are at by can could did do docs document documents find for from "
    "get give had has have i in is it list me my of on or our please search show than "
    "that the their these this those to was we were what when where which who with would "
    "you your dated during issued paid sent received total amount worth costing cost"
)
FILLER = frozenset(_FILLER_WORDS.split())

CURRENCY_SYMBOLS = {"€": "EUR", "£": "GBP", "₹": "INR"}
CURRENCY_CODES = frozenset({"usd", "eur", "gbp", "inr", "cad", "aud", "jpy", "chf", "sgd"})
CENT = Decimal("0.01")


@dataclass(frozen=True)
class ParsedQuery:
    raw: str
    #: What is left for text matching, in the user's own words.
    text: str = ""
    #: Lower-cased search terms: words, plus identifiers in their compact form.
    terms: tuple[str, ...] = ()
    #: Terms that look like an identifier (contain a digit), compact.
    identifiers: tuple[str, ...] = ()
    doc_types: tuple[DocType, ...] = ()
    amount_min: Decimal | None = None
    amount_max: Decimal | None = None
    date_from: date | None = None
    date_to: date | None = None
    currency: str | None = None
    notes: tuple[str, ...] = field(default=())

    @property
    def has_filters(self) -> bool:
        return bool(
            self.doc_types
            or self.currency
            or self.amount_min is not None
            or self.amount_max is not None
            or self.date_from
            or self.date_to
        )

    def describe(self) -> dict[str, Any]:
        """The reading of the query, for the API response."""
        return {
            "text": self.text,
            "doc_types": [t.value for t in self.doc_types],
            "amount_min": float(self.amount_min) if self.amount_min is not None else None,
            "amount_max": float(self.amount_max) if self.amount_max is not None else None,
            "date_from": self.date_from.isoformat() if self.date_from else None,
            "date_to": self.date_to.isoformat() if self.date_to else None,
            "currency": self.currency,
        }


def _number(text: str) -> Decimal | None:
    text = text.strip().lower().replace(",", "")
    scale = Decimal(1)
    if text.endswith("k"):
        scale, text = Decimal(1000), text[:-1]
    elif text.endswith("m"):
        scale, text = Decimal(1_000_000), text[:-1]
    try:
        return (Decimal(text.strip()) * scale).quantize(CENT)
    except InvalidOperation:
        return None


def _month_range(year: int, month: int) -> tuple[date, date]:
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def _shift_month(d: date, months: int) -> date:
    index = d.year * 12 + (d.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def _point(text: str, today: date) -> tuple[date, date] | None:
    """A date expression as an inclusive range: a day, a month or a year."""
    text = text.strip().lower()
    if re.fullmatch(_ISO, text):
        try:
            d = date.fromisoformat(text)
        except ValueError:
            return None
        return d, d
    m = re.fullmatch(rf"({_MONTH})\.?,?\s+(?:(\d{{1,2}})(?:st|nd|rd|th)?,?\s+)?({_YEAR})", text)
    if m:
        year, month = int(m.group(3)), MONTHS[m.group(1)]
        if m.group(2):
            try:
                d = date(year, month, int(m.group(2)))
            except ValueError:
                return None
            return d, d
        return _month_range(year, month)
    m = re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})\.?,?\s+({_YEAR})", text)
    if m:
        try:
            d = date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1)))
        except ValueError:
            return None
        return d, d
    m = re.fullmatch(rf"q([1-4])\s+({_YEAR})", text)
    if m:
        first = (int(m.group(1)) - 1) * 3 + 1
        return date(int(m.group(2)), first, 1), _month_range(int(m.group(2)), first + 2)[1]
    if re.fullmatch(_YEAR, text):
        return date(int(text), 1, 1), date(int(text), 12, 31)
    if text in MONTHS and text != "may":
        # A month without a year: the most recent one that has started.
        month = MONTHS[text]
        year = today.year if month <= today.month else today.year - 1
        return _month_range(year, month)
    return None


_DATE_EXPR = (
    rf"(?:{_ISO}|(?:{_MONTH})\.?,?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?{_YEAR}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTH})\.?,?\s+{_YEAR}|q[1-4]\s+{_YEAR}|{_YEAR})"
)


class _Parser:
    def __init__(self, query: str, today: date) -> None:
        self.today = today
        self.rest = " " + " ".join(query.split()) + " "
        self.date_from: date | None = None
        self.date_to: date | None = None
        self.amount_min: Decimal | None = None
        self.amount_max: Decimal | None = None
        self.currency: str | None = None
        self.doc_types: list[DocType] = []
        self.notes: list[str] = []

    def take(self, pattern: str, handler: Any) -> None:
        """Apply ``handler`` to every match; a handler that returns True consumes the match."""
        pos = 0
        while True:
            m = re.compile(pattern, re.IGNORECASE).search(self.rest, pos)
            if m is None:
                return
            if handler(m):
                self.rest = self.rest[: m.start()] + " " + self.rest[m.end() :]
                pos = m.start()
            else:
                pos = m.end()

    # -- dates ---------------------------------------------------------------------------

    def _between_dates(self, m: re.Match[str]) -> bool:
        a, b = _point(m.group(1), self.today), _point(m.group(2), self.today)
        if a is None or b is None:
            return False
        self.date_from, self.date_to = a[0], b[1]
        return True

    def _bounded_date(self, m: re.Match[str]) -> bool:
        r = _point(m.group(2), self.today)
        if r is None:
            return False
        word = m.group(1).lower()
        if word == "before":
            self.date_to = r[0] - timedelta(days=1)
        elif word == "after":
            self.date_from = r[1] + timedelta(days=1)
        elif word in ("until", "through"):
            self.date_to = r[1]
        else:  # since, from
            self.date_from = r[0]
        return True

    def _plain_date(self, m: re.Match[str]) -> bool:
        r = _point(m.group(1), self.today)
        if r is None:
            return False
        self.date_from, self.date_to = r
        return True

    def _relative(self, m: re.Match[str]) -> bool:
        text = " ".join(m.group(0).lower().split())
        today = self.today
        if text == "today":
            self.date_from = self.date_to = today
        elif text == "yesterday":
            self.date_from = self.date_to = today - timedelta(days=1)
        elif text == "this month":
            self.date_from, self.date_to = _month_range(today.year, today.month)[0], today
        elif text == "last month":
            first = _shift_month(today, -1)
            self.date_from, self.date_to = _month_range(first.year, first.month)
        elif text == "this year":
            self.date_from, self.date_to = date(today.year, 1, 1), today
        elif text == "last year":
            self.date_from, self.date_to = date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
        else:
            return False
        return True

    def _last_n(self, m: re.Match[str]) -> bool:
        n, unit = int(m.group(1)), m.group(2).lower()
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit.rstrip("s")] * n
        if days > 36500:
            return False
        self.date_from, self.date_to = self.today - timedelta(days=days), self.today
        return True

    # -- amounts -------------------------------------------------------------------------

    def _symbol(self, symbol: str | None) -> None:
        if symbol in CURRENCY_SYMBOLS:
            self.currency = CURRENCY_SYMBOLS[symbol]

    def _between_amounts(self, m: re.Match[str]) -> bool:
        low, high = _number(m.group(2)), _number(m.group(4))
        if low is None or high is None:
            return False
        self.amount_min, self.amount_max = min(low, high), max(low, high)
        self._symbol(m.group(1) or m.group(3))
        return True

    def _bounded_amount(self, m: re.Match[str]) -> bool:
        value = _number(m.group(3))
        if value is None:
            return False
        word = " ".join(m.group(1).lower().split())
        if word in ("over", "above", "more than", "greater than", "exceeding", ">"):
            self.amount_min = value + CENT
        elif word in ("at least", "minimum", "min", ">="):
            self.amount_min = value
        elif word in ("under", "below", "less than", "<"):
            self.amount_max = value - CENT
        else:  # at most, up to, maximum, max, <=
            self.amount_max = value
        self._symbol(m.group(2))
        return True

    def _exact_amount(self, m: re.Match[str]) -> bool:
        value = _number(m.group(2))
        if value is None:
            return False
        self.amount_min = self.amount_max = value
        self._symbol(m.group(1))
        return True

    def _currency_code(self, m: re.Match[str]) -> bool:
        self.currency = m.group(1).upper()
        return True

    # -- document types ------------------------------------------------------------------

    def run(self) -> None:
        d = _DATE_EXPR
        self.take(
            rf"\b(?:from|between)\s+({d})\s+(?:to|and|until|through|-)\s+({d})(?=\W)",
            self._between_dates,
        )
        self.take(rf"\b(before|after|since|until|through|from)\s+({d})(?=\W)", self._bounded_date)
        self.take(
            r"\b(?:in|within|over|during)?\s*the\s+(?:last|past)\s+(\d{1,4})\s+"
            r"(days?|weeks?|months?|years?)\b",
            self._last_n,
        )
        self.take(r"\b(?:last|past)\s+(\d{1,4})\s+(days?|weeks?|months?|years?)\b", self._last_n)
        self.take(r"\b(?:today|yesterday|(?:this|last)\s+(?:month|year))\b", self._relative)
        # Month + year, a full date or a quarter is a date wherever it stands. A bare year
        # or a bare month name needs a preposition, or it would swallow ordinary numbers.
        self.take(
            rf"(?:\b(?:in|on|during|for|of|dated)\s+)?\b({_ISO}|(?:{_MONTH})\.?,?\s+"
            rf"(?:\d{{1,2}}(?:st|nd|rd|th)?,?\s+)?{_YEAR}|\d{{1,2}}(?:st|nd|rd|th)?\s+"
            rf"(?:{_MONTH})\.?,?\s+{_YEAR}|q[1-4]\s+{_YEAR})(?=\W)",
            self._plain_date,
        )
        self.take(rf"\b(?:in|during|for|of)\s+({_YEAR}|{_MONTH})(?=\W)", self._plain_date)

        n, c = _NUM, _CUR
        self.take(
            rf"\bbetween\s+({c})?\s?({n})\s+(?:and|to|-)\s+({c})?\s?({n})", self._between_amounts
        )
        self.take(
            r"(\bover|\babove|\bmore\s+than|\bgreater\s+than|\bexceeding|\bat\s+least"
            r"|\bminimum|\bmin|\bunder|\bbelow|\bless\s+than|\bat\s+most|\bup\s+to"
            rf"|\bmaximum|\bmax|>=|<=|>|<)\s*(?:of\s+)?({c})?\s?({n})",
            self._bounded_amount,
        )
        self.take(rf"\b(?:exactly|for|of|totall?ing)\s+({c})\s?({n})", self._exact_amount)
        self.take(rf"\bexactly\s+({c})?\s?({n})", self._exact_amount)
        self.take(rf"({c})\s?({n})", self._exact_amount)
        # A bare number written like money ("1,284.50", "42.50") is a total, not a word.
        self.take(
            r"(?<![\w.,#/-])()(\d{1,3}(?:,\d{3})+(?:\.\d{2})?|\d+\.\d{2})(?![\w,]|\.\d|-\d)",
            self._exact_amount,
        )
        self.take(rf"\b({'|'.join(sorted(CURRENCY_CODES))})\b", self._currency_code)

        for pattern, doc_type, keep in DOC_TYPE_WORDS:

            def found(m: re.Match[str], doc_type: DocType = doc_type, keep: bool = keep) -> bool:
                if doc_type not in self.doc_types:
                    self.doc_types.append(doc_type)
                return not keep

            self.take(rf"\b{pattern}\b", found)


def parse(query: str, today: date | None = None, *, interpret: bool = True) -> ParsedQuery:
    """Split a query into filters and search terms. ``today`` anchors relative dates.

    With ``interpret=False`` nothing is read as a filter: every word is a search term.
    """
    raw = " ".join(query.split())
    p = _Parser(raw, today or date.today())
    if interpret:
        p.run()
    if p.date_from and p.date_to and p.date_from > p.date_to:
        p.date_from, p.date_to = p.date_to, p.date_from
    if p.amount_min is not None and p.amount_max is not None and p.amount_min > p.amount_max:
        p.amount_min, p.amount_max = p.amount_max, p.amount_min

    words: list[str] = []
    terms: list[str] = []
    identifiers: list[str] = []
    for token in re.findall(r"[A-Za-z0-9]+(?:[-/._#][A-Za-z0-9]+)*|[^\W\d_]+", p.rest):
        low = token.lower()
        if low in FILLER:
            continue
        words.append(token)
        if any(ch.isdigit() for ch in token):
            whole = compact(token)
            if len(whole) >= 3 and whole not in identifiers:
                identifiers.append(whole)
            term = whole
        else:
            term = low
        if term and term not in terms:
            terms.append(term)
    return ParsedQuery(
        raw=raw,
        text=" ".join(words),
        terms=tuple(terms[:16]),
        identifiers=tuple(identifiers[:4]),
        doc_types=tuple(p.doc_types),
        amount_min=p.amount_min,
        amount_max=p.amount_max,
        date_from=p.date_from,
        date_to=p.date_to,
        currency=p.currency,
        notes=tuple(p.notes),
    )
