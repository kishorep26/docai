"""A generated corpus and query set for measuring search quality.

Documents are extraction results (the JSON the pipeline stores), not rendered files: the
search eval measures retrieval, and the extraction eval (``run_eval.py``) measures
extraction. Every query comes with the set of documents that answer it, derived from the
same ground truth, so no judging model is needed and a run costs nothing.

Query categories, and what each one is for:

``known_item``  an invoice number, in the spellings people type ("inv 20417")
``entity``      everything from one vendor, merchant or account holder
``structured``  an entity or type with an amount or date condition
``item``        a product bought from a vendor
``question``    the same need as ``item`` asked as a full sentence
``typo``        an entity with one letter wrong
``concept``     a category described in other words ("coffee shop receipts" for cafes whose
                receipts say "espresso"); written so that no query word occurs in the
                documents that answer it, i.e. a case that word matching cannot solve

Everything is derived from one seed, so two runs produce the same corpus and queries.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

# -- vocabulary --------------------------------------------------------------------------------

HEADS = [
    "Northwind",
    "Orbital",
    "Cedar",
    "Bluefin",
    "Halvorsen",
    "Kestrel",
    "Ironwood",
    "Lumen",
    "Greywater",
    "Harbor",
    "Summit",
    "Juniper",
    "Marlowe",
    "Quillon",
    "Tamarack",
    "Verity",
    "Wexford",
    "Zephyr",
    "Alder",
    "Brightwater",
    "Calloway",
    "Dunmore",
    "Eastgate",
    "Fairhaven",
    "Garnet",
    "Hollis",
    "Inverness",
    "Jasper",
    "Kingsley",
    "Larkspur",
    "Meridian",
    "Norcross",
    "Oakhurst",
    "Pemberton",
    "Redfern",
    "Sterling",
    "Thornbury",
    "Underhill",
    "Vantage",
    "Whitlock",
]
TAILS = [
    "Traders",
    "Supply",
    "Group",
    "Partners",
    "Industries",
    "Holdings",
    "Works",
    "Trading",
    "Associates",
    "Enterprises",
    "Brothers",
    "Company",
]
CUSTOMERS = [
    "Acme Robotics LLC",
    "Lumen Health Inc",
    "Greywater Labs",
    "Harbor Freight Hub",
    "Pinnacle Dental Group",
    "Riverbend School District",
    "Atlas Aerospace",
    "Morningstar Bakery",
]
FIRST = [
    "Asha",
    "Daniel",
    "Mei",
    "Tomas",
    "Priya",
    "Jonah",
    "Lena",
    "Omar",
    "Ingrid",
    "Mateo",
    "Yuki",
    "Farah",
    "Callum",
    "Noor",
    "Sofia",
    "Dmitri",
    "Amara",
    "Kenji",
    "Leila",
    "Rafael",
]
LAST = [
    "Verma",
    "Okafor",
    "Lindqvist",
    "Tanaka",
    "Moreau",
    "Castillo",
    "Reyes",
    "Novak",
    "Haddad",
    "Fitzgerald",
    "Oyelaran",
    "Petrov",
    "Nakamura",
    "Delgado",
    "Abernathy",
    "Sorensen",
    "Mbeki",
    "Whitaker",
    "Zielinski",
    "Banerjee",
]
BANKS = [
    "Riverside Federal Bank",
    "Summit Savings Bank",
    "Lakeshore Credit Union",
    "First Prairie Bank",
    "Harbor City Trust",
    "Granite State Savings",
]

# What vendors sell, by category. ``concepts`` describe the category without using a word
# from its products; they are the concept queries.
INVOICE_CATEGORIES: dict[str, dict[str, Any]] = {
    "furniture": {
        "products": [
            ("Standing desk", 480),
            ("Ergonomic chair", 320),
            ("Filing cabinet", 190),
            ("Bookshelf", 140),
            ("Conference table", 900),
        ],
        "concepts": ["office furniture purchases", "furnishings for the workplace"],
    },
    "computers": {
        "products": [
            ("Laptop 14-inch", 1250),
            ("USB-C dock", 180),
            ("Mechanical keyboard", 95),
            ("27-inch monitor", 310),
            ("Wireless mouse", 35),
        ],
        "concepts": ["computer equipment and peripherals", "PC hardware orders"],
    },
    "networking": {
        "products": [
            ("Ethernet switch", 260),
            ("Wi-Fi access point", 150),
            ("Patch cables", 40),
            ("Firewall appliance", 780),
            ("Rack mount router", 540),
        ],
        "concepts": ["network infrastructure for the office", "internet connectivity hardware"],
    },
    "printing": {
        "products": [
            ("Copy paper case", 45),
            ("Toner cartridge", 85),
            ("Ink cartridges", 60),
            ("Label maker", 120),
            ("Laser printer", 410),
        ],
        "concepts": ["photocopier consumables", "document output consumables"],
    },
    "cleaning": {
        "products": [
            ("Floor cleaner", 28),
            ("Disinfectant wipes", 16),
            ("Trash bags", 22),
            ("Paper towels", 30),
            ("Hand soap refill", 18),
        ],
        "concepts": ["janitorial products", "sanitation products for the building"],
    },
    "services": {
        "products": [
            ("Consulting hours", 175),
            ("Training workshop", 950),
            ("Support plan", 400),
            ("Security audit", 3200),
            ("Data migration", 2100),
        ],
        "concepts": ["outside experts we hired", "professional advisory engagements"],
    },
    "software": {
        "products": [
            ("Annual software license", 1200),
            ("Cloud hosting", 640),
            ("Domain renewal", 20),
            ("Backup storage plan", 150),
            ("Email seats", 72),
        ],
        "concepts": ["SaaS subscriptions", "recurring IT service fees"],
    },
    "machine_parts": {
        "products": [
            ("Bearing kit", 230),
            ("Hydraulic pump", 1450),
            ("Conveyor belt", 880),
            ("Gear assembly", 520),
            ("Servo motor", 390),
        ],
        "concepts": ["mechanical components for the factory", "industrial machinery spares"],
    },
    "safety": {
        "products": [
            ("Hard hats", 24),
            ("Safety goggles", 12),
            ("High-visibility vests", 15),
            ("Steel-toe boots", 110),
            ("First aid kit", 48),
        ],
        "concepts": ["items that keep crews from getting hurt on site", "PPE"],
    },
    "packaging": {
        "products": [
            ("Cardboard boxes", 55),
            ("Bubble wrap", 32),
            ("Packing tape", 9),
            ("Pallet wrap", 38),
            ("Mailing tubes", 26),
        ],
        "concepts": ["materials for sending parcels", "materials for the dispatch area"],
    },
    "catering": {
        "products": [
            ("Sandwich platter", 85),
            ("Fruit tray", 45),
            ("Boxed lunches", 14),
            ("Bottled water", 11),
            ("Pastry assortment", 38),
        ],
        "concepts": ["food for meetings", "refreshments ordered for the team"],
    },
    "electrical": {
        "products": [
            ("LED panel lights", 65),
            ("Extension cords", 18),
            ("Circuit breakers", 42),
            ("Copper wiring", 130),
            ("Surge protectors", 29),
        ],
        "concepts": ["illumination and electrical power parts", "electrician materials"],
    },
    "lab": {
        "products": [
            ("Pipette tips", 36),
            ("Nitrile gloves", 19),
            ("Petri dishes", 27),
            ("Centrifuge tubes", 33),
            ("Microscope slides", 21),
        ],
        "concepts": ["laboratory consumables", "biology research materials"],
    },
    "fleet": {
        "products": [
            ("Tire replacement", 520),
            ("Oil change", 75),
            ("Brake pads", 160),
            ("Windshield repair", 240),
            ("Wheel alignment", 110),
        ],
        "concepts": ["vehicle maintenance", "upkeep of our cars"],
    },
    "marketing": {
        "products": [
            ("Business cards", 45),
            ("Trade show banner", 210),
            ("Brochure run", 380),
            ("Branded pens", 90),
            ("Vinyl signage", 260),
        ],
        "concepts": ["advertising materials", "promotional collateral"],
    },
    "legal": {
        "products": [
            ("Contract review", 850),
            ("Tax preparation", 1400),
            ("Bookkeeping", 600),
            ("Payroll processing", 320),
            ("Trademark filing", 1100),
        ],
        "concepts": ["lawyer and accountant fees", "help with compliance paperwork"],
    },
}

# Where receipts come from.
RECEIPT_CATEGORIES: dict[str, dict[str, Any]] = {
    "cafe": {
        "merchants": ["Bean There Cafe", "Morning Ritual Roasters", "Steam and Crema"],
        "products": [
            ("Espresso", 3.5),
            ("Cappuccino", 4.8),
            ("Flat white", 4.6),
            ("Croissant", 3.9),
            ("Blueberry muffin", 3.6),
            ("Americano", 3.8),
        ],
        "concepts": ["coffee shop receipts", "daily caffeine stops"],
    },
    "grocery": {
        "merchants": ["Corner Grocer", "Fresh Fields Market", "Harvest Basket"],
        "products": [
            ("Oat milk", 4.2),
            ("Sourdough loaf", 6.5),
            ("Free-range eggs", 5.4),
            ("Bananas", 1.9),
            ("Cheddar block", 7.2),
            ("Olive oil", 11.0),
        ],
        "concepts": ["supermarket shopping", "food bought for the kitchen at home"],
    },
    "hardware": {
        "merchants": ["Metro Hardware", "Anvil and Oak", "Ironbridge Building Supply"],
        "products": [
            ("Claw hammer", 18.0),
            ("Wood screws", 7.5),
            ("Paint roller", 9.0),
            ("Cordless drill", 89.0),
            ("Sandpaper pack", 6.0),
        ],
        "concepts": ["home improvement purchases", "DIY tools and fixings"],
    },
    "pharmacy": {
        "merchants": ["Wellspring Pharmacy", "Cedar Street Chemist", "Apothecary Lane"],
        "products": [
            ("Ibuprofen 200mg", 8.5),
            ("Allergy tablets", 14.0),
            ("Bandages", 5.5),
            ("Cough syrup", 9.8),
            ("Vitamin D", 12.0),
        ],
        "concepts": ["medicine purchases", "health and medication spending"],
    },
    "fuel": {
        "merchants": ["Redline Fuel Stop", "Highway 9 Service Plaza", "Summit Petroleum"],
        "products": [
            ("Unleaded regular", 48.0),
            ("Premium unleaded", 61.0),
            ("Diesel", 72.0),
            ("Car wash", 12.0),
            ("Windshield fluid", 6.0),
        ],
        "concepts": ["filling up the tank", "gasoline spending"],
    },
    "restaurant": {
        "merchants": ["Luigi's Trattoria", "Golden Dragon Kitchen", "Taqueria El Sol"],
        "products": [
            ("Margherita pizza", 16.0),
            ("Spaghetti carbonara", 19.0),
            ("Kung pao chicken", 17.5),
            ("Carnitas tacos", 13.0),
            ("Tiramisu", 8.0),
            ("House salad", 9.5),
        ],
        "concepts": ["eating out", "dinner at restaurants"],
    },
    "bookstore": {
        "merchants": ["Page Turner Books", "Inkwell and Quill", "Second Story Bookshop"],
        "products": [
            ("Paperback novel", 15.0),
            ("Hardcover cookbook", 32.0),
            ("Greeting card", 4.5),
            ("Travel guide", 22.0),
            ("Poetry anthology", 18.0),
        ],
        "concepts": ["reading material", "literature purchases"],
    },
    "electronics": {
        "merchants": ["Circuit Corner", "Voltline Electronics", "Pixel and Byte"],
        "products": [
            ("Phone charger", 19.0),
            ("HDMI cable", 12.0),
            ("Wireless earbuds", 79.0),
            ("Screen protector", 14.0),
            ("Power bank", 35.0),
        ],
        "concepts": ["gadget shopping", "consumer tech accessories"],
    },
    "transit": {
        "merchants": ["CityHop Rides", "Metro Transit Authority", "SkyBridge Parking"],
        "products": [
            ("Airport ride", 42.0),
            ("Monthly pass", 85.0),
            ("Parking 3 hours", 12.0),
            ("Toll charges", 6.5),
        ],
        "concepts": ["commuting expenses", "getting around town costs"],
    },
    "hotel": {
        "merchants": ["Harborview Inn", "The Linden Hotel", "Pinecrest Lodge"],
        "products": [
            ("Room night", 165.0),
            ("Breakfast buffet", 22.0),
            ("Late checkout fee", 30.0),
            ("Minibar", 14.0),
        ],
        "concepts": ["overnight accommodation", "places we stayed while travelling"],
    },
    "pets": {
        "merchants": ["Paws and Claws Supply", "Happy Tails Mart", "The Wagging Corner"],
        "products": [
            ("Dry dog food", 38.0),
            ("Cat litter", 16.0),
            ("Chew toy", 9.0),
            ("Flea treatment", 27.0),
        ],
        "concepts": ["things for our animals", "veterinary and pet care spending"],
    },
    "clothing": {
        "merchants": ["Thread and Needle Outfitters", "Northshore Apparel", "Loom and Stitch"],
        "products": [
            ("Cotton t-shirt", 18.0),
            ("Denim jeans", 59.0),
            ("Wool socks", 12.0),
            ("Rain jacket", 95.0),
            ("Leather belt", 34.0),
        ],
        "concepts": ["clothes shopping", "wardrobe purchases"],
    },
}

FORM_TITLES = [
    "Vendor onboarding form",
    "Travel reimbursement request",
    "Equipment loan agreement",
    "New hire information sheet",
    "Building access request",
    "Incident report",
    "Time off request",
    "Expense pre-approval",
    "Customer feedback survey",
    "Warranty registration card",
    "Change of address notice",
    "Volunteer sign-up sheet",
]
DEPARTMENTS = ["Finance", "Operations", "Engineering", "Facilities", "People team", "Sales"]
ID_TYPES = ["passport", "drivers_license", "national_id"]
ISSUERS = {
    "passport": "Department of State",
    "drivers_license": "Department of Motor Vehicles",
    "national_id": "National Registry Office",
}
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


@dataclass
class Doc:
    key: str
    doc_type: str
    data: dict[str, Any]
    filename: str
    # Ground truth the queries are built from.
    party: str | None = None
    day: date | None = None
    amount: float | None = None
    categories: set[str] = field(default_factory=set)
    products: set[str] = field(default_factory=set)
    person: str | None = None


@dataclass
class Query:
    id: str
    category: str
    text: str
    #: Documents that answer the query (document key -> 1).
    relevant: dict[str, int]
    #: For structured queries: the filters a correct reading produces.
    expect: dict[str, Any] = field(default_factory=dict)


@dataclass
class Corpus:
    docs: list[Doc]
    queries: list[Query]
    vendors: dict[str, list[str]]  # vendor -> categories


def _money(x: float) -> float:
    return round(x + 1e-9, 2)


def _day(rng: random.Random) -> date:
    return date(2025, 1, 1) + timedelta(days=rng.randrange(730))  # 2025 and 2026


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _items(rng: random.Random, pool: list[tuple[str, float]], n: int) -> list[dict[str, Any]]:
    out = []
    for name, base in rng.sample(pool, min(n, len(pool))):
        quantity = rng.choice([1, 1, 1, 2, 2, 3, 5, 10])
        unit = _money(base * rng.uniform(0.85, 1.2))
        out.append(
            {
                "description": name,
                "quantity": float(quantity),
                "unit_price": unit,
                "amount": _money(unit * quantity),
            }
        )
    return out


def build(seed: int = 11, documents: int = 3000, *, queries: bool = True) -> Corpus:
    """The corpus and its labelled queries. ``queries=False`` gives documents only (other
    tenants' filler); with queries, ``documents`` must be a few hundred or more, enough to
    draw each kind of query from."""
    rng = random.Random(seed)
    names = rng.sample([f"{h} {t}" for h in HEADS for t in TAILS], 96)
    categories = list(INVOICE_CATEGORIES)
    vendors: dict[str, list[str]] = {}
    for i, name in enumerate(names):
        own = [categories[i % len(categories)]]
        if rng.random() < 0.3:  # some vendors sell from a second category
            own.append(rng.choice([c for c in categories if c != own[0]]))
        vendors[name] = own
    holders = [_person(rng) for _ in range(40)]
    payees = names[:30] + [m for c in RECEIPT_CATEGORIES.values() for m in c["merchants"]]

    docs: list[Doc] = []
    numbers: set[str] = set()

    def number(vendor: str) -> str:
        while True:
            style = rng.random()
            if style < 0.6:
                value = f"INV-{rng.randrange(10000, 99999)}"
            elif style < 0.8:
                initials = "".join(w[0] for w in vendor.split())[:3].upper()
                value = f"{initials}-{rng.choice([25, 26])}-{rng.randrange(1000, 9999)}"
            else:
                value = str(rng.randrange(1000000, 9999999))
            if value not in numbers:
                numbers.add(value)
                return value

    for n in range(documents):
        roll, key, filename = rng.random(), f"d{n:05d}", f"upload-{n:05d}.pdf"
        if roll < 0.40:
            vendor = rng.choice(names)
            pool = [p for c in vendors[vendor] for p in INVOICE_CATEGORIES[c]["products"]]
            items = _items(rng, pool, rng.randint(1, 4))
            subtotal = _money(sum(i["amount"] for i in items))
            tax = _money(subtotal * 0.08)
            day = _day(rng)
            data = {
                "invoice_number": number(vendor),
                "invoice_date": day.isoformat(),
                "due_date": (day + timedelta(days=30)).isoformat(),
                "vendor_name": vendor,
                "vendor_address": f"{rng.randrange(10, 999)} {rng.choice(HEADS)} Street",
                "customer_name": rng.choice(CUSTOMERS),
                "currency": "USD",
                "line_items": items,
                "subtotal": subtotal,
                "tax": tax,
                "total": _money(subtotal + tax),
            }
            names_bought = {i["description"] for i in items}
            docs.append(
                Doc(
                    key,
                    "invoice",
                    data,
                    filename,
                    party=vendor,
                    day=day,
                    amount=data["total"],
                    products=names_bought,
                    categories={
                        c
                        for c in vendors[vendor]
                        if names_bought & {p for p, _ in INVOICE_CATEGORIES[c]["products"]}
                    },
                )
            )
        elif roll < 0.72:
            category = rng.choice(list(RECEIPT_CATEGORIES))
            spec = RECEIPT_CATEGORIES[category]
            merchant = rng.choice(spec["merchants"])
            items = _items(rng, spec["products"], rng.randint(1, 3))
            subtotal = _money(sum(i["amount"] for i in items))
            tax = _money(subtotal * 0.07)
            day = _day(rng)
            data = {
                "merchant_name": merchant,
                "transaction_date": day.isoformat(),
                "transaction_time": f"{rng.randrange(7, 22):02d}:{rng.randrange(60):02d}",
                "currency": "USD",
                "line_items": items,
                "subtotal": subtotal,
                "tax": tax,
                "total": _money(subtotal + tax),
                "payment_method": rng.choice(["visa", "mastercard", "cash", "amex"]),
            }
            docs.append(
                Doc(
                    key,
                    "receipt",
                    data,
                    filename,
                    party=merchant,
                    day=day,
                    amount=data["total"],
                    categories={category},
                    products={i["description"] for i in items},
                )
            )
        elif roll < 0.84:
            holder = rng.choice(holders)
            end = _day(rng).replace(day=28)
            start = end.replace(day=1)
            balance = opening = _money(rng.uniform(500, 9000))
            transactions = []
            for _ in range(rng.randint(8, 40)):
                payee = rng.choice(payees)
                amount = _money(-rng.uniform(4, 900))
                kind = rng.choice(["Card purchase", "Online payment", "Direct debit"])
                if rng.random() < 0.12:
                    kind, payee, amount = "Payroll deposit", rng.choice(CUSTOMERS), 2450.0
                balance = _money(balance + amount)
                transactions.append(
                    {
                        "date": start.replace(day=rng.randrange(1, 28)).isoformat(),
                        "description": f"{kind} {payee}",
                        "amount": amount,
                        "balance": balance,
                    }
                )
            data = {
                "bank_name": rng.choice(BANKS),
                "account_holder": holder,
                "account_number_last4": f"{rng.randrange(10000):04d}",
                "currency": "USD",
                "period_start": start.isoformat(),
                "period_end": end.isoformat(),
                "opening_balance": opening,
                "closing_balance": balance,
                "transactions": transactions,
            }
            docs.append(
                Doc(
                    key,
                    "bank_statement",
                    data,
                    filename,
                    party=data["bank_name"],
                    day=end,
                    amount=balance,
                    person=holder,
                )
            )
        elif roll < 0.91:
            id_type = rng.choice(ID_TYPES)
            person = rng.choice(holders) if rng.random() < 0.5 else _person(rng)
            data = {
                "id_type": id_type,
                "id_number": f"{rng.choice('ABCDEFGH')}{rng.randrange(1000000, 9999999)}",
                "full_name": person,
                "date_of_birth": date(
                    1960 + rng.randrange(45), rng.randrange(1, 13), 15
                ).isoformat(),
                "expiry_date": date(2027 + rng.randrange(8), rng.randrange(1, 13), 1).isoformat(),
                "issuing_authority": ISSUERS[id_type],
                "address": f"{rng.randrange(1, 400)} {rng.choice(HEADS)} Avenue",
            }
            docs.append(Doc(key, "id_card", data, filename, party=ISSUERS[id_type], person=person))
        else:
            title = rng.choice(FORM_TITLES)
            person = rng.choice(holders) if rng.random() < 0.5 else _person(rng)
            data = {
                "form_title": title,
                "fields": [
                    {"key": "Name", "value": person},
                    {"key": "Department", "value": rng.choice(DEPARTMENTS)},
                    {"key": "Date", "value": _day(rng).isoformat()},
                    {"key": "Approved by", "value": _person(rng)},
                ],
            }
            docs.append(Doc(key, "generic_form", data, filename, party=title, person=person))

    if not queries:
        return Corpus(docs, [], vendors)
    return Corpus(docs, _queries(random.Random(seed + 1), docs, vendors), vendors)


def _typo(rng: random.Random, word: str) -> str:
    """One letter dropped or two swapped, never the first letter."""
    while True:
        i = rng.randrange(2, len(word) - 1)
        if rng.random() < 0.5:
            wrong = word[:i] + word[i + 1 :]
        else:
            wrong = word[: i - 1] + word[i] + word[i - 1] + word[i + 1 :]
        if wrong != word:  # swapping a double letter changes nothing
            return wrong


def _queries(rng: random.Random, docs: list[Doc], vendors: dict[str, list[str]]) -> list[Query]:
    queries: list[Query] = []
    invoices = [d for d in docs if d.doc_type == "invoice"]
    receipts = [d for d in docs if d.doc_type == "receipt"]
    statements = [d for d in docs if d.doc_type == "bank_statement"]

    def add(category: str, text: str, relevant: list[Doc], **expect: Any) -> None:
        if relevant:
            queries.append(
                Query(
                    f"{category}-{len(queries):03d}",
                    category,
                    text,
                    {d.key: 1 for d in relevant},
                    expect,
                )
            )

    def month_of(d: Doc) -> tuple[int, int]:
        assert d.day is not None
        return d.day.year, d.day.month

    # known_item: one invoice by its number, typed the way people type it.
    for doc in rng.sample(invoices, 60):
        number = doc.data["invoice_number"]
        digits = "".join(ch for ch in number if ch.isdigit())
        spelling = rng.choice(
            [
                number,
                number.lower(),
                number.replace("-", " "),
                number.replace("-", ""),
                f"invoice #{number.rsplit('-', 1)[-1]}" if number.startswith("INV") else number,
                f"invoice {number}",
                digits if number.startswith("INV") or number.isdigit() else number.lower(),
            ]
        )
        add("known_item", spelling, [doc])

    # entity
    for vendor in rng.sample(sorted(vendors), 25):
        add("entity", f"{vendor} invoices", [d for d in invoices if d.party == vendor])
    merchants = sorted({d.party for d in receipts if d.party})
    for merchant in rng.sample(merchants, 15):
        add("entity", f"receipts from {merchant}", [d for d in receipts if d.party == merchant])
    people = sorted({d.person for d in statements if d.person})
    for person in rng.sample(people, 10):
        add(
            "entity",
            f"bank statements for {person}",
            [d for d in statements if d.person == person],
        )

    # structured: a condition that needs comparing numbers or dates.
    for doc in rng.sample(invoices, 18):
        year, month = month_of(doc)
        add(
            "structured",
            f"{doc.party} invoices in {MONTHS[month - 1]} {year}",
            [d for d in invoices if d.party == doc.party and month_of(d) == (year, month)],
            doc_types=["invoice"],
            date_from=date(year, month, 1).isoformat(),
        )
    for doc in rng.sample(invoices, 14):
        assert doc.amount is not None
        floor = int(doc.amount * 0.8 // 10 * 10)
        add(
            "structured",
            f"invoices over ${floor} from {doc.party}",
            [d for d in invoices if d.party == doc.party and (d.amount or 0) > floor],
            doc_types=["invoice"],
            amount_min=floor + 0.01,
        )
    for doc in rng.sample(receipts, 14):
        assert doc.amount is not None
        low, high = int(doc.amount * 0.7), int(doc.amount * 1.3) + 1
        add(
            "structured",
            f"{doc.party} receipts between ${low} and ${high}",
            [d for d in receipts if d.party == doc.party and low <= (d.amount or 0) <= high],
            doc_types=["receipt"],
            amount_min=float(low),
            amount_max=float(high),
        )
    for _ in range(10):
        year, quarter, floor = rng.choice([2025, 2026]), rng.randrange(1, 5), rng.choice([3, 5, 8])
        months = range(quarter * 3 - 2, quarter * 3 + 1)
        add(
            "structured",
            f"invoices over {floor}k in Q{quarter} {year}",
            [
                d
                for d in invoices
                if d.day
                and d.day.year == year
                and d.day.month in months
                and (d.amount or 0) > floor * 1000
            ],
            doc_types=["invoice"],
            amount_min=floor * 1000 + 0.01,
            date_from=date(year, quarter * 3 - 2, 1).isoformat(),
        )
    for doc in rng.sample(statements, 14):
        assert doc.day is not None
        add(
            "structured",
            f"bank statements for {doc.person} in {doc.day.year}",
            [
                d
                for d in statements
                if d.person == doc.person and d.day and d.day.year == doc.day.year
            ],
            doc_types=["bank_statement"],
            date_from=date(doc.day.year, 1, 1).isoformat(),
        )

    # item / question: a product bought from a vendor.
    asked = [
        "how much did we pay {vendor} for the {product}",
        "what did the {product} from {vendor} cost us",
        "when did we last order {product} from {vendor}",
        "find the bill {vendor} sent us for {product}",
    ]
    for i, doc in enumerate(rng.sample(invoices, 100)):
        product = rng.choice(sorted(doc.products))
        relevant = [d for d in invoices if d.party == doc.party and product in d.products]
        if i < 50:
            add("item", f"{product} from {doc.party}", relevant)
        else:
            add(
                "question",
                rng.choice(asked).format(vendor=doc.party, product=product.lower()),
                relevant,
            )

    # typo: an entity query with one letter wrong in the name.
    for vendor in rng.sample(sorted(vendors), 40):
        head, tail = vendor.split(" ", 1)
        add(
            "typo",
            f"{_typo(rng, head)} {tail} invoices",
            [d for d in invoices if d.party == vendor],
        )

    # concept: a category in words its documents do not contain.
    for category, spec in INVOICE_CATEGORIES.items():
        for concept in spec["concepts"]:
            add("concept", concept, [d for d in invoices if category in d.categories])
    for category, spec in RECEIPT_CATEGORIES.items():
        for concept in spec["concepts"]:
            add("concept", concept, [d for d in receipts if category in d.categories])
    return queries
