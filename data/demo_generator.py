#!/usr/bin/env python3
"""Generate four reproducible synthetic demo datasets.

All four CSVs land in ``data/demo_datasets/``; the existing
``data/raw_transactions.csv`` is never touched.

Each dataset has a distinct spending profile and a *completely separate*
merchant catalog (validated: zero merchant overlap across datasets):

====================  ====  =========================  ======================================
dataset               seed  period                     profile
====================  ====  =========================  ======================================
student_campus        1101  2025-01 .. 2025-12 (12m)   small amounts, food/entertainment heavy
young_professional    2202  2024-07 .. 2025-12 (18m)   mid-range, travel + shopping heavy
family_household      3303  2024-01 .. 2025-12 (24m)   groceries/bills/rent heavy, steady
small_business_owner  4404  2024-10 .. 2025-12 (15m)   irregular large amounts, high variance
====================  ====  =========================  ======================================

Schema matches the project (``date, description, amount, category``) with one
intentional extension: **negative amounts are money-in** (salary credits and
refunds, category ``Income`` for salary-like rows) - the analytics pipeline
splits on the sign (see ``analytics.py``).

All amounts are synthetic. No real transaction or personal data is used.

Usage:
    python data/demo_generator.py            # regenerate all four + manifest
    python data/demo_generator.py --check    # validate existing CSVs only
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent / "demo_datasets"
HEADER = ["date", "description", "amount", "category"]

# month-length anchor: every dataset ends in December 2025 so all months are
# "complete" (the forecaster drops the still-running month).
END = date(2025, 12, 31)


# --- merchant catalogs (one per dataset; no string shared between datasets) ----

CATALOGS: dict[str, dict[str, list[tuple[str, float, float]]]] = {
    "student_campus": {
        "Food": [
            ("Campus cafeteria lunch", 40, 160),
            ("Budget bites delivery", 60, 220),
            ("Noodle bar special", 80, 240),
        ],
        "Groceries": [("Campus convenience store", 100, 500), ("Bazar early-morning run", 150, 600)],
        "Rent": [("Hostel mess & seat rent", 3500, 4500)],
        "Travel": [("Bus fare card topup", 20, 90), ("Rickshaw fare", 30, 120), ("Leguna shared ride", 20, 80)],
        "Shopping": [("Secondhand book shop", 120, 650), ("Mobile accessories stall", 80, 500)],
        "Bills": [("Prepaid mobile topup", 50, 300), ("Hostel wifi share", 150, 300)],
        "Health": [("Campus medical center fee", 50, 400), ("Street pharmacy purchase", 30, 350)],
        "Entertainment": [("Cinema student ticket", 150, 350), ("Board game cafe hour", 100, 300), ("Cricket match ticket", 200, 600)],
        "Others": [("Photocopy & print shop", 10, 80), ("Stationery box", 40, 250)],
        "Income": [("Tutoring stipend credit", -9000, -7000)],
    },
    "young_professional": {
        "Food": [
            ("Bistro lunch set", 350, 900),
            ("Sushi bar dinner", 900, 2600),
            ("Cloud kitchen order", 250, 800),
            ("Coffee roastery cup", 180, 450),
        ],
        "Groceries": [("Fresh Mart weekly basket", 1200, 3800), ("Organic green grocery", 600, 2200)],
        "Rent": [("Apartment rent - Green Road flat", 18000, 22000)],
        "Travel": [
            ("Rideshare uberX trip", 150, 700),
            ("Domestic flight e-ticket", 4200, 9800),
            ("Intercity coach booking", 700, 2200),
        ],
        "Shopping": [
            ("Electronics webstore order", 900, 6500),
            ("Lifestyle brand outlet", 1200, 5200),
            ("Sneaker store drop", 1800, 7200),
        ],
        "Bills": [("Power utility bill", 900, 2400), ("Fiber broadband invoice", 1000, 1400), ("Mobile postpaid bill", 400, 900)],
        "Health": [("Gym membership charge", 1500, 2500), ("Dental clinic visit", 800, 4000)],
        "Entertainment": [("Streaming bundle fee", 400, 700), ("Concert e-ticket", 1200, 4000), (" Bowling alley night", 500, 1400)],
        "Others": [("Courier service fee", 60, 350), ("Gift wrapping studio", 200, 900)],
        "Income": [("Monthly salary credit - NovaTech Ltd", -68000, -55000)],
    },
    "family_household": {
        "Food": [
            ("Family dinner restaurant", 900, 2600),
            ("Weekend biryani house", 600, 1800),
            ("School canteen tab", 300, 900),
        ],
        "Groceries": [("Super bazar monthly stock", 4500, 12000), ("Vegetable wholesale trip", 800, 3000), ("Fish market morning buy", 700, 3200)],
        "Rent": [("House rent - Dhanmondi duplex", 32000, 38000)],
        "Travel": [
            ("Family CNG trip", 120, 420),
            ("Sylhet coach family booking", 4800, 9200),
            ("Airport taxi van", 1200, 2800),
        ],
        "Shopping": [("Kids clothing mall haul", 1500, 6000), ("Home appliance store", 2500, 14000)],
        "Bills": [("Electricity bill - family", 1800, 4200), ("Water & gas bill", 600, 1300), ("Home internet bill", 1100, 1600), ("Satellite TV package", 450, 750)],
        "Health": [("Family clinic consultation", 700, 3200), ("Pathology lab panel", 900, 4800), ("Optician store bill", 1200, 5200)],
        "Entertainment": [("Family movie tickets", 600, 1600), ("Amusement park day pass", 1800, 4600)],
        "Others": [("School tuition fee payment", 3500, 5200), ("Community donation", 300, 1500)],
        "Income": [("Monthly salary credit - Rahman Textile Mills", -105000, -88000)],
    },
    "small_business_owner": {
        "Food": [
            ("Client dinner - grill house", 1800, 6800),
            ("Executive lunch catering", 2200, 7800),
            ("Team iftar bulk order", 3200, 11000),
        ],
        "Groceries": [("Wholesale pantry supplier", 3800, 16000)],
        "Rent": [("Office space rent - Banani floor", 42000, 52000)],
        "Travel": [
            ("Business class air booking", 9800, 26000),
            ("Client visit cab day-hire", 900, 3200),
            ("Hotel invoice - outbound trip", 7800, 21000),
        ],
        "Shopping": [("Bulk electronics procurement", 9000, 38000), ("Office furniture outlet", 6000, 28000)],
        "Bills": [("Commercial electricity bill", 3600, 9800), ("Office fiber lease line", 4200, 5800), ("Warehouse utility bill", 1800, 5200)],
        "Health": [("Corporate health checkup", 2400, 8800), ("Emergency pharmacy invoice", 400, 2600)],
        "Entertainment": [("Client hospitality - golf club", 2800, 9800), ("Team outing expense", 2200, 7600)],
        "Others": [("Courier & logistics charge", 400, 2600), ("Legal retainer fee", 5000, 12000), ("Printing & stationery bulk", 700, 3800)],
        "Income": [("Business payout - owner drawings", -150000, -62000)],
    },
}

REFUND_MERCHANTS: dict[str, tuple[str, float, float]] = {
    "student_campus": ("Refund - secondhand book shop", -500, -150),
    "young_professional": ("Refund - electronics webstore order", -2600, -900),
    "family_household": ("Refund - kids clothing mall haul", -3000, -1200),
    "small_business_owner": ("Refund - bulk electronics procurement", -9000, -4000),
}

# average transactions per month per category
FREQUENCY: dict[str, dict[str, int]] = {
    "student_campus": {
        "Food": 14, "Groceries": 3, "Rent": 1, "Travel": 7, "Shopping": 2,
        "Bills": 2, "Health": 1, "Entertainment": 4, "Others": 3, "Income": 1,
    },
    "young_professional": {
        "Food": 10, "Groceries": 4, "Rent": 1, "Travel": 5, "Shopping": 4,
        "Bills": 3, "Health": 2, "Entertainment": 3, "Others": 2, "Income": 1,
    },
    "family_household": {
        "Food": 8, "Groceries": 6, "Rent": 1, "Travel": 3, "Shopping": 3,
        "Bills": 4, "Health": 3, "Entertainment": 2, "Others": 3, "Income": 1,
    },
    "small_business_owner": {
        "Food": 6, "Groceries": 2, "Rent": 1, "Travel": 5, "Shopping": 2,
        "Bills": 3, "Health": 1, "Entertainment": 2, "Others": 4, "Income": 2,
    },
}

SEASONALITY: dict[str, dict[int, float]] = {
    "Shopping": {11: 1.3, 12: 1.8},
    "Travel": {1: 1.5, 6: 1.4, 12: 1.2},
    "Entertainment": {12: 1.4},
    "Food": {12: 1.2},
}

# (months_ago_from_end, category, multiplier_range) -> oversized planted charges
PLANTED_ANOMALIES: dict[str, list[tuple[int, str, float]]] = {
    "student_campus": [(7, "Shopping", 30.0), (3, "Others", 45.0)],
    "young_professional": [(9, "Shopping", 25.0), (4, "Travel", 18.0), (2, "Food", 35.0)],
    "family_household": [(11, "Shopping", 22.0), (5, "Health", 30.0), (1, "Others", 26.0)],
    "small_business_owner": [(8, "Others", 15.0), (3, "Travel", 12.0)],
}

PLANTED_DUPLICATES = {"student_campus": 3, "young_professional": 4, "family_household": 4, "small_business_owner": 5}


def _month_add(d: date, n: int) -> date:
    total = d.year * 12 + (d.month - 1) + n
    return date(total // 12, total % 12 + 1, 1)


def generate_dataset(name: str, seed: int, months: int) -> list[dict]:
    """Deterministic transaction list for one profile (fixed date range)."""
    rng = random.Random(seed)
    catalog = CATALOGS[name]
    freq = FREQUENCY[name]

    last_month = _month_add(END, 0)
    first_month = _month_add(END, -(months - 1))

    txns: list[dict] = []
    cursor = first_month
    while cursor <= last_month:
        for category, base in freq.items():
            seasonal = SEASONALITY.get(category, {}).get(cursor.month, 1.0)
            count = max(1, round(base * seasonal * rng.uniform(0.7, 1.3)))
            for _ in range(count):
                day = rng.randint(1, 28)
                merchant, low, high = rng.choice(catalog[category])
                amount = round(rng.triangular(abs(low), abs(high), abs(low) + (abs(high) - abs(low)) * 0.4), 2)
                amount = -amount if low < 0 else amount  # money-in rows are negative
                txns.append(
                    {
                        "date": cursor.replace(day=day).isoformat(),
                        "description": merchant.strip(),
                        "amount": amount,
                        "category": category,
                    }
                )
        cursor = _month_add(cursor, 1)

    # occasional refunds of real purchases (negative amounts, own catalog)
    refund_merchant, r_low, r_high = REFUND_MERCHANTS[name]
    n_refunds = max(1, months // 6)
    for _ in range(n_refunds):
        month_offset = rng.randint(0, months - 1)
        d = _month_add(first_month, month_offset).replace(day=rng.randint(2, 27))
        amount = round(rng.uniform(abs(r_high), abs(r_low)), 2)
        txns.append(
            {
                "date": d.isoformat(),
                "description": refund_merchant,
                "amount": -amount,
                "category": "Shopping",
            }
        )

    # planted oversized anomalies
    for months_ago, category, multiplier in PLANTED_ANOMALIES[name]:
        merchants = [m for m in catalog[category] if m[1] > 0]
        merchant, low, high = rng.choice(merchants)
        amount = round(high * multiplier, 2)
        d = _month_add(last_month, -months_ago).replace(day=rng.randint(2, 27))
        txns.append({"date": d.isoformat(), "description": merchant + " (flagship)", "amount": amount, "category": category})

    # planted duplicate charges (same merchant+amount, next day)
    candidates = [t for t in txns if t["category"] in {"Food", "Shopping", "Entertainment"} and t["amount"] > 0]
    for base in rng.sample(candidates, min(PLANTED_DUPLICATES[name], len(candidates))):
        txns.append({**base, "date": (date.fromisoformat(base["date"]) + timedelta(days=1)).isoformat()})

    txns.sort(key=lambda t: (t["date"], t["description"]))
    return txns


def _stats(txns: list[dict]) -> dict:
    """Validation statistics for one dataset."""
    frame_categories = Counter(t["category"] for t in txns)
    expenses = [t for t in txns if t["amount"] > 0]
    inflow = [t for t in txns if t["amount"] < 0]
    # duplicate rate: same description+amount within 24h
    dupes = 0
    seen: dict[tuple[str, str, float], str] = {}
    for t in txns:
        key = (t["date"], t["description"], round(t["amount"], 2))
        d = date.fromisoformat(t["date"])
        for offset in range(0, 2):
            prior = (d - timedelta(days=offset)).isoformat()
            if seen.get((prior, key[1], key[2])):
                dupes += 1
                break
        seen[key] = t["date"]
    return {
        "rows": len(txns),
        "date_min": txns[0]["date"],
        "date_max": txns[-1]["date"],
        "category_counts": dict(sorted(frame_categories.items())),
        "expense_rows": len(expenses),
        "income_rows": len(inflow),
        "amount_min": round(min(t["amount"] for t in txns), 2),
        "amount_max": round(max(t["amount"] for t in txns), 2),
        "merchants": len({t["description"] for t in txns}),
        "duplicate_rows": dupes,
        "duplicate_rate": round(dupes / len(txns), 4),
    }


def validate_and_write(write: bool = True) -> dict:
    """Generate all four datasets, validate them, write CSVs + manifest.json.

    Returns the manifest dict. Raises AssertionError when a validation fails
    so a broken dataset can never silently ship.
    """
    profiles = {
        "student_campus": (1101, 12),
        "young_professional": (2202, 18),
        "family_household": (3303, 24),
        "small_business_owner": (4404, 15),
    }
    merchant_sets: dict[str, set[str]] = {}
    manifest: dict = {
        "schema": HEADER,
        "sign_convention": "amount > 0 = expense; amount < 0 = money in (salary/refund)",
        "synthetic": True,
        "datasets": {},
    }

    if write:
        DEMO_DIR.mkdir(parents=True, exist_ok=True)

    for name, (seed, months) in profiles.items():
        txns = generate_dataset(name, seed, months)
        stats = _stats(txns)

        # --- validation gates -----------------------------------------
        assert stats["rows"] > 100, f"{name}: too few rows ({stats['rows']})"
        assert stats["date_min"] >= "2024-01-01" and stats["date_max"] <= END.isoformat(), name
        missing = set(CATALOGS[name]) - set(stats["category_counts"])
        assert not missing, f"{name}: categories missing {missing}"
        assert stats["income_rows"] >= months, f"{name}: no income rows"
        assert all(t["amount"] != 0 for t in txns), f"{name}: zero amounts present"
        assert stats["duplicate_rows"] >= PLANTED_DUPLICATES[name], f"{name}: dupes missing"

        merchant_sets[name] = {t["description"] for t in txns}
        if write:
            path = DEMO_DIR / f"{name}.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=HEADER)
                writer.writeheader()
                writer.writerows(txns)
            stats["file"] = f"demo_datasets/{name}.csv"
            stats["seed"] = seed
            stats["months"] = months
            stats["regenerate_command"] = "python data/demo_generator.py"
        manifest["datasets"][name] = stats

    # cross-dataset merchant overlap must be zero
    names = list(merchant_sets)
    overlap: dict[str, list[str]] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = sorted(merchant_sets[a] & merchant_sets[b])
            if shared:
                overlap[f"{a} ∩ {b}"] = shared
    manifest["cross_dataset_merchant_overlap"] = overlap
    assert not overlap, f"merchant catalogs overlap across datasets: {overlap}"

    if write:
        manifest_path = DEMO_DIR / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the four demo datasets.")
    parser.add_argument("--check", action="store_true", help="validate existing CSVs only")
    args = parser.parse_args()

    if args.check:
        manifest = json.loads((DEMO_DIR / "manifest.json").read_text(encoding="utf-8"))
        ok = True
        for name, stats in manifest["datasets"].items():
            path = DEMO_DIR / f"{name}.csv"
            with path.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if len(rows) != stats["rows"]:
                print(f"FAIL {name}: {len(rows)} rows, manifest says {stats['rows']}")
                ok = False
        print("manifest check:", "OK" if ok else "FAILED")
        raise SystemExit(0 if ok else 1)

    manifest = validate_and_write(write=True)
    for name, stats in manifest["datasets"].items():
        print(
            f"{name:<22} rows={stats['rows']:<4} merchants={stats['merchants']:<3} "
            f"{stats['date_min']}..{stats['date_max']} dup_rate={stats['duplicate_rate']}"
        )
    print(f"cross-dataset merchant overlap: {manifest['cross_dataset_merchant_overlap'] or 'none'}")
    print(f"Manifest + 4 CSVs written to {DEMO_DIR}")


if __name__ == "__main__":
    main()
