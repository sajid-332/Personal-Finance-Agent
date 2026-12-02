#!/usr/bin/env python3
"""Synthetic bank statement generator.

Creates a realistic transaction history (default 18 months) with:

* per-category merchants and plausible amount ranges,
* monthly seasonality (December shopping spike, January travel, ...),
* a few injected oversized anomalies,
* duplicate charges (same merchant and amount on consecutive days).

The generator only uses the standard library so it can run anywhere.

Usage:
    python data/synthetic_generator.py --months 18 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

RAW_CSV_PATH = Path(__file__).resolve().parent / "raw_transactions.csv"

# category -> [(merchant, min_amount, max_amount), ...]
MERCHANTS: dict[str, list[tuple[str, float, float]]] = {
    "Food": [
        ("Swiggy order", 180, 650),
        ("Zomato order", 150, 600),
        ("Kacchi Bhai restaurant", 300, 1200),
        ("Starbucks coffee", 200, 700),
        ("Pizza Hut delivery", 450, 1500),
    ],
    "Groceries": [
        ("Aldi supermarket", 800, 3200),
        ("Big Bazaar grocery run", 600, 2800),
        ("AMPM Kirana store", 150, 900),
    ],
    "Rent": [
        ("House rent - Landlord transfer", 18000, 22000),
    ],
    "Travel": [
        ("Uber ride", 90, 450),
        ("Pathao ride", 60, 300),
        ("IndiGo airlines booking", 3500, 9500),
        ("Bangladesh Railway ticket", 200, 1800),
    ],
    "Shopping": [
        ("Amazon order", 400, 4500),
        ("Daraz order", 300, 3800),
        ("H&M store purchase", 900, 5500),
        ("Decathlon sports gear", 600, 4200),
    ],
    "Bills": [
        ("Electricity bill DPDC", 700, 2600),
        ("Internet bill Link3", 900, 1200),
        ("Grameenphone recharge", 200, 800),
        ("Water bill WASA", 250, 500),
    ],
    "Health": [
        ("Apollo Pharmacy", 200, 1800),
        ("Square Hospital visit", 1500, 9000),
        ("Labaid diagnostic test", 500, 4500),
    ],
    "Entertainment": [
        ("Netflix subscription", 460, 640),
        ("Steam game purchase", 300, 2200),
        ("Star Cineplex tickets", 300, 900),
        ("Spotify premium", 150, 200),
    ],
    "Others": [
        ("ATM withdrawal", 500, 3000),
        ("bKash send money", 200, 2500),
        ("Stationery shop", 100, 700),
    ],
}

# category -> average number of transactions per month
MONTHLY_FREQUENCY: dict[str, int] = {
    "Food": 12,
    "Groceries": 4,
    "Rent": 1,
    "Travel": 6,
    "Shopping": 5,
    "Bills": 4,
    "Health": 2,
    "Entertainment": 4,
    "Others": 3,
}

# category -> {month: multiplier} for seasonal spikes
SEASONALITY: dict[str, dict[int, float]] = {
    "Shopping": {11: 1.3, 12: 1.8},
    "Travel": {1: 1.6, 6: 1.4},
    "Entertainment": {12: 1.5},
    "Food": {12: 1.2},
}

# (months_ago, description, category, amount) - planted outliers for the demo
INJECTED_ANOMALIES: list[tuple[int, str, str, float]] = [
    (6, "Luxury watch duty free purchase", "Shopping", 185000.0),
    (3, "Unknown POS charge POS-9912", "Others", 46500.0),
    (1, "Private clinic emergency deposit", "Health", 128900.0),
]

HEADER = ["date", "description", "amount", "category"]


def _shift_months(d: date, n: int) -> date:
    """Return the first day of the month ``n`` months away from ``d``'s month."""
    total = d.year * 12 + (d.month - 1) + n
    return date(total // 12, total % 12 + 1, 1)


def _inject_duplicates(txns: list[dict], rng: random.Random, n: int = 3) -> None:
    """Repeat a few Food/Shopping charges on the next day with the same amount."""
    candidates = [t for t in txns if t["category"] in {"Food", "Shopping"}]
    if not candidates:
        return
    for base in rng.sample(candidates, min(n, len(candidates))):
        next_day = date.fromisoformat(base["date"]) + timedelta(days=1)
        txns.append({**base, "date": next_day.isoformat()})


def _inject_anomalies(txns: list[dict], rng: random.Random, last_month_start: date) -> None:
    for months_ago, description, category, amount in INJECTED_ANOMALIES:
        day = rng.randint(2, 27)
        d = _shift_months(last_month_start, -months_ago).replace(day=day)
        txns.append(
            {"date": d.isoformat(), "description": description, "amount": amount, "category": category}
        )


def generate_transactions(months: int = 18, seed: int = 42) -> list[dict]:
    """Generate ``months`` months of transactions up to (and including) today's month."""
    rng = random.Random(seed)
    today = date.today()
    last_month_start = _shift_months(today, 0)
    first_month_start = _shift_months(last_month_start, -(months - 1))

    txns: list[dict] = []
    cursor = first_month_start
    while cursor <= last_month_start:
        for category, base_freq in MONTHLY_FREQUENCY.items():
            seasonal = SEASONALITY.get(category, {}).get(cursor.month, 1.0)
            count = max(1, round(base_freq * seasonal * rng.uniform(0.75, 1.25)))
            for _ in range(count):
                txn_date = cursor.replace(day=rng.randint(1, 28))
                if txn_date > today:
                    continue
                merchant, low, high = rng.choice(MERCHANTS[category])
                amount = round(rng.triangular(low, high, low + (high - low) * 0.4), 2)
                txns.append(
                    {
                        "date": txn_date.isoformat(),
                        "description": merchant,
                        "amount": amount,
                        "category": category,
                    }
                )
        cursor = _shift_months(cursor, 1)

    _inject_duplicates(txns, rng)
    _inject_anomalies(txns, rng, last_month_start)
    txns.sort(key=lambda t: (t["date"], t["description"]))
    return txns


def save_csv(txns: list[dict], path: Path = RAW_CSV_PATH) -> Path:
    """Write transactions to CSV with ground-truth category labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(txns)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic bank statement CSV.")
    parser.add_argument("--months", type=int, default=18, help="history length in months")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    parser.add_argument("--out", type=Path, default=RAW_CSV_PATH, help="output CSV path")
    args = parser.parse_args()

    txns = generate_transactions(months=args.months, seed=args.seed)
    path = save_csv(txns, args.out)

    counts = Counter(t["category"] for t in txns)
    print(f"Wrote {len(txns)} transactions to {path}")
    for category, n in counts.most_common():
        print(f"  {category:<15} {n}")
    print(f"Injected anomalies: {len(INJECTED_ANOMALIES)}")


if __name__ == "__main__":
    main()
