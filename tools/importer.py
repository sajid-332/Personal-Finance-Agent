"""Idempotent transaction import.

Importing the same bank statement twice must not duplicate rows. Two layers
of protection:

1. **File fingerprint** - a SHA-256 over the normalized rows of the file.
   Re-uploading an identical file is a no-op.
2. **Row-level overlap check** - each row is keyed by
   ``(date, description, amount)`` plus an *occurrence index* for repeated
   identical rows inside one file. A file that partially overlaps the
   database (e.g. a re-downloaded statement) only contributes rows the
   database does not already contain.

Two legitimate purchases on the same day for the same amount at the same
merchant are **not silently discarded**: the first import stores both of
them, and every repeated row inside a file is returned as
``ambiguous_duplicates`` so the UI can flag it for review.
"""
from __future__ import annotations

from typing import Sequence

from db import (
    compute_fingerprint,
    fingerprint_seen,
    insert_transactions,
    record_import_batch,
    transaction_key_counts,
)


def _row_key(row: dict) -> tuple[str, str, float]:
    return (
        str(row["date"]).strip(),
        str(row["description"]).strip(),
        round(float(row["amount"]), 2),
    )


def import_rows(
    rows: Sequence[dict],
    filename: str | None = None,
    db_path=None,
) -> dict:
    """Import rows idempotently. Returns a plain dict for the UI / agent.

    Keys of the result:
    * ``already_imported``  - True when this exact file was imported before.
    * ``inserted``          - rows actually stored.
    * ``skipped_existing``  - rows already present in the database.
    * ``ambiguous_duplicates`` - repeated identical rows *inside* the file
      (candidate double charges; stored if new, flagged for review).
    * ``batch_id``          - import_batches.id for auditing.
    """
    rows = [dict(r) for r in rows]
    fingerprint = compute_fingerprint(rows)

    if fingerprint_seen(fingerprint, db_path):
        return {
            "tool": "import_rows",
            "ok": True,
            "already_imported": True,
            "inserted": 0,
            "skipped_existing": len(rows),
            "ambiguous_duplicates": [],
            "fingerprint": fingerprint,
            "summary": (
                f"Skipped: this file was already imported ({len(rows)} rows, no duplicates created)."
            ),
        }

    # Occurrence index for identical rows inside this file (0-based).
    seen_in_file: dict[tuple[str, str, float], int] = {}
    indexed: list[tuple[dict, tuple[str, str, float], int]] = []
    for row in rows:
        key = _row_key(row)
        occurrence = seen_in_file.get(key, 0)
        seen_in_file[key] = occurrence + 1
        indexed.append((row, key, occurrence))

    existing_counts = transaction_key_counts([k for _, k, _ in indexed], db_path)

    to_insert: list[dict] = []
    skipped = 0
    ambiguous: list[dict] = []
    for row, key, occurrence in indexed:
        if occurrence < existing_counts[key]:
            # Already in the database (same position among identical rows).
            skipped += 1
            if occurrence > 0:
                ambiguous.append(
                    {
                        "date": key[0],
                        "description": key[1],
                        "amount": key[2],
                        "reason": "Repeated row in file already present in the database",
                    }
                )
            continue
        if occurrence > 0:
            ambiguous.append(
                {
                    "date": key[0],
                    "description": key[1],
                    "amount": key[2],
                    "reason": "Repeated row in file - kept, but review whether it is a double charge",
                }
            )
        to_insert.append(row)

    batch_id = record_import_batch(
        fingerprint, filename, len(rows), len(to_insert), skipped, db_path
    )
    insert_transactions(to_insert, db_path=db_path, import_batch_id=batch_id)

    summary = f"Imported {len(to_insert)} new row(s); skipped {skipped} already stored."
    if ambiguous:
        summary += f" {len(ambiguous)} row(s) repeated inside the file - flagged for review."
    return {
        "tool": "import_rows",
        "ok": True,
        "already_imported": False,
        "inserted": len(to_insert),
        "skipped_existing": skipped,
        "ambiguous_duplicates": ambiguous,
        "batch_id": batch_id,
        "fingerprint": fingerprint,
        "summary": summary,
    }
