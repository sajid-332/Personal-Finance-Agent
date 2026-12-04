"""Synthetic demo datasets: reproducibility, manifest integrity, loader option."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from config import DEMO_DATA_DIR
from data.demo_generator import CATALOGS, END, generate_dataset, validate_and_write

PROFILES = {
    "student_campus": (1101, 12),
    "young_professional": (2202, 18),
    "family_household": (3303, 24),
    "small_business_owner": (4404, 15),
}


def _load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DEMO_DATA_DIR / f"{name}.csv")


def test_four_datasets_exist():
    files = sorted(p.name for p in DEMO_DATA_DIR.glob("*.csv"))
    assert files == sorted(f"{name}.csv" for name in PROFILES)


@pytest.mark.parametrize("name", list(PROFILES))
def test_datasets_are_seed_reproducible(name):
    """Regenerating with the documented seed must reproduce the exact CSV."""
    seed, months = PROFILES[name]
    regenerated = generate_dataset(name, seed, months)
    on_disk = _load_csv(name)
    pd.testing.assert_frame_equal(
        pd.DataFrame(regenerated), on_disk, check_dtype=False
    )


def test_manifest_matches_csvs():
    manifest = json.loads((DEMO_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for name, stats in manifest["datasets"].items():
        df = _load_csv(name)
        assert len(df) == stats["rows"]
        assert df["date"].min() >= "2024-01-01"
        assert df["date"].max() <= END.isoformat()
        assert stats["seed"] == PROFILES[name][0]
        missing = set(stats["category_counts"]) - set(df["category"].unique())
        assert not missing
        assert stats["duplicate_rate"] >= 0


def test_no_merchant_overlap_across_datasets():
    sets = {name: set(_load_csv(name)["description"]) for name in PROFILES}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sets[a] & sets[b]
            assert not overlap, f"{a} and {b} share merchants: {list(overlap)[:3]}"


def test_sign_convention_and_labels():
    """Every category must be a project category or Income; income rows negative."""
    from config import CATEGORIES, INCOME_CATEGORY

    valid = set(CATEGORIES) | {INCOME_CATEGORY}
    for name in PROFILES:
        df = _load_csv(name)
        bad = set(df["category"].unique()) - valid
        assert not bad, f"{name}: unknown categories {bad}"
        income = df[df["category"] == INCOME_CATEGORY]
        assert not income.empty, f"{name}: no income rows"
        assert (income["amount"] < 0).all(), f"{name}: income rows must be negative"


@pytest.mark.usefixtures("isolated_env")
def test_loader_demo_option_explicit_only():
    """Default training frame excludes demo rows; include_demo=True opts in."""
    from ml.categorizer import demo_csv_paths, load_training_frame

    paths = demo_csv_paths()
    assert len(paths) == 4

    demo_only_merchant = "Bulk electronics procurement"  # only in business dataset
    default_frame = load_training_frame()
    assert demo_only_merchant not in set(default_frame["description"])

    demo_frame = load_training_frame(include_demo=True)
    assert demo_only_merchant in set(demo_frame["description"])
    assert len(demo_frame) > len(default_frame)


@pytest.mark.usefixtures("isolated_env")
def test_manifest_can_be_regenerated_consistently():
    """validate_and_write must produce the same stats as the shipped manifest."""
    shipped = json.loads((DEMO_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    fresh = validate_and_write(write=False)
    for name, stats in fresh["datasets"].items():
        assert stats["rows"] == shipped["datasets"][name]["rows"]
    assert fresh["cross_dataset_merchant_overlap"] == {}


def test_generator_does_not_touch_raw_csv():
    """Generating demo data must never overwrite data/raw_transactions.csv."""
    raw = Path(__file__).resolve().parents[1] / "data" / "raw_transactions.csv"
    before = raw.read_bytes()
    validate_and_write(write=False)
    assert raw.read_bytes() == before
