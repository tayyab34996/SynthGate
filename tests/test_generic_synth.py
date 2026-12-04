from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from synthgate.generic_synth import (
    generate_from_dataframe,
    list_dataset_versions,
    save_dataset_version,
)


def test_generic_synth_preserves_types_bounds_and_correlations() -> None:
    rng = np.random.default_rng(7)
    qty = rng.integers(1, 20, size=120)
    price = qty * 10.5 + rng.normal(0, 1.0, size=120)
    frame = pd.DataFrame(
        {
            "ingredient": rng.choice(["flour", "sugar", "salt", "butter"], size=120),
            "quantity": qty,
            "cost": np.round(price, 2),
            "constant_flag": 1,
        }
    )

    result = generate_from_dataframe(frame, num_rows=80, seed=123)
    syn = result.synthetic

    assert len(syn) == 80
    assert list(syn.columns) == list(frame.columns)
    assert syn.isna().sum().sum() == 0
    assert pd.api.types.is_integer_dtype(syn["quantity"])
    assert syn["quantity"].min() >= frame["quantity"].min()
    assert syn["quantity"].max() <= frame["quantity"].max()
    assert syn["cost"].min() >= frame["cost"].min()
    assert syn["cost"].max() <= frame["cost"].max()
    assert set(syn["constant_flag"].unique()) == {1}
    assert set(syn["ingredient"].unique()).issubset(set(frame["ingredient"].unique()))
    assert result.report["mean_correlation_diff"] is not None
    assert result.report["mean_correlation_diff"] < 0.2


def test_generic_synth_handles_all_text_and_missing_values() -> None:
    frame = pd.DataFrame(
        {
            "item": ["apple", "banana", "carrot", None, "apple"],
            "unit": ["kg", "kg", "g", "g", "kg"],
        }
    )

    result = generate_from_dataframe(frame, num_rows=25, seed=42)
    assert len(result.synthetic) == 25
    assert list(result.synthetic.columns) == ["item", "unit"]
    assert result.synthetic["unit"].isna().sum() == 0


def test_generic_synth_rejects_empty_dataframe() -> None:
    with pytest.raises(ValueError, match="at least 1 row"):
        generate_from_dataframe(pd.DataFrame(), num_rows=10)


def test_dataset_versioning_records_sha256_lineage(tmp_path: Path) -> None:
    source = pd.DataFrame({"item": ["a", "b", "c"], "val": [1, 2, 3]})
    result = generate_from_dataframe(source, num_rows=5, seed=42)
    entry = save_dataset_version(
        source,
        result.synthetic,
        dataset_name="sample.csv",
        report=result.report,
        versions_dir=tmp_path,
    )
    assert entry["version_id"] == "v1"
    assert len(entry["source_sha256"]) == 12
    assert len(entry["synthetic_sha256"]) == 12
    assert (tmp_path / f"{entry['version_id']}_sample_{entry['synthetic_sha256']}.csv").is_file()
    versions = list_dataset_versions(tmp_path)
    assert len(versions) == 1
    assert versions[0]["version_id"] == "v1"
