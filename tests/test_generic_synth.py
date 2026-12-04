from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from synthgate.generic_synth import generate_from_dataframe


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
