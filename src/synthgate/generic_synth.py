"""Domain-agnostic tabular synthetic data generator with quality and privacy guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


@dataclass(frozen=True)
class GenericGenerationResult:
    """Container for generated synthetic data and its quality/privacy report."""

    synthetic: pd.DataFrame
    report: dict[str, Any]


def _is_integer_series(series: pd.Series) -> bool:
    """Return True when a numeric series contains only whole numbers."""
    non_null = series.dropna()
    if non_null.empty:
        return False
    if pd.api.types.is_integer_dtype(series):
        return True
    return bool(np.all(np.isclose(non_null.to_numpy(dtype=float) % 1.0, 0.0)))


def _sample_numeric_copula(
    frame: pd.DataFrame,
    numeric_cols: list[str],
    num_rows: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Sample numeric columns via a rank-based Gaussian copula preserving bounds."""
    if not numeric_cols:
        return pd.DataFrame(index=range(num_rows))

    result = pd.DataFrame(index=range(num_rows))
    varying_cols: list[str] = []
    null_rates: dict[str, float] = {}
    int_cols: set[str] = set()
    bounds: dict[str, tuple[float, float]] = {}

    for col in numeric_cols:
        series = pd.to_numeric(frame[col], errors="coerce")
        null_rates[col] = float(series.isna().mean())
        non_null = series.dropna()
        if non_null.empty:
            result[col] = np.nan
            continue
        col_min = float(non_null.min())
        col_max = float(non_null.max())
        bounds[col] = (col_min, col_max)
        if _is_integer_series(non_null):
            int_cols.add(col)
        if col_min == col_max or len(non_null) < 2:
            val: int | float = int(round(col_min)) if col in int_cols else col_min
            result[col] = val
        else:
            varying_cols.append(col)

    if varying_cols:
        clean = frame[varying_cols].apply(pd.to_numeric, errors="coerce")
        medians = clean.median().fillna(0.0)
        filled = clean.fillna(medians)

        n_quantiles = max(2, min(len(filled), 1000))
        transformer = QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        normal_space = transformer.fit_transform(filled.to_numpy(dtype=float))
        mean_vec = np.mean(normal_space, axis=0)
        if normal_space.shape[0] > 1:
            cov = np.cov(normal_space, rowvar=False)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            cov = cov + np.eye(cov.shape[0]) * 1e-6
        else:
            cov = np.eye(len(varying_cols))

        sampled_normal = rng.multivariate_normal(mean_vec, cov, size=num_rows)
        sampled_orig = transformer.inverse_transform(sampled_normal)

        for idx, col in enumerate(varying_cols):
            col_min, col_max = bounds[col]
            values = np.clip(sampled_orig[:, idx], col_min, col_max)
            if col in int_cols:
                values = np.rint(values)
            result[col] = values

    for col in numeric_cols:
        rate = null_rates.get(col, 0.0)
        if rate > 0.0 and col in result.columns:
            mask = rng.random(num_rows) < rate
            result.loc[mask, col] = np.nan
        if col in int_cols and rate == 0.0 and col in result.columns:
            result[col] = result[col].astype(int)

    return result[numeric_cols]


def _sample_categorical(
    series: pd.Series,
    num_rows: int,
    rng: np.random.Generator,
) -> pd.Series:
    """Sample categorical/text values matching observed frequencies and missingness."""
    null_rate = float(series.isna().mean())
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return pd.Series([np.nan] * num_rows, index=range(num_rows))

    counts = non_null.value_counts(normalize=True)
    choices = counts.index.to_numpy()
    probs = counts.to_numpy(dtype=float)
    probs = probs / probs.sum()

    sampled = rng.choice(choices, size=num_rows, replace=True, p=probs)
    out = pd.Series(sampled, index=range(num_rows), dtype=object)
    if null_rate > 0.0:
        mask = rng.random(num_rows) < null_rate
        out.loc[mask] = np.nan
    return out


def _compute_exact_copy_rate(source: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    """Measure the fraction of synthetic rows that exactly match any source row."""
    if source.empty or synthetic.empty:
        return 0.0
    src_norm = source.fillna("__NA__").astype(str).agg("|".join, axis=1)
    syn_norm = synthetic.fillna("__NA__").astype(str).agg("|".join, axis=1)
    src_set = set(src_norm.tolist())
    matches = sum(1 for row in syn_norm.tolist() if row in src_set)
    return round(matches / len(synthetic), 4)


def _mean_correlation_diff(
    source: pd.DataFrame,
    synthetic: pd.DataFrame,
    numeric_cols: list[str],
) -> float | None:
    """Compute mean absolute difference between source and synthetic correlation matrices."""
    varying = [
        c
        for c in numeric_cols
        if source[c].dropna().nunique() > 1 and synthetic[c].dropna().nunique() > 1
    ]
    if len(varying) < 2:
        return None
    src_corr = source[varying].corr().fillna(0.0).to_numpy()
    syn_corr = synthetic[varying].corr().fillna(0.0).to_numpy()
    return round(float(np.mean(np.abs(src_corr - syn_corr))), 4)


def generate_from_dataframe(
    source: pd.DataFrame,
    num_rows: int = 100,
    seed: int = 42,
) -> GenericGenerationResult:
    """Generate synthetic tabular rows from any non-empty DataFrame."""
    if source.empty or len(source.columns) == 0:
        raise ValueError("Uploaded dataset must have at least 1 row and 1 column.")
    if num_rows < 1:
        raise ValueError("num_rows must be at least 1.")

    clean_source = source.copy()
    clean_source.columns = [str(col).strip() for col in clean_source.columns]
    rng = np.random.default_rng(seed)

    numeric_cols = [
        col for col in clean_source.columns if pd.api.types.is_numeric_dtype(clean_source[col])
    ]
    categorical_cols = [col for col in clean_source.columns if col not in numeric_cols]

    num_frame = _sample_numeric_copula(clean_source, numeric_cols, num_rows, rng)
    cat_data = {
        col: _sample_categorical(clean_source[col], num_rows, rng) for col in categorical_cols
    }
    cat_frame = pd.DataFrame(cat_data, index=range(num_rows))

    synthetic = pd.concat([num_frame, cat_frame], axis=1)[clean_source.columns]

    report: dict[str, Any] = {
        "source_rows": int(len(clean_source)),
        "generated_rows": int(len(synthetic)),
        "columns": int(len(clean_source.columns)),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "null_cells_in_generated": int(synthetic.isna().sum().sum()),
        "exact_copy_rate": _compute_exact_copy_rate(clean_source, synthetic),
        "mean_correlation_diff": _mean_correlation_diff(clean_source, synthetic, numeric_cols),
    }
    return GenericGenerationResult(synthetic=synthetic, report=report)
