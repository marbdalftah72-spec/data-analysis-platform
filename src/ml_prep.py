"""
ml_prep -- machine-learning data preparation in pure standard-library Python.

Module 5/8 of the mega DATA ANALYSIS PLATFORM.

This module deliberately depends on nothing outside the Python standard
library.  Data is represented the way the rest of the platform represents
it: a *matrix* is a list of rows, each row is a list (or tuple) of cells,
and a *target* ``y`` is a flat list.  Cells may be ``int``, ``float``,
``str``, ``bool``, ``datetime``/``date`` objects or ``None`` (missing).

Every transformer follows the familiar scikit-learn contract::

    transformer.fit(X, y=None)          -> self
    transformer.transform(X)            -> new matrix (input never mutated)
    transformer.fit_transform(X, y)     -> fit, then transform
    transformer.get_feature_names_out() -> list[str] | None

Areas covered
-------------
* Scalers ............ Standard, MinMax, Robust, MaxAbs, row Normalizer,
                       Power (Yeo-Johnson / Box-Cox flavoured).
* Encoders ........... One-hot, ordinal, label, target (smoothed),
                       frequency and binary encoding.
* Imputation ......... mean / median / most-frequent / constant, optional
                       missingness indicators, and k-NN imputation.
* Outliers ........... IQR / z-score / quantile clipping and winsorising.
* Feature engineering  polynomial & interaction terms, date-part
                       extraction, binning/discretisation, log and ratio
                       features.
* Splitting & CV ..... shuffled / stratified train-test split, KFold,
                       StratifiedKFold, GroupKFold, TimeSeriesSplit,
                       ShuffleSplit, LeaveOneOut, cross_val_score.
* Composition ........ Pipeline, ColumnTransformer, FeatureUnion.
* Feature selection .. variance threshold, correlation pruning,
                       mutual-information approximation, SelectKBest.
* Class imbalance .... random over/under-sampling, SMOTE, Tomek links,
                       balanced class / sample weights.

Numerical conventions
---------------------
* Population standard deviation (ddof=0) is used by scalers, matching
  scikit-learn.  Sample variance (ddof=1) is available via helpers.
* Quantiles use linear interpolation between closest ranks (the
  ``numpy.quantile`` default, method="linear").
* Constant columns never cause division by zero: their scale becomes 1.
* Missing values are ``None`` and float ``NaN``.  Transformers that
  cannot handle missing data raise a clear ``ValueError`` instead of
  silently propagating NaNs -- impute first, then scale.
"""

from __future__ import annotations

import copy
import math
import random
from collections import Counter, defaultdict
from datetime import date, datetime

__all__ = [
    # helpers
    "is_missing", "validate_matrix", "column_values", "mean", "median",
    "variance", "std", "quantile", "correlation", "mutual_information",
    # scalers
    "StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler",
    "Normalizer", "PowerTransformer",
    # encoders
    "OneHotEncoder", "OrdinalEncoder", "LabelEncoder", "TargetEncoder",
    "FrequencyEncoder", "BinaryEncoder",
    # imputation / outliers
    "SimpleImputer", "KNNImputer", "OutlierClipper", "Winsorizer",
    # feature engineering
    "PolynomialFeatures", "InteractionFeatures", "DatePartsExtractor",
    "KBinsDiscretizer", "LogTransformer", "RatioFeatures",
    # splitting / cross-validation
    "train_test_split", "KFold", "StratifiedKFold", "GroupKFold",
    "TimeSeriesSplit", "ShuffleSplit", "StratifiedShuffleSplit",
    "LeaveOneOut", "cross_val_score", "cross_validate",
    # composition
    "Pipeline", "make_pipeline", "ColumnTransformer", "FeatureUnion",
    # feature selection
    "VarianceThreshold", "CorrelationSelector", "MutualInfoSelector",
    "SelectKBest", "f_classif_scores", "f_regression_scores", "chi2_scores",
    # imbalance
    "RandomOverSampler", "RandomUnderSampler", "SMOTE", "TomekLinks",
    "compute_class_weight", "compute_sample_weight",
]


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def is_missing(value) -> bool:
    """Return True for the two missing sentinels: ``None`` and NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_matrix(X, *, allow_missing=False, allow_strings=False,
                    name="X"):
    """Validate a list-of-rows matrix and return ``(n_rows, n_cols)``.

    Raises ``ValueError`` with an actionable message for empty, ragged,
    non-numeric or (unless allowed) missing-containing input.
    """
    if X is None:
        raise ValueError(f"{name} must not be None")
    rows = list(X)
    if not rows:
        raise ValueError(f"{name} must contain at least one row")
    n_cols = None
    for i, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise ValueError(
                f"{name}[{i}] is not a row sequence: {row!r}; "
                "expected a list of lists")
        cells = list(row)
        if n_cols is None:
            if not cells:
                raise ValueError(f"{name} rows must not be empty")
            n_cols = len(cells)
        elif len(cells) != n_cols:
            raise ValueError(
                f"{name} is ragged: row 0 has {n_cols} columns but "
                f"row {i} has {len(cells)}")
        for j, cell in enumerate(cells):
            if is_missing(cell):
                if not allow_missing:
                    raise ValueError(
                        f"{name}[{i}][{j}] is missing; impute missing "
                        "values before this step")
                continue
            if _is_number(cell) or isinstance(cell, bool):
                continue
            if allow_strings and isinstance(cell, (str, date)):
                continue
            raise ValueError(
                f"{name}[{i}][{j}]={cell!r} is not numeric"
                + ("" if allow_strings else
                   "; encode categorical columns first"))
    return len(rows), n_cols


def _as_rows(X):
    """Copy a matrix into a fresh list of lists (never mutate caller data)."""
    return [list(row) for row in X]


def column_values(X, j):
    """Return column ``j`` of matrix ``X`` as a list."""
    return [row[j] for row in X]


def mean(values) -> float:
    vals = [float(v) for v in values if not is_missing(v)]
    if not vals:
        raise ValueError("mean of no values")
    return sum(vals) / len(vals)


def median(values) -> float:
    return quantile(values, 0.5)


def quantile(values, q: float) -> float:
    """Linear-interpolation quantile; ``q`` in [0, 1], missing ignored."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    vals = sorted(float(v) for v in values if not is_missing(v))
    if not vals:
        raise ValueError("quantile of no values")
    if len(vals) == 1:
        return vals[0]
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def variance(values, ddof: int = 0) -> float:
    vals = [float(v) for v in values if not is_missing(v)]
    if len(vals) - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    mu = sum(vals) / len(vals)
    return sum((v - mu) ** 2 for v in vals) / (len(vals) - ddof)


def std(values, ddof: int = 0) -> float:
    return math.sqrt(variance(values, ddof=ddof))


def correlation(xs, ys) -> float:
    """Pearson correlation of two equal-length numeric sequences.

    Pairs with a missing side are dropped.  Returns 0.0 when either side
    is constant (correlation undefined) rather than NaN.
    """
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if not is_missing(x) and not is_missing(y)]
    if len(pairs) < 2:
        return 0.0
    mx = sum(p[0] for p in pairs) / len(pairs)
    my = sum(p[1] for p in pairs) / len(pairs)
    num = sum((x - mx) * (y - my) for x, y in pairs)
    den = math.sqrt(sum((x - mx) ** 2 for x, _ in pairs)
                    * sum((y - my) ** 2 for _, y in pairs))
    return num / den if den > 0 else 0.0


def _sorted_categories(values):
    """Deterministically sort distinct category values.

    Homogeneous comparable values sort naturally; mixed-type columns fall
    back to (type name, repr) so ordering is still stable across runs.
    """
    uniq = list(dict.fromkeys(values))
    try:
        return sorted(uniq)
    except TypeError:
        return sorted(uniq, key=lambda v: (type(v).__name__, repr(v)))


def _mode(values):
    """Most frequent value; ties break towards the smallest category."""
    counts = Counter(values)
    best = max(counts.values())
    return _sorted_categories([v for v, c in counts.items() if c == best])[0]


def _check_fitted(obj, *attrs):
    if any(not hasattr(obj, a) for a in attrs):
        raise ValueError(f"{type(obj).__name__} is not fitted yet; "
                         "call fit(X) first")


def _check_n_features(obj, n_cols):
    expected = getattr(obj, "n_features_in_", None)
    if expected is not None and n_cols != expected:
        raise ValueError(
            f"{type(obj).__name__} was fitted on {expected} features "
            f"but transform received {n_cols}")


class BaseTransformer:
    """Common fit/transform plumbing shared by every transformer."""

    def fit(self, X, y=None):  # pragma: no cover - overridden
        raise NotImplementedError

    def transform(self, X):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None):
        names = getattr(self, "feature_names_out_", None)
        if names is not None:
            return list(names)
        n = getattr(self, "n_features_in_", None)
        if input_features is not None:
            return list(input_features)
        return [f"x{i}" for i in range(n)] if n else None

    def _remember_input(self, X, n_cols, feature_names=None):
        self.n_features_in_ = n_cols
        if feature_names is not None:
            self.feature_names_in_ = list(feature_names)
        return self


# ---------------------------------------------------------------------------
# Scalers
# ---------------------------------------------------------------------------

class StandardScaler(BaseTransformer):
    """Standardise columns to zero mean / unit variance (z-scores).

    Parameters
    ----------
    with_mean, with_std : centre / scale toggles (turn ``with_mean`` off
        for already-centred or sparse-like data).
    """

    def __init__(self, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X, y=None):
        n_rows, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.mean_ = [mean(column_values(rows, j)) for j in range(n_cols)]
        self.var_ = [variance(column_values(rows, j)) for j in range(n_cols)]
        # Constant columns get scale 1 so they map to 0, never NaN/inf.
        self.scale_ = [math.sqrt(v) if v > 0 else 1.0 for v in self.var_]
        self.n_samples_seen_ = n_rows
        return self._remember_input(X, n_cols)

    def partial_fit(self, X, y=None):
        """Incrementally update mean/variance (Welford-style pooling)."""
        n_rows, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        if not hasattr(self, "mean_"):
            return self.fit(rows, y)
        _check_n_features(self, n_cols)
        old_n = self.n_samples_seen_
        for j in range(n_cols):
            col = column_values(rows, j)
            new_mean, new_var = mean(col), variance(col)
            total = old_n + n_rows
            delta = new_mean - self.mean_[j]
            pooled_var = (
                (self.var_[j] * old_n + new_var * n_rows) / total
                + delta ** 2 * old_n * n_rows / total ** 2)
            self.mean_[j] += delta * n_rows / total
            self.var_[j] = pooled_var
            self.scale_[j] = math.sqrt(pooled_var) if pooled_var > 0 else 1.0
        self.n_samples_seen_ = old_n + n_rows
        return self

    def transform(self, X):
        _check_fitted(self, "mean_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                x = float(v) - (self.mean_[j] if self.with_mean else 0.0)
                if self.with_std:
                    x /= self.scale_[j]
                new.append(x)
            out.append(new)
        return out

    def inverse_transform(self, X):
        _check_fitted(self, "mean_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                x = float(v) * (self.scale_[j] if self.with_std else 1.0)
                if self.with_mean:
                    x += self.mean_[j]
                new.append(x)
            out.append(new)
        return out


class MinMaxScaler(BaseTransformer):
    """Scale each column into ``feature_range`` (default [0, 1]).

    ``clip=True`` clamps transformed values into the range, which is what
    you want when future data may exceed the training min/max.
    """

    def __init__(self, feature_range=(0.0, 1.0), clip=False):
        lo, hi = feature_range
        if hi <= lo:
            raise ValueError("feature_range max must exceed min")
        self.feature_range = (float(lo), float(hi))
        self.clip = clip

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.data_min_ = [min(float(v) for v in column_values(rows, j))
                          for j in range(n_cols)]
        self.data_max_ = [max(float(v) for v in column_values(rows, j))
                          for j in range(n_cols)]
        self.data_range_ = [b - a for a, b in
                            zip(self.data_min_, self.data_max_)]
        lo, hi = self.feature_range
        self.scale_ = [(hi - lo) / r if r > 0 else 1.0
                       for r in self.data_range_]
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "data_min_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        lo, hi = self.feature_range
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                if self.data_range_[j] == 0:
                    x = lo  # constant column -> bottom of the range
                else:
                    x = lo + (float(v) - self.data_min_[j]) * self.scale_[j]
                if self.clip:
                    x = min(max(x, lo), hi)
                new.append(x)
            out.append(new)
        return out

    def inverse_transform(self, X):
        _check_fitted(self, "data_min_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        lo, _ = self.feature_range
        return [[self.data_min_[j] + (float(v) - lo) / self.scale_[j]
                 if self.data_range_[j] > 0 else self.data_min_[j]
                 for j, v in enumerate(row)] for row in X]


class RobustScaler(BaseTransformer):
    """Centre by the median and scale by the inter-quartile range.

    Far less sensitive to outliers than :class:`StandardScaler`.
    ``quantile_range`` defaults to (25, 75); ``unit_variance=True``
    additionally divides by the IQR of a normal distribution (~1.349)
    so output variance is comparable to standardised data.
    """

    def __init__(self, quantile_range=(25.0, 75.0), unit_variance=False):
        q_lo, q_hi = quantile_range
        if not 0.0 <= q_lo < q_hi <= 100.0:
            raise ValueError("quantile_range must satisfy 0 <= lo < hi <= 100")
        self.quantile_range = (float(q_lo), float(q_hi))
        self.unit_variance = unit_variance

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        q_lo, q_hi = (q / 100.0 for q in self.quantile_range)
        self.center_ = []
        self.scale_ = []
        for j in range(n_cols):
            col = column_values(rows, j)
            self.center_.append(median(col))
            iqr = quantile(col, q_hi) - quantile(col, q_lo)
            if self.unit_variance:
                iqr /= 1.3489795003921634  # IQR of N(0, 1)
            self.scale_.append(iqr if iqr > 0 else 1.0)
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "center_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[(float(v) - self.center_[j]) / self.scale_[j]
                 for j, v in enumerate(row)] for row in X]

    def inverse_transform(self, X):
        _check_fitted(self, "center_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[float(v) * self.scale_[j] + self.center_[j]
                 for j, v in enumerate(row)] for row in X]


class MaxAbsScaler(BaseTransformer):
    """Divide each column by its maximum absolute value -> [-1, 1]."""

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.max_abs_ = [max(abs(float(v)) for v in column_values(rows, j))
                         for j in range(n_cols)]
        self.scale_ = [m if m > 0 else 1.0 for m in self.max_abs_]
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "max_abs_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[float(v) / self.scale_[j] for j, v in enumerate(row)]
                for row in X]

    def inverse_transform(self, X):
        _check_fitted(self, "max_abs_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[float(v) * self.scale_[j] for j, v in enumerate(row)]
                for row in X]


class Normalizer(BaseTransformer):
    """Scale each *row* to unit norm (``l1``, ``l2`` or ``max``).

    Stateless apart from remembering the width; zero rows stay zero.
    """

    def __init__(self, norm="l2"):
        if norm not in ("l1", "l2", "max"):
            raise ValueError(f"norm must be 'l1', 'l2' or 'max', got {norm!r}")
        self.norm = norm

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            vals = [float(v) for v in row]
            if self.norm == "l1":
                denom = sum(abs(v) for v in vals)
            elif self.norm == "l2":
                denom = math.sqrt(sum(v * v for v in vals))
            else:
                denom = max((abs(v) for v in vals), default=0.0)
            out.append([v / denom if denom > 0 else 0.0 for v in vals])
        return out


class PowerTransformer(BaseTransformer):
    """Yeo-Johnson power transform with a fixed lambda, then standardise.

    A fixed ``lmbda`` (default 0.5, square-root-like) keeps this pure
    stdlib implementation deterministic; Yeo-Johnson handles negative
    values, unlike Box-Cox.  ``standardize=True`` z-scores afterwards.
    """

    def __init__(self, lmbda=0.5, standardize=True):
        self.lmbda = float(lmbda)
        self.standardize = standardize

    def _power(self, x):
        lam = self.lmbda
        if x >= 0:
            if abs(lam) < 1e-12:
                return math.log1p(x)
            return ((x + 1.0) ** lam - 1.0) / lam
        if abs(lam - 2.0) < 1e-12:
            return -math.log1p(-x)
        return -((-x + 1.0) ** (2.0 - lam) - 1.0) / (2.0 - lam)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        powered = [[self._power(float(v)) for v in row] for row in rows]
        self.mean_ = [mean(column_values(powered, j)) for j in range(n_cols)]
        self.scale_ = []
        for j in range(n_cols):
            s = std(column_values(powered, j))
            self.scale_.append(s if s > 0 else 1.0)
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "mean_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                x = self._power(float(v))
                if self.standardize:
                    x = (x - self.mean_[j]) / self.scale_[j]
                new.append(x)
            out.append(new)
        return out


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

class OneHotEncoder(BaseTransformer):
    """One-hot (dummy) encode categorical columns.

    Parameters
    ----------
    handle_unknown : "error" | "ignore"
        ``ignore`` maps unseen categories to an all-zeros block.
    drop : None | "first" | "if_binary"
        Drop one level per column to avoid the dummy-variable trap.
    min_frequency : int | float | None
        Categories rarer than this collapse into one ``infrequent``
        column per feature (count if int, fraction if float in (0, 1]).
    """

    def __init__(self, handle_unknown="error", drop=None, min_frequency=None):
        if handle_unknown not in ("error", "ignore"):
            raise ValueError("handle_unknown must be 'error' or 'ignore'")
        if drop not in (None, "first", "if_binary"):
            raise ValueError("drop must be None, 'first' or 'if_binary'")
        self.handle_unknown = handle_unknown
        self.drop = drop
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        n_rows, n_cols = validate_matrix(
            X, allow_missing=True, allow_strings=True)
        rows = _as_rows(X)
        self.categories_ = []
        self._infrequent = []   # per column: set of collapsed categories
        self._kept = []         # per column: categories with own column
        for j in range(n_cols):
            col = column_values(rows, j)
            cats = _sorted_categories(col)
            infrequent = set()
            if self.min_frequency is not None:
                counts = Counter(col)
                threshold = (self.min_frequency * n_rows
                             if isinstance(self.min_frequency, float)
                             else self.min_frequency)
                infrequent = {c for c in cats if counts[c] < threshold}
                if len(infrequent) == len(cats):
                    infrequent = set()  # never collapse everything
            kept = [c for c in cats if c not in infrequent]
            self.categories_.append(cats)
            self._infrequent.append(infrequent)
            self._kept.append(kept)
        # Output layout: list of (column, category-or-"<infrequent>").
        self._layout = []
        names = []
        for j in range(n_cols):
            block = list(self._kept[j])
            if self._infrequent[j]:
                block = block + ["<infrequent>"]
            if self.drop == "first" and len(block) > 1:
                block = block[1:]
            elif self.drop == "if_binary" and len(block) == 2:
                block = block[1:]
            for cat in block:
                self._layout.append((j, cat))
                names.append(f"x{j}_{cat}")
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "categories_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        known = [set(c) for c in self.categories_]
        out = []
        for row in X:
            for j, v in enumerate(row):
                if v not in known[j] and self.handle_unknown == "error":
                    raise ValueError(
                        f"unknown category {v!r} in column {j}; "
                        f"known: {self.categories_[j]!r}")
            new = []
            for j, cat in self._layout:
                v = row[j]
                if cat == "<infrequent>":
                    new.append(1.0 if v in self._infrequent[j] else 0.0)
                else:
                    new.append(1.0 if v == cat else 0.0)
            out.append(new)
        return out


class OrdinalEncoder(BaseTransformer):
    """Encode categories as integers 0..k-1 per column.

    ``categories`` may pin an explicit order per column (essential for
    genuinely ordinal data such as low < medium < high).  Unknown values
    raise, or map to ``unknown_value`` when ``handle_unknown`` is
    ``"use_encoded_value"``.
    """

    def __init__(self, categories=None, handle_unknown="error",
                 unknown_value=-1):
        if handle_unknown not in ("error", "use_encoded_value"):
            raise ValueError(
                "handle_unknown must be 'error' or 'use_encoded_value'")
        self.categories = categories
        self.handle_unknown = handle_unknown
        self.unknown_value = unknown_value

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        rows = _as_rows(X)
        if self.categories is not None:
            if len(self.categories) != n_cols:
                raise ValueError(
                    f"categories has {len(self.categories)} columns, "
                    f"X has {n_cols}")
            self.categories_ = [list(c) for c in self.categories]
        else:
            self.categories_ = [
                _sorted_categories(column_values(rows, j))
                for j in range(n_cols)]
        self._index = [{c: i for i, c in enumerate(cats)}
                       for cats in self.categories_]
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "categories_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                if v in self._index[j]:
                    new.append(float(self._index[j][v]))
                elif self.handle_unknown == "use_encoded_value":
                    new.append(float(self.unknown_value))
                else:
                    raise ValueError(
                        f"unknown category {v!r} in column {j}")
            out.append(new)
        return out

    def inverse_transform(self, X):
        _check_fitted(self, "categories_")
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                idx = int(v)
                if 0 <= idx < len(self.categories_[j]):
                    new.append(self.categories_[j][idx])
                else:
                    new.append(None)
            out.append(new)
        return out


class LabelEncoder:
    """Encode a 1-D target vector as integers 0..k-1 (and back)."""

    def fit(self, y):
        values = list(y)
        if not values:
            raise ValueError("y must not be empty")
        self.classes_ = _sorted_categories(values)
        self._index = {c: i for i, c in enumerate(self.classes_)}
        return self

    def transform(self, y):
        _check_fitted(self, "classes_")
        out = []
        for v in y:
            if v not in self._index:
                raise ValueError(f"unknown label {v!r}")
            out.append(self._index[v])
        return out

    def fit_transform(self, y):
        return self.fit(y).transform(y)

    def inverse_transform(self, y):
        _check_fitted(self, "classes_")
        out = []
        for v in y:
            idx = int(v)
            if not 0 <= idx < len(self.classes_):
                raise ValueError(f"label index {idx} out of range")
            out.append(self.classes_[idx])
        return out


class TargetEncoder(BaseTransformer):
    """Replace each category with the (smoothed) mean of the target.

    Smoothing shrinks rare categories towards the global mean::

        encoded = (count * category_mean + m * global_mean) / (count + m)

    with ``m = smoothing``.  This is the standard defence against the
    leakage/overfitting a raw target mean causes on rare categories.
    Unseen categories encode to the global mean.  For honest training
    encodings prefer fitting inside each CV fold (see ``cross_val_score``).
    """

    def __init__(self, smoothing=10.0):
        if smoothing < 0:
            raise ValueError("smoothing must be >= 0")
        self.smoothing = float(smoothing)

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("TargetEncoder.fit requires y")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        rows = _as_rows(X)
        targets = [float(v) for v in y]
        if len(targets) != len(rows):
            raise ValueError("X and y have different lengths")
        self.global_mean_ = mean(targets)
        self.categories_ = []
        self.encoding_ = []  # per column: {category: encoded value}
        for j in range(n_cols):
            sums, counts = defaultdict(float), Counter()
            for row, t in zip(rows, targets):
                sums[row[j]] += t
                counts[row[j]] += 1
            cats = _sorted_categories(counts.keys())
            m = self.smoothing
            self.categories_.append(cats)
            self.encoding_.append({
                c: (sums[c] + m * self.global_mean_) / (counts[c] + m)
                for c in cats})
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "encoding_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        return [[self.encoding_[j].get(v, self.global_mean_)
                 for j, v in enumerate(row)] for row in X]


class FrequencyEncoder(BaseTransformer):
    """Replace each category with its relative frequency in training."""

    def __init__(self, normalize=True):
        self.normalize = normalize

    def fit(self, X, y=None):
        n_rows, n_cols = validate_matrix(X, allow_missing=True,
                                         allow_strings=True)
        rows = _as_rows(X)
        self.frequency_ = []
        for j in range(n_cols):
            counts = Counter(column_values(rows, j))
            if self.normalize:
                self.frequency_.append(
                    {c: n / n_rows for c, n in counts.items()})
            else:
                self.frequency_.append(
                    {c: float(n) for c, n in counts.items()})
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "frequency_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        return [[self.frequency_[j].get(v, 0.0)
                 for j, v in enumerate(row)] for row in X]


class BinaryEncoder(BaseTransformer):
    """Encode categories as binary bit columns (log2(k) columns).

    Category codes start at 1 so the all-zeros pattern stays free to
    mean "unknown".
    """

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        rows = _as_rows(X)
        self.categories_ = [
            _sorted_categories(column_values(rows, j))
            for j in range(n_cols)]
        self._index = [{c: i + 1 for i, c in enumerate(cats)}
                       for cats in self.categories_]
        self._widths = [max(1, len(cats).bit_length())
                        for cats in self.categories_]
        names = []
        for j, w in enumerate(self._widths):
            names.extend(f"x{j}_bit{b}" for b in range(w))
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "categories_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                code = self._index[j].get(v, 0)
                width = self._widths[j]
                # Most-significant bit first.
                new.extend(float((code >> (width - 1 - b)) & 1)
                           for b in range(width))
            out.append(new)
        return out


# ---------------------------------------------------------------------------
# Imputation
# ---------------------------------------------------------------------------

class SimpleImputer(BaseTransformer):
    """Fill missing values column-wise.

    ``strategy`` is ``"mean"``, ``"median"``, ``"most_frequent"`` or
    ``"constant"`` (with ``fill_value``).  ``add_indicator=True`` appends
    a 0/1 missingness column per input column -- missingness itself is
    often predictive.  Columns that are entirely missing at fit time are
    filled with ``fill_value`` (default 0) instead of crashing.
    """

    def __init__(self, strategy="mean", fill_value=None,
                 add_indicator=False):
        if strategy not in ("mean", "median", "most_frequent", "constant"):
            raise ValueError(f"unknown strategy {strategy!r}")
        self.strategy = strategy
        self.fill_value = fill_value
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        rows = _as_rows(X)
        self.statistics_ = []
        for j in range(n_cols):
            present = [v for v in column_values(rows, j)
                       if not is_missing(v)]
            if self.strategy == "constant":
                stat = self.fill_value if self.fill_value is not None else 0
            elif not present:
                stat = self.fill_value if self.fill_value is not None else 0
            elif self.strategy == "mean":
                stat = mean(present)
            elif self.strategy == "median":
                stat = median(present)
            else:  # most_frequent
                stat = _mode(present)
            self.statistics_.append(stat)
        names = [f"x{j}" for j in range(n_cols)]
        if self.add_indicator:
            names += [f"x{j}_missing" for j in range(n_cols)]
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "statistics_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = [self.statistics_[j] if is_missing(v) else v
                   for j, v in enumerate(row)]
            if self.add_indicator:
                new += [1.0 if is_missing(v) else 0.0 for v in row]
            out.append(new)
        return out


class KNNImputer(BaseTransformer):
    """Impute each missing cell from the k nearest donor rows.

    Distance uses only columns present in both rows, rescaled by
    ``n_cols / n_shared`` (the nan-Euclidean convention).  ``weights``
    is ``"uniform"`` or ``"distance"`` (inverse-distance weighting).
    Rows with no usable donor fall back to the column mean.
    """

    def __init__(self, n_neighbors=5, weights="uniform"):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = n_neighbors
        self.weights = weights

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X, allow_missing=True)
        self._fit_rows = _as_rows(X)
        self.column_mean_ = []
        for j in range(n_cols):
            present = [v for v in column_values(self._fit_rows, j)
                       if not is_missing(v)]
            self.column_mean_.append(mean(present) if present else 0.0)
        return self._remember_input(X, n_cols)

    def _distance(self, a, b):
        shared = [(float(x), float(y)) for x, y in zip(a, b)
                  if not is_missing(x) and not is_missing(y)]
        if not shared:
            return math.inf
        sq = sum((x - y) ** 2 for x, y in shared)
        return math.sqrt(sq * len(a) / len(shared))

    def transform(self, X):
        _check_fitted(self, "_fit_rows")
        _, n_cols = validate_matrix(X, allow_missing=True)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            new = list(row)
            for j, v in enumerate(row):
                if not is_missing(v):
                    continue
                donors = []
                for donor in self._fit_rows:
                    if is_missing(donor[j]):
                        continue
                    d = self._distance(row, donor)
                    if math.isfinite(d):
                        donors.append((d, float(donor[j])))
                if not donors:
                    new[j] = self.column_mean_[j]
                    continue
                donors.sort(key=lambda t: t[0])
                donors = donors[:self.n_neighbors]
                if self.weights == "distance":
                    exact = [val for d, val in donors if d == 0]
                    if exact:
                        new[j] = mean(exact)
                    else:
                        w = [1.0 / d for d, _ in donors]
                        new[j] = (sum(wi * val for wi, (_, val)
                                      in zip(w, donors)) / sum(w))
                else:
                    new[j] = mean([val for _, val in donors])
            out.append(new)
        return out


# ---------------------------------------------------------------------------
# Outlier handling
# ---------------------------------------------------------------------------

class OutlierClipper(BaseTransformer):
    """Clip each column to fitted bounds; rows are never dropped.

    ``method``:
      * ``"iqr"``      -- [Q1 - k*IQR, Q3 + k*IQR], ``factor`` = k.
      * ``"zscore"``   -- [mean - k*std, mean + k*std].
      * ``"quantile"`` -- [quantile(lower), quantile(upper)].
    """

    def __init__(self, method="iqr", factor=1.5, lower=0.01, upper=0.99):
        if method not in ("iqr", "zscore", "quantile"):
            raise ValueError(f"unknown method {method!r}")
        if not 0.0 <= lower < upper <= 1.0:
            raise ValueError("need 0 <= lower < upper <= 1")
        self.method = method
        self.factor = float(factor)
        self.lower = float(lower)
        self.upper = float(upper)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.lower_bound_ = []
        self.upper_bound_ = []
        for j in range(n_cols):
            col = column_values(rows, j)
            if self.method == "iqr":
                q1, q3 = quantile(col, 0.25), quantile(col, 0.75)
                iqr = q3 - q1
                lo, hi = q1 - self.factor * iqr, q3 + self.factor * iqr
            elif self.method == "zscore":
                mu, sd = mean(col), std(col)
                lo, hi = mu - self.factor * sd, mu + self.factor * sd
            else:
                lo = quantile(col, self.lower)
                hi = quantile(col, self.upper)
            self.lower_bound_.append(lo)
            self.upper_bound_.append(hi)
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "lower_bound_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[min(max(float(v), self.lower_bound_[j]),
                     self.upper_bound_[j])
                 for j, v in enumerate(row)] for row in X]

    def outlier_mask(self, X):
        """Boolean matrix: True where a cell lies outside fitted bounds."""
        _check_fitted(self, "lower_bound_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        return [[float(v) < self.lower_bound_[j]
                 or float(v) > self.upper_bound_[j]
                 for j, v in enumerate(row)] for row in X]


class Winsorizer(OutlierClipper):
    """Winsorise: clip to the ``limits`` quantiles (default 5%/95%)."""

    def __init__(self, limits=(0.05, 0.05)):
        lo, hi = limits
        if not (0.0 <= lo < 0.5 and 0.0 <= hi < 0.5):
            raise ValueError("each limit must be in [0, 0.5)")
        super().__init__(method="quantile", lower=lo, upper=1.0 - hi)
        self.limits = (float(lo), float(hi))

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def _combinations_with_replacement(indices, r):
    """itertools.combinations_with_replacement, reimplemented for clarity
    of the polynomial exponent bookkeeping below."""
    if r == 0:
        yield ()
        return
    for i, first in enumerate(indices):
        for rest in _combinations_with_replacement(indices[i:], r - 1):
            yield (first,) + rest


def _combinations(indices, r):
    if r == 0:
        yield ()
        return
    for i, first in enumerate(indices):
        for rest in _combinations(indices[i + 1:], r - 1):
            yield (first,) + rest


class PolynomialFeatures(BaseTransformer):
    """All polynomial terms up to ``degree`` (bias term optional).

    ``interaction_only=True`` keeps only products of *distinct* features
    (no squares/cubes).  ``powers_`` records, per output column, the
    exponent of each input feature; names look like ``x0^2 x1``.
    """

    def __init__(self, degree=2, include_bias=True, interaction_only=False):
        if degree < 1:
            raise ValueError("degree must be >= 1")
        self.degree = int(degree)
        self.include_bias = include_bias
        self.interaction_only = interaction_only

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        combos = []
        start = 0 if self.include_bias else 1
        for d in range(start, self.degree + 1):
            gen = (_combinations(range(n_cols), d)
                   if self.interaction_only
                   else _combinations_with_replacement(range(n_cols), d))
            combos.extend(gen)
        self.combinations_ = combos
        self.powers_ = []
        names = []
        for combo in combos:
            powers = [0] * n_cols
            for idx in combo:
                powers[idx] += 1
            self.powers_.append(powers)
            if not combo:
                names.append("1")
            else:
                parts = []
                for idx in sorted(set(combo)):
                    p = powers[idx]
                    parts.append(f"x{idx}" if p == 1 else f"x{idx}^{p}")
                names.append(" ".join(parts))
        self.feature_names_out_ = names
        self.n_output_features_ = len(combos)
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "combinations_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            vals = [float(v) for v in row]
            new = []
            for combo in self.combinations_:
                product = 1.0
                for idx in combo:
                    product *= vals[idx]
                new.append(product)
            out.append(new)
        return out


class InteractionFeatures(BaseTransformer):
    """Pairwise products only, optionally appended to the originals.

    ``pairs`` pins explicit (i, j) column pairs; by default every pair
    i < j is used.  This is the degree-2 interaction block without the
    squares, which is usually what tree/linear hybrids actually want.
    """

    def __init__(self, pairs=None, include_original=True):
        self.pairs = pairs
        self.include_original = include_original

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        if self.pairs is None:
            self.pairs_ = [(i, j) for i in range(n_cols)
                           for j in range(i + 1, n_cols)]
        else:
            self.pairs_ = [(int(i), int(j)) for i, j in self.pairs]
            for i, j in self.pairs_:
                if not (0 <= i < n_cols and 0 <= j < n_cols):
                    raise ValueError(
                        f"pair ({i}, {j}) out of range for {n_cols} columns")
        names = ([f"x{j}" for j in range(n_cols)]
                 if self.include_original else [])
        names += [f"x{i}*x{j}" for i, j in self.pairs_]
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "pairs_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            vals = [float(v) for v in row]
            new = list(vals) if self.include_original else []
            new += [vals[i] * vals[j] for i, j in self.pairs_]
            out.append(new)
        return out


_DATE_PARTS = ("year", "month", "day", "dayofweek", "dayofyear",
               "quarter", "week", "is_weekend", "is_month_start",
               "is_month_end", "hour", "minute", "second",
               "month_sin", "month_cos", "dow_sin", "dow_cos")


def _parse_date(value):
    """Accept date/datetime objects and ISO-ish strings."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y",
                    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
    raise ValueError(f"cannot parse date value {value!r}")


def _date_part(dt, part):
    if part == "year":
        return float(dt.year)
    if part == "month":
        return float(dt.month)
    if part == "day":
        return float(dt.day)
    if part == "dayofweek":
        return float(dt.weekday())          # Monday=0 .. Sunday=6
    if part == "dayofyear":
        return float(dt.timetuple().tm_yday)
    if part == "quarter":
        return float((dt.month - 1) // 3 + 1)
    if part == "week":
        return float(dt.isocalendar()[1])
    if part == "is_weekend":
        return 1.0 if dt.weekday() >= 5 else 0.0
    if part == "is_month_start":
        return 1.0 if dt.day == 1 else 0.0
    if part == "is_month_end":
        # Tomorrow in a different month <=> today ends the month.
        import datetime as _dt
        return 1.0 if (dt + _dt.timedelta(days=1)).month != dt.month else 0.0
    if part == "hour":
        return float(dt.hour)
    if part == "minute":
        return float(dt.minute)
    if part == "second":
        return float(dt.second)
    if part == "month_sin":
        return math.sin(2 * math.pi * dt.month / 12.0)
    if part == "month_cos":
        return math.cos(2 * math.pi * dt.month / 12.0)
    if part == "dow_sin":
        return math.sin(2 * math.pi * dt.weekday() / 7.0)
    if part == "dow_cos":
        return math.cos(2 * math.pi * dt.weekday() / 7.0)
    raise ValueError(f"unknown date part {part!r}")  # pragma: no cover


class DatePartsExtractor(BaseTransformer):
    """Expand date/datetime columns into numeric calendar features.

    ``columns`` selects which input columns are dates (default: all).
    Non-date columns pass through first, then the extracted parts in
    column order.  Cyclical sin/cos encodings for month and weekday are
    available so December sits next to January for linear models.
    """

    def __init__(self, columns=None,
                 parts=("year", "month", "day", "dayofweek", "quarter",
                        "is_weekend")):
        unknown = [p for p in parts if p not in _DATE_PARTS]
        if unknown:
            raise ValueError(
                f"unknown date parts {unknown}; choose from {_DATE_PARTS}")
        self.columns = columns
        self.parts = tuple(parts)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        self.columns_ = (list(range(n_cols)) if self.columns is None
                         else [int(c) for c in self.columns])
        for c in self.columns_:
            if not 0 <= c < n_cols:
                raise ValueError(f"column {c} out of range")
        passthrough = [j for j in range(n_cols) if j not in self.columns_]
        names = [f"x{j}" for j in passthrough]
        for c in self.columns_:
            names += [f"x{c}_{p}" for p in self.parts]
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "columns_")
        _, n_cols = validate_matrix(X, allow_missing=True,
                                     allow_strings=True)
        _check_n_features(self, n_cols)
        passthrough = [j for j in range(n_cols) if j not in self.columns_]
        out = []
        for row in X:
            new = [row[j] for j in passthrough]
            for c in self.columns_:
                dt = _parse_date(row[c])
                new += [_date_part(dt, p) for p in self.parts]
            out.append(new)
        return out


class KBinsDiscretizer(BaseTransformer):
    """Bin continuous columns into ``n_bins`` discrete bins.

    ``strategy``: ``"uniform"`` (equal width), ``"quantile"`` (equal
    count) or ``"kmeans"`` (1-D k-means centres, edges at midpoints).
    ``encode``: ``"ordinal"`` (bin index) or ``"onehot"``.
    Values outside the fitted range clip into the edge bins.
    Duplicate quantile edges (heavy ties) collapse, yielding fewer bins.
    """

    def __init__(self, n_bins=5, encode="ordinal", strategy="quantile"):
        if n_bins < 2:
            raise ValueError("n_bins must be >= 2")
        if encode not in ("ordinal", "onehot"):
            raise ValueError("encode must be 'ordinal' or 'onehot'")
        if strategy not in ("uniform", "quantile", "kmeans"):
            raise ValueError("strategy must be uniform/quantile/kmeans")
        self.n_bins = int(n_bins)
        self.encode = encode
        self.strategy = strategy

    def _edges_for(self, col):
        vals = [float(v) for v in col]
        lo, hi = min(vals), max(vals)
        if lo == hi:
            return [lo, hi]
        if self.strategy == "uniform":
            step = (hi - lo) / self.n_bins
            return [lo + i * step for i in range(self.n_bins + 1)]
        if self.strategy == "quantile":
            edges = [quantile(vals, i / self.n_bins)
                     for i in range(self.n_bins + 1)]
            deduped = []
            for e in edges:
                if not deduped or e > deduped[-1]:
                    deduped.append(e)
            return deduped if len(deduped) >= 2 else [lo, hi]
        # 1-D k-means (Lloyd's algorithm, quantile-initialised centres).
        centers = sorted(quantile(vals, (i + 0.5) / self.n_bins)
                         for i in range(self.n_bins))
        for _ in range(100):
            groups = [[] for _ in centers]
            for v in vals:
                k = min(range(len(centers)),
                        key=lambda i: abs(v - centers[i]))
                groups[k].append(v)
            new_centers = [mean(g) if g else centers[i]
                           for i, g in enumerate(groups)]
            if all(abs(a - b) < 1e-12
                   for a, b in zip(new_centers, centers)):
                centers = new_centers
                break
            centers = sorted(new_centers)
        edges = [lo]
        edges += [(centers[i] + centers[i + 1]) / 2.0
                  for i in range(len(centers) - 1)]
        edges.append(hi)
        deduped = []
        for e in edges:
            if not deduped or e > deduped[-1]:
                deduped.append(e)
        return deduped if len(deduped) >= 2 else [lo, hi]

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.bin_edges_ = [self._edges_for(column_values(rows, j))
                           for j in range(n_cols)]
        self.n_bins_ = [len(e) - 1 for e in self.bin_edges_]
        if self.encode == "onehot":
            names = []
            for j, nb in enumerate(self.n_bins_):
                names += [f"x{j}_bin{b}" for b in range(nb)]
            self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def _bin_index(self, j, value):
        edges = self.bin_edges_[j]
        v = float(value)
        # Binary search for the rightmost edge <= v, then clip.
        lo_i, hi_i = 0, len(edges)
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if edges[mid] <= v:
                lo_i = mid + 1
            else:
                hi_i = mid
        return min(max(lo_i - 1, 0), len(edges) - 2)

    def transform(self, X):
        _check_fitted(self, "bin_edges_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            if self.encode == "ordinal":
                out.append([float(self._bin_index(j, v))
                            for j, v in enumerate(row)])
            else:
                new = []
                for j, v in enumerate(row):
                    idx = self._bin_index(j, v)
                    new += [1.0 if b == idx else 0.0
                            for b in range(self.n_bins_[j])]
                out.append(new)
        return out


class LogTransformer(BaseTransformer):
    """``log(x + offset)`` per column, for right-skewed features.

    ``offset="auto"`` fits ``1 - min`` when a column dips to/below zero
    (so the smallest training value maps to log(1)=0), else 0... in
    practice offset 1.0 (log1p behaviour) unless data is already > 0 and
    ``offset=0`` was requested explicitly.
    """

    def __init__(self, offset="auto", base=math.e):
        self.offset = offset
        self.base = float(base)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.offset_ = []
        for j in range(n_cols):
            col_min = min(float(v) for v in column_values(rows, j))
            if self.offset == "auto":
                self.offset_.append(1.0 - col_min if col_min <= 0 else 0.0)
            else:
                if col_min + float(self.offset) <= 0:
                    raise ValueError(
                        f"column {j} has values <= {-float(self.offset)}; "
                        "log undefined -- increase offset")
                self.offset_.append(float(self.offset))
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "offset_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        log_base = math.log(self.base)
        out = []
        for row in X:
            new = []
            for j, v in enumerate(row):
                shifted = float(v) + self.offset_[j]
                if shifted <= 0:
                    raise ValueError(
                        f"log of non-positive value in column {j}: {v!r}")
                new.append(math.log(shifted) / log_base)
            out.append(new)
        return out


class RatioFeatures(BaseTransformer):
    """Append pairwise ratios x_i / x_j (guarded against zero divisors).

    A zero (or near-zero, ``eps``) denominator yields 0.0 rather than
    inf, which keeps downstream scalers/models finite.
    """

    def __init__(self, pairs=None, include_original=True, eps=1e-9):
        self.pairs = pairs
        self.include_original = include_original
        self.eps = float(eps)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        if self.pairs is None:
            self.pairs_ = [(i, j) for i in range(n_cols)
                           for j in range(n_cols) if i != j]
        else:
            self.pairs_ = [(int(i), int(j)) for i, j in self.pairs]
        names = ([f"x{j}" for j in range(n_cols)]
                 if self.include_original else [])
        names += [f"x{i}/x{j}" for i, j in self.pairs_]
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "pairs_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        out = []
        for row in X:
            vals = [float(v) for v in row]
            new = list(vals) if self.include_original else []
            for i, j in self.pairs_:
                new.append(vals[i] / vals[j]
                           if abs(vals[j]) > self.eps else 0.0)
            out.append(new)
        return out

# ---------------------------------------------------------------------------
# Train/test splitting and cross-validation
# ---------------------------------------------------------------------------

def _rng(random_state):
    return random.Random(random_state)


def _resolve_split_sizes(n, test_size, train_size):
    """Turn float/int/None sizes into concrete (n_train, n_test)."""
    if test_size is None and train_size is None:
        test_size = 0.25
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError("float test_size must be in (0, 1)")
        n_test = int(math.ceil(test_size * n))
    elif test_size is not None:
        n_test = int(test_size)
    else:
        n_test = None
    if isinstance(train_size, float):
        if not 0.0 < train_size < 1.0:
            raise ValueError("float train_size must be in (0, 1)")
        n_train = int(math.floor(train_size * n))
    elif train_size is not None:
        n_train = int(train_size)
    else:
        n_train = None
    if n_test is None:
        n_test = n - n_train
    if n_train is None:
        n_train = n - n_test
    if n_train <= 0 or n_test <= 0 or n_train + n_test > n:
        raise ValueError(
            f"invalid split sizes for n={n}: train={n_train}, "
            f"test={n_test}")
    return n_train, n_test


def _stratified_indices(labels, n_test, rng):
    """Pick ``n_test`` indices preserving class proportions.

    Largest-remainder apportionment: each class contributes
    floor(share) plus one extra for the largest fractional remainders,
    so the total is exact and every class with enough members appears
    on both sides whenever that is arithmetically possible.
    """
    by_class = defaultdict(list)
    for idx, lab in enumerate(labels):
        by_class[lab].append(idx)
    n = len(labels)
    quotas = {}
    remainders = []
    assigned = 0
    for lab, idxs in by_class.items():
        exact = n_test * len(idxs) / n
        base = int(math.floor(exact))
        # Keep at least one member in train when the class has >1 and
        # the quota would otherwise swallow the whole class.
        if base >= len(idxs) and len(idxs) > 1:
            base = len(idxs) - 1
        quotas[lab] = base
        assigned += base
        remainders.append((exact - math.floor(exact), lab))
    remainders.sort(key=lambda t: (-t[0], repr(t[1])))
    for _, lab in remainders:
        if assigned >= n_test:
            break
        if quotas[lab] < len(by_class[lab]) - (1 if len(by_class[lab]) > 1
                                               else 0):
            quotas[lab] += 1
            assigned += 1
    # Rare pathological case (many singleton classes): top up arbitrarily.
    test_idx = []
    for lab, idxs in by_class.items():
        shuffled = list(idxs)
        rng.shuffle(shuffled)
        test_idx.extend(shuffled[:quotas[lab]])
    if len(test_idx) < n_test:
        rest = [i for i in range(n) if i not in set(test_idx)]
        rng.shuffle(rest)
        test_idx.extend(rest[:n_test - len(test_idx)])
    return sorted(test_idx[:n_test])


def train_test_split(*arrays, test_size=None, train_size=None,
                     shuffle=True, stratify=None, random_state=None):
    """Split arrays into train/test parts (scikit-learn style).

    Accepts one or more equal-length sequences (typically ``X, y``) and
    returns ``[train0, test0, train1, test1, ...]``.  ``stratify`` is a
    label sequence whose class proportions both sides preserve; it
    implies shuffling within classes.
    """
    if not arrays:
        raise ValueError("at least one array is required")
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"arrays have inconsistent lengths: {lengths}")
    n = lengths.pop()
    if n < 2:
        raise ValueError("need at least 2 samples to split")
    n_train, n_test = _resolve_split_sizes(n, test_size, train_size)
    rng = _rng(random_state)
    if stratify is not None:
        labels = list(stratify)
        if len(labels) != n:
            raise ValueError("stratify length does not match arrays")
        test_idx = _stratified_indices(labels, n_test, rng)
    elif shuffle:
        order = list(range(n))
        rng.shuffle(order)
        test_idx = sorted(order[:n_test])
    else:
        test_idx = list(range(n - n_test, n))
    test_set = set(test_idx)
    train_idx = [i for i in range(n) if i not in test_set][:n_train]
    if shuffle and stratify is None:
        # Present rows in shuffled order, like scikit-learn does.
        order = list(range(n))
        rng2 = _rng(random_state)
        rng2.shuffle(order)
        train_idx = [i for i in order if i not in test_set][:n_train]
        test_idx = [i for i in order if i in test_set]
    result = []
    for arr in arrays:
        seq = list(arr)
        result.append([seq[i] for i in train_idx])
        result.append([seq[i] for i in test_idx])
    return result


class _BaseSplitter:
    """Shared plumbing: splitters yield (train_idx, test_idx) lists."""

    def split(self, X, y=None, groups=None):  # pragma: no cover
        raise NotImplementedError

    def get_n_splits(self, X=None, y=None, groups=None):
        return getattr(self, "n_splits", None)


def _fold_sizes(n, n_splits):
    base, extra = divmod(n, n_splits)
    return [base + 1 if i < extra else base for i in range(n_splits)]


class KFold(_BaseSplitter):
    """K-fold CV; ``shuffle`` + ``random_state`` for randomised folds."""

    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        n = len(X)
        if self.n_splits > n:
            raise ValueError(
                f"n_splits={self.n_splits} exceeds n_samples={n}")
        order = list(range(n))
        if self.shuffle:
            _rng(self.random_state).shuffle(order)
        folds, start = [], 0
        for size in _fold_sizes(n, self.n_splits):
            folds.append(order[start:start + size])
            start += size
        for k in range(self.n_splits):
            test = sorted(folds[k])
            train = sorted(i for i in range(n) if i not in set(test))
            yield train, test


class StratifiedKFold(_BaseSplitter):
    """K-fold preserving class proportions in every fold.

    Each class's members are dealt round-robin across folds (after an
    optional shuffle), so fold class counts differ by at most one.
    """

    def __init__(self, n_splits=5, shuffle=False, random_state=None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        if y is None:
            raise ValueError("StratifiedKFold.split requires y")
        labels = list(y)
        n = len(labels)
        counts = Counter(labels)
        smallest = min(counts.values())
        if self.n_splits > smallest:
            raise ValueError(
                f"n_splits={self.n_splits} exceeds the smallest class "
                f"count ({smallest}); some folds would miss a class")
        rng = _rng(self.random_state)
        by_class = defaultdict(list)
        for idx, lab in enumerate(labels):
            by_class[lab].append(idx)
        folds = [[] for _ in range(self.n_splits)]
        for lab in _sorted_categories(by_class.keys()):
            idxs = list(by_class[lab])
            if self.shuffle:
                rng.shuffle(idxs)
            for pos, idx in enumerate(idxs):
                folds[pos % self.n_splits].append(idx)
        for k in range(self.n_splits):
            test = sorted(folds[k])
            train = sorted(i for i in range(n) if i not in set(test))
            yield train, test


class GroupKFold(_BaseSplitter):
    """K-fold where a group never appears on both sides of a fold.

    Groups are assigned greedily (largest first) to the currently
    smallest fold, balancing fold sizes while respecting the constraint.
    """

    def __init__(self, n_splits=5):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits = int(n_splits)

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("GroupKFold.split requires groups")
        groups = list(groups)
        n = len(groups)
        by_group = defaultdict(list)
        for idx, g in enumerate(groups):
            by_group[g].append(idx)
        if self.n_splits > len(by_group):
            raise ValueError(
                f"n_splits={self.n_splits} exceeds n_groups="
                f"{len(by_group)}")
        ordered = sorted(by_group.values(), key=len, reverse=True)
        folds = [[] for _ in range(self.n_splits)]
        fold_sizes = [0] * self.n_splits
        for idxs in ordered:
            k = min(range(self.n_splits), key=lambda i: fold_sizes[i])
            folds[k].extend(idxs)
            fold_sizes[k] += len(idxs)
        for k in range(self.n_splits):
            test = sorted(folds[k])
            train = sorted(i for i in range(n) if i not in set(test))
            yield train, test


class TimeSeriesSplit(_BaseSplitter):
    """Expanding-window CV for time-ordered data (never shuffles).

    Fold k trains on ``[0, train_end)`` and tests on the next
    ``test_size`` samples, with an optional ``gap`` of skipped samples
    between train and test to prevent leakage from lag features.
    """

    def __init__(self, n_splits=5, test_size=None, gap=0,
                 max_train_size=None):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if gap < 0:
            raise ValueError("gap must be >= 0")
        self.n_splits = int(n_splits)
        self.test_size = test_size
        self.gap = int(gap)
        self.max_train_size = max_train_size

    def split(self, X, y=None, groups=None):
        n = len(X)
        test_size = self.test_size or n // (self.n_splits + 1)
        if test_size < 1:
            raise ValueError("not enough samples for TimeSeriesSplit")
        first_test_start = n - self.n_splits * test_size
        if first_test_start - self.gap < 1:
            raise ValueError(
                "not enough samples: first training fold would be empty")
        for k in range(self.n_splits):
            test_start = first_test_start + k * test_size
            test = list(range(test_start, test_start + test_size))
            train_end = test_start - self.gap
            train_start = 0
            if self.max_train_size is not None:
                train_start = max(0, train_end - self.max_train_size)
            yield list(range(train_start, train_end)), test


class ShuffleSplit(_BaseSplitter):
    """Random train/test splits (Monte-Carlo CV), optionally stratified
    via :class:`StratifiedShuffleSplit`."""

    def __init__(self, n_splits=10, test_size=0.2, train_size=None,
                 random_state=None):
        self.n_splits = int(n_splits)
        self.test_size = test_size
        self.train_size = train_size
        self.random_state = random_state

    def split(self, X, y=None, groups=None):
        n = len(X)
        n_train, n_test = _resolve_split_sizes(
            n, self.test_size, self.train_size)
        rng = _rng(self.random_state)
        for _ in range(self.n_splits):
            order = list(range(n))
            rng.shuffle(order)
            yield order[n_test:n_test + n_train], order[:n_test]


class StratifiedShuffleSplit(ShuffleSplit):
    """ShuffleSplit that preserves class proportions in each test set."""

    def split(self, X, y=None, groups=None):
        if y is None:
            raise ValueError("StratifiedShuffleSplit.split requires y")
        labels = list(y)
        n = len(labels)
        n_train, n_test = _resolve_split_sizes(
            n, self.test_size, self.train_size)
        rng = _rng(self.random_state)
        for _ in range(self.n_splits):
            test = _stratified_indices(labels, n_test, rng)
            test_set = set(test)
            train = [i for i in range(n) if i not in test_set][:n_train]
            yield train, test


class LeaveOneOut(_BaseSplitter):
    """Leave-one-out CV: n folds, each testing a single sample."""

    def split(self, X, y=None, groups=None):
        n = len(X)
        for i in range(n):
            yield [j for j in range(n) if j != i], [i]

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(X) if X is not None else None


def _score_predictions(y_true, y_pred, scoring):
    if callable(scoring):
        return float(scoring(y_true, y_pred))
    if scoring in (None, "accuracy"):
        hits = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        return hits / len(y_true) if y_true else 0.0
    if scoring in ("neg_mean_squared_error", "mse"):
        mse = mean([(float(a) - float(b)) ** 2
                    for a, b in zip(y_true, y_pred)])
        return -mse if scoring.startswith("neg_") else mse
    if scoring in ("neg_root_mean_squared_error", "rmse"):
        rmse = math.sqrt(mean([(float(a) - float(b)) ** 2
                               for a, b in zip(y_true, y_pred)]))
        return -rmse if scoring.startswith("neg_") else rmse
    if scoring in ("neg_mean_absolute_error", "mae"):
        mae = mean([abs(float(a) - float(b))
                    for a, b in zip(y_true, y_pred)])
        return -mae if scoring.startswith("neg_") else mae
    if scoring == "r2":
        mu = mean(y_true)
        ss_tot = sum((float(a) - mu) ** 2 for a in y_true)
        ss_res = sum((float(a) - float(b)) ** 2
                     for a, b in zip(y_true, y_pred))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    raise ValueError(f"unknown scoring {scoring!r}")


def cross_validate(estimator, X, y, cv=5, scoring=None, groups=None):
    """Fit a fresh copy of ``estimator`` per fold and score each fold.

    ``cv`` is an int (KFold) or a splitter object.  The estimator needs
    ``fit(X, y)`` and ``predict(X)``; deep-copying per fold guarantees
    no state leaks between folds (fit transformers *inside* a Pipeline
    for leak-free preprocessing).  Returns a dict with per-fold
    ``test_score`` plus ``mean_test_score`` / ``std_test_score``.
    """
    rows = _as_rows(X)
    labels = list(y)
    if len(rows) != len(labels):
        raise ValueError("X and y have different lengths")
    splitter = KFold(n_splits=cv) if isinstance(cv, int) else cv
    scores = []
    for train_idx, test_idx in splitter.split(rows, labels, groups):
        model = copy.deepcopy(estimator)
        model.fit([rows[i] for i in train_idx],
                  [labels[i] for i in train_idx])
        predicted = model.predict([rows[i] for i in test_idx])
        scores.append(_score_predictions(
            [labels[i] for i in test_idx], list(predicted), scoring))
    return {
        "test_score": scores,
        "mean_test_score": mean(scores),
        "std_test_score": std(scores) if len(scores) > 1 else 0.0,
        "n_splits": len(scores),
    }


def cross_val_score(estimator, X, y, cv=5, scoring=None, groups=None):
    """Per-fold scores only; see :func:`cross_validate`."""
    return cross_validate(estimator, X, y, cv=cv, scoring=scoring,
                          groups=groups)["test_score"]

# ---------------------------------------------------------------------------
# Composition: Pipeline / ColumnTransformer / FeatureUnion
# ---------------------------------------------------------------------------

class Pipeline(BaseTransformer):
    """Chain transformers and (optionally) a final estimator.

    ``steps`` is a list of ``(name, object)`` pairs.  All but the last
    step must be transformers; the last may be a transformer (then the
    pipeline itself transforms) or an estimator with ``predict`` (then
    the pipeline predicts/scores).  Fitting is sequential and leak-free:
    each step sees only the previous step's output.
    """

    def __init__(self, steps):
        if not steps:
            raise ValueError("Pipeline needs at least one step")
        names = [name for name, _ in steps]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate step names: {names}")
        self.steps = list(steps)

    @property
    def named_steps(self):
        return dict(self.steps)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Pipeline(self.steps[index])
        return self.steps[index][1]

    def __len__(self):
        return len(self.steps)

    def _transform_steps(self):
        # Every step except a final non-transformer estimator.
        last = self.steps[-1][1]
        if hasattr(last, "transform"):
            return self.steps
        return self.steps[:-1]

    def fit(self, X, y=None):
        data = X
        transform_steps = self._transform_steps()
        for name, step in transform_steps:
            if not hasattr(step, "fit_transform"):
                raise TypeError(f"step {name!r} has no fit_transform")
            data = step.fit_transform(data, y)
        if len(transform_steps) < len(self.steps):
            name, estimator = self.steps[-1]
            estimator.fit(data, y)
        # Remember width from the first step when available.
        first = self.steps[0][1]
        if hasattr(first, "n_features_in_"):
            self.n_features_in_ = first.n_features_in_
        last_step = self.steps[-1][1]
        if hasattr(last_step, "feature_names_out_"):
            self.feature_names_out_ = last_step.feature_names_out_
        return self

    def _apply_transforms(self, X):
        data = X
        for _, step in self._transform_steps():
            data = step.transform(data)
        return data

    def transform(self, X):
        if len(self._transform_steps()) < len(self.steps):
            raise ValueError(
                "pipeline ends in an estimator; use predict() instead")
        return self._apply_transforms(X)

    def fit_transform(self, X, y=None):
        # Fit every transform step, returning the final transformed data.
        # (A trailing estimator is fitted too, on the transformed data.)
        data = X
        for _, step in self._transform_steps():
            data = step.fit_transform(data, y)
        if len(self._transform_steps()) < len(self.steps):
            self.steps[-1][1].fit(data, y)
        first = self.steps[0][1]
        if hasattr(first, "n_features_in_"):
            self.n_features_in_ = first.n_features_in_
        return data

    def predict(self, X):
        estimator = self.steps[-1][1]
        if not hasattr(estimator, "predict"):
            raise ValueError("final pipeline step has no predict()")
        return estimator.predict(self._apply_transforms(X))

    def predict_proba(self, X):
        estimator = self.steps[-1][1]
        if not hasattr(estimator, "predict_proba"):
            raise ValueError("final pipeline step has no predict_proba()")
        return estimator.predict_proba(self._apply_transforms(X))

    def score(self, X, y):
        return _score_predictions(list(y), list(self.predict(X)), None)


def make_pipeline(*steps):
    """Build a Pipeline with auto-generated unique step names."""
    named, seen = [], Counter()
    for step in steps:
        base = type(step).__name__.lower()
        seen[base] += 1
        name = base if seen[base] == 1 else f"{base}_{seen[base]}"
        named.append((name, step))
    return Pipeline(named)


class ColumnTransformer(BaseTransformer):
    """Apply different transformers to different column subsets.

    ``transformers`` is a list of ``(name, transformer, columns)`` where
    ``columns`` is a list of integer indices -- or, when rows are dicts,
    a list of keys.  ``"passthrough"`` as the transformer copies the
    columns unchanged.  ``remainder`` is ``"drop"`` (default) or
    ``"passthrough"`` for unlisted columns.  Outputs concatenate
    horizontally in declaration order.
    """

    def __init__(self, transformers, remainder="drop"):
        if remainder not in ("drop", "passthrough"):
            raise ValueError("remainder must be 'drop' or 'passthrough'")
        if not transformers:
            raise ValueError("at least one transformer is required")
        self.transformers = list(transformers)
        self.remainder = remainder

    def _select(self, X, columns):
        rows = list(X)
        if rows and isinstance(rows[0], dict):
            return [[row[c] for c in columns] for row in rows]
        return [[row[c] for c in columns] for row in rows]

    def _n_cols(self, X):
        rows = list(X)
        if not rows:
            raise ValueError("X must contain at least one row")
        return len(rows[0])

    def fit(self, X, y=None):
        rows = list(X)
        n_cols = self._n_cols(rows)
        used = []
        self.transformers_ = []
        for name, transformer, columns in self.transformers:
            columns = list(columns)
            subset = self._select(rows, columns)
            if transformer == "passthrough":
                fitted = "passthrough"
            else:
                fitted = transformer.fit(subset, y)
            self.transformers_.append((name, fitted, columns))
            used.extend(columns)
        if rows and isinstance(rows[0], dict):
            all_cols = list(rows[0].keys())
        else:
            all_cols = list(range(n_cols))
        self.remainder_columns_ = [c for c in all_cols if c not in used]
        # Output names: prefer each block's own names, prefixed.
        names = []
        for name, fitted, columns in self.transformers_:
            if fitted == "passthrough":
                names += [f"{name}__{c}" for c in columns]
            else:
                block = fitted.get_feature_names_out()
                if block is None:
                    block = [f"x{i}" for i in range(len(columns))]
                names += [f"{name}__{b}" for b in block]
        if self.remainder == "passthrough":
            names += [f"remainder__{c}" for c in self.remainder_columns_]
        self.feature_names_out_ = names
        return self._remember_input(X, n_cols)

    def transform(self, X):
        _check_fitted(self, "transformers_")
        rows = list(X)
        blocks = []
        for _, fitted, columns in self.transformers_:
            subset = self._select(rows, columns)
            blocks.append(subset if fitted == "passthrough"
                          else fitted.transform(subset))
        if self.remainder == "passthrough" and self.remainder_columns_:
            blocks.append(self._select(rows, self.remainder_columns_))
        out = []
        for i in range(len(rows)):
            new = []
            for block in blocks:
                new.extend(block[i])
            out.append(new)
        return out

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class FeatureUnion(BaseTransformer):
    """Run transformers in parallel on the same X, concatenate outputs.

    Optional ``transformer_weights`` scales each block (useful before
    distance-based models when one block should count more).
    """

    def __init__(self, transformer_list, transformer_weights=None):
        if not transformer_list:
            raise ValueError("at least one transformer is required")
        self.transformer_list = list(transformer_list)
        self.transformer_weights = transformer_weights or {}

    def fit(self, X, y=None):
        names = []
        for name, transformer in self.transformer_list:
            transformer.fit(X, y)
            block = transformer.get_feature_names_out()
            if block:
                names += [f"{name}__{b}" for b in block]
        self.feature_names_out_ = names
        first = self.transformer_list[0][1]
        if hasattr(first, "n_features_in_"):
            self.n_features_in_ = first.n_features_in_
        return self

    def transform(self, X):
        blocks = []
        for name, transformer in self.transformer_list:
            block = transformer.transform(X)
            weight = self.transformer_weights.get(name, 1.0)
            if weight != 1.0:
                block = [[float(v) * weight for v in row] for row in block]
            blocks.append(block)
        out = []
        for i in range(len(blocks[0])):
            new = []
            for block in blocks:
                new.extend(block[i])
            out.append(new)
        return out

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

class VarianceThreshold(BaseTransformer):
    """Drop (near-)constant columns: variance <= ``threshold``.

    The classic first pass -- constant columns carry no signal and break
    some solvers.  ``threshold=0`` drops only exactly-constant columns.
    """

    def __init__(self, threshold=0.0):
        if threshold < 0:
            raise ValueError("threshold must be >= 0")
        self.threshold = float(threshold)

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        self.variances_ = [variance(column_values(rows, j))
                           for j in range(n_cols)]
        self.support_ = [v > self.threshold for v in self.variances_]
        if not any(self.support_):
            raise ValueError(
                "no feature has variance above the threshold; "
                "lower it or check the data")
        self.feature_names_out_ = [f"x{j}" for j in range(n_cols)
                                   if self.support_[j]]
        return self._remember_input(X, n_cols)

    def get_support(self):
        _check_fitted(self, "support_")
        return list(self.support_)

    def transform(self, X):
        _check_fitted(self, "support_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        keep = [j for j, keep_it in enumerate(self.support_) if keep_it]
        return [[row[j] for j in keep] for row in X]


class CorrelationSelector(BaseTransformer):
    """Prune redundant / irrelevant columns by Pearson correlation.

    Two modes:
      * ``mode="pairwise"``: greedily drop the later column of any pair
        with |corr| > ``threshold`` (multicollinearity pruning).  When
        ``y`` is given, the column *less* correlated with y is dropped.
      * ``mode="target"``: keep the ``k`` columns most |correlated|
        with ``y`` (requires y at fit time).
    """

    def __init__(self, threshold=0.9, mode="pairwise", k=None):
        if mode not in ("pairwise", "target"):
            raise ValueError("mode must be 'pairwise' or 'target'")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = float(threshold)
        self.mode = mode
        self.k = k

    def fit(self, X, y=None):
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        cols = [column_values(rows, j) for j in range(n_cols)]
        self.correlation_matrix_ = [
            [correlation(cols[i], cols[j]) for j in range(n_cols)]
            for i in range(n_cols)]
        self.target_correlation_ = (
            [abs(correlation(cols[j], list(y))) for j in range(n_cols)]
            if y is not None else None)
        if self.mode == "target":
            if y is None:
                raise ValueError("mode='target' requires y")
            k = self.k if self.k is not None else n_cols
            ranked = sorted(range(n_cols),
                            key=lambda j: -self.target_correlation_[j])
            keep = sorted(ranked[:k])
        else:
            dropped = set()
            for i in range(n_cols):
                if i in dropped:
                    continue
                for j in range(i + 1, n_cols):
                    if j in dropped:
                        continue
                    if abs(self.correlation_matrix_[i][j]) > self.threshold:
                        if self.target_correlation_ is not None:
                            victim = (i if self.target_correlation_[i]
                                      < self.target_correlation_[j] else j)
                        else:
                            victim = j
                        dropped.add(victim)
                        if victim == i:
                            break
            keep = [j for j in range(n_cols) if j not in dropped]
        self.support_ = [j in set(keep) for j in range(n_cols)]
        self.feature_names_out_ = [f"x{j}" for j in keep]
        return self._remember_input(X, n_cols)

    def get_support(self):
        _check_fitted(self, "support_")
        return list(self.support_)

    def transform(self, X):
        _check_fitted(self, "support_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        keep = [j for j, s in enumerate(self.support_) if s]
        return [[row[j] for j in keep] for row in X]


def _discretise(values, n_bins):
    """Bin numeric values into quantile bins; pass labels through."""
    vals = list(values)
    if all(_is_number(v) or isinstance(v, bool) for v in vals):
        distinct = sorted(set(float(v) for v in vals))
        if len(distinct) <= n_bins:
            index = {v: i for i, v in enumerate(distinct)}
            return [index[float(v)] for v in vals]
        edges = [quantile(vals, i / n_bins) for i in range(1, n_bins)]
        out = []
        for v in vals:
            b = 0
            while b < len(edges) and float(v) > edges[b]:
                b += 1
            out.append(b)
        return out
    index = {v: i for i, v in enumerate(_sorted_categories(vals))}
    return [index[v] for v in vals]


def mutual_information(xs, ys, n_bins=10) -> float:
    """Mutual information (nats) between two variables, approximated by
    quantile-binning continuous sides into ``n_bins`` bins.

    MI = sum p(x,y) * log( p(x,y) / (p(x) p(y)) ).  Zero means
    independent (as far as the binning can tell); larger means stronger
    dependence, linear or not -- unlike correlation.
    """
    pairs = [(x, y) for x, y in zip(xs, ys)
             if not is_missing(x) and not is_missing(y)]
    if not pairs:
        return 0.0
    bx = _discretise([p[0] for p in pairs], n_bins)
    by = _discretise([p[1] for p in pairs], n_bins)
    n = len(pairs)
    joint = Counter(zip(bx, by))
    count_x, count_y = Counter(bx), Counter(by)
    mi = 0.0
    for (x, y), c in joint.items():
        pxy = c / n
        mi += pxy * math.log(pxy / ((count_x[x] / n) * (count_y[y] / n)))
    return max(mi, 0.0)


class MutualInfoSelector(BaseTransformer):
    """Keep the ``k`` columns with highest MI against the target."""

    def __init__(self, k=10, n_bins=10):
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = int(k)
        self.n_bins = int(n_bins)

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("MutualInfoSelector.fit requires y")
        _, n_cols = validate_matrix(X)
        rows = _as_rows(X)
        labels = list(y)
        self.scores_ = [mutual_information(column_values(rows, j), labels,
                                           n_bins=self.n_bins)
                        for j in range(n_cols)]
        ranked = sorted(range(n_cols), key=lambda j: -self.scores_[j])
        keep = sorted(ranked[:min(self.k, n_cols)])
        self.support_ = [j in set(keep) for j in range(n_cols)]
        self.feature_names_out_ = [f"x{j}" for j in keep]
        return self._remember_input(X, n_cols)

    def get_support(self):
        _check_fitted(self, "support_")
        return list(self.support_)

    def transform(self, X):
        _check_fitted(self, "support_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        keep = [j for j, s in enumerate(self.support_) if s]
        return [[row[j] for j in keep] for row in X]


def f_classif_scores(X, y):
    """ANOVA F-statistic per column against a categorical target."""
    rows = _as_rows(X)
    labels = list(y)
    n_cols = len(rows[0])
    classes = _sorted_categories(labels)
    scores = []
    for j in range(n_cols):
        col = [float(v) for v in column_values(rows, j)]
        grand = mean(col)
        ss_between = ss_within = 0.0
        for cls in classes:
            members = [col[i] for i in range(len(col))
                       if labels[i] == cls]
            if not members:
                continue
            mu = mean(members)
            ss_between += len(members) * (mu - grand) ** 2
            ss_within += sum((v - mu) ** 2 for v in members)
        df_between = max(len(classes) - 1, 1)
        df_within = max(len(col) - len(classes), 1)
        if ss_within <= 0:
            scores.append(math.inf if ss_between > 0 else 0.0)
        else:
            scores.append((ss_between / df_between)
                          / (ss_within / df_within))
    return scores


def f_regression_scores(X, y):
    """F-statistic from squared Pearson correlation with a numeric target."""
    rows = _as_rows(X)
    targets = [float(v) for v in y]
    n = len(rows)
    scores = []
    for j in range(len(rows[0])):
        r = correlation(column_values(rows, j), targets)
        r2 = min(r * r, 1.0 - 1e-12)
        scores.append(r2 / (1.0 - r2) * max(n - 2, 1))
    return scores


def chi2_scores(X, y):
    """Chi-squared statistic per non-negative column vs class target."""
    rows = _as_rows(X)
    labels = list(y)
    classes = _sorted_categories(labels)
    class_counts = Counter(labels)
    n = len(labels)
    scores = []
    for j in range(len(rows[0])):
        col = [float(v) for v in column_values(rows, j)]
        if any(v < 0 for v in col):
            raise ValueError("chi2 requires non-negative features")
        total = sum(col)
        if total <= 0:
            scores.append(0.0)
            continue
        stat = 0.0
        for cls in classes:
            observed = sum(col[i] for i in range(n) if labels[i] == cls)
            expected = total * class_counts[cls] / n
            if expected > 0:
                stat += (observed - expected) ** 2 / expected
        scores.append(stat)
    return scores


_SCORE_FUNCS = {
    "f_classif": f_classif_scores,
    "f_regression": f_regression_scores,
    "chi2": chi2_scores,
    "mutual_info": lambda X, y: [
        mutual_information(column_values(_as_rows(X), j), list(y))
        for j in range(len(_as_rows(X)[0]))],
}


class SelectKBest(BaseTransformer):
    """Keep the ``k`` highest-scoring columns under ``score_func``.

    ``score_func`` is a callable ``(X, y) -> scores`` or one of
    ``"f_classif"``, ``"f_regression"``, ``"chi2"``, ``"mutual_info"``.
    ``k="all"`` keeps everything (scores still computed).
    """

    def __init__(self, score_func="f_classif", k=10):
        self.score_func = score_func
        self.k = k

    def fit(self, X, y=None):
        if y is None:
            raise ValueError("SelectKBest.fit requires y")
        _, n_cols = validate_matrix(X)
        func = (_SCORE_FUNCS[self.score_func]
                if isinstance(self.score_func, str) else self.score_func)
        if func is None:
            raise ValueError(f"unknown score_func {self.score_func!r}")
        self.scores_ = list(func(X, y))
        if self.k == "all":
            keep = list(range(n_cols))
        else:
            if self.k < 1:
                raise ValueError("k must be >= 1 or 'all'")
            ranked = sorted(range(n_cols), key=lambda j: -self.scores_[j])
            keep = sorted(ranked[:min(int(self.k), n_cols)])
        self.support_ = [j in set(keep) for j in range(n_cols)]
        self.feature_names_out_ = [f"x{j}" for j in keep]
        return self._remember_input(X, n_cols)

    def get_support(self):
        _check_fitted(self, "support_")
        return list(self.support_)

    def transform(self, X):
        _check_fitted(self, "support_")
        _, n_cols = validate_matrix(X)
        _check_n_features(self, n_cols)
        keep = [j for j, s in enumerate(self.support_) if s]
        return [[row[j] for j in keep] for row in X]

# ---------------------------------------------------------------------------
# Class-imbalance resampling
# ---------------------------------------------------------------------------

def compute_class_weight(y, class_weight="balanced"):
    """Per-class weights: ``n / (n_classes * count_c)`` when balanced.

    Returns ``{label: weight}``.  A dict ``class_weight`` is validated
    and returned as floats; ``None`` yields all-ones.
    """
    labels = list(y)
    if not labels:
        raise ValueError("y must not be empty")
    counts = Counter(labels)
    if class_weight is None:
        return {c: 1.0 for c in counts}
    if isinstance(class_weight, dict):
        return {c: float(class_weight.get(c, 1.0)) for c in counts}
    if class_weight != "balanced":
        raise ValueError("class_weight must be 'balanced', a dict or None")
    n, k = len(labels), len(counts)
    return {c: n / (k * counts[c]) for c in counts}


def compute_sample_weight(y, class_weight="balanced"):
    """Expand :func:`compute_class_weight` to one weight per sample."""
    labels = list(y)
    weights = compute_class_weight(labels, class_weight)
    return [weights[lab] for lab in labels]


def _resolve_sampling_strategy(counts, strategy, mode):
    """Return target count per class for over/under-sampling.

    ``strategy`` may be:
      * ``"auto"`` -- over: raise all to the majority count;
        under: cut all to the minority count.
      * a float in (0, 1] -- minority/majority ratio target for binary
        problems (over-sampling only grows minority classes towards
        ``ratio * majority``; under-sampling shrinks majority classes
        towards ``minority / ratio``).
      * a dict ``{label: target_count}`` -- explicit targets; classes
        absent from the dict keep their current count.
    """
    if isinstance(strategy, dict):
        targets = dict(counts)
        for lab, target in strategy.items():
            if lab not in counts:
                raise ValueError(f"unknown class {lab!r} in strategy")
            targets[lab] = int(target)
        return targets
    if strategy == "auto":
        goal = (max(counts.values()) if mode == "over"
                else min(counts.values()))
        return {c: goal for c in counts}
    if isinstance(strategy, float):
        if not 0.0 < strategy <= 1.0:
            raise ValueError("float sampling_strategy must be in (0, 1]")
        if mode == "over":
            majority = max(counts.values())
            return {c: max(count, int(round(strategy * majority)))
                    for c, count in counts.items()}
        minority = min(counts.values())
        cap = int(round(minority / strategy))
        return {c: min(count, cap) for c, count in counts.items()}
    raise ValueError(f"unsupported sampling_strategy {strategy!r}")


class _BaseSampler:
    """Samplers expose ``fit_resample(X, y) -> (X_new, y_new)``."""

    def fit_resample(self, X, y):  # pragma: no cover - overridden
        raise NotImplementedError

    def fit(self, X, y):
        labels = list(y)
        self.class_counts_ = dict(Counter(labels))
        return self


class RandomOverSampler(_BaseSampler):
    """Duplicate minority rows (with replacement) up to the target.

    Original rows come first, in original order; synthetic duplicates
    are appended and shuffled among themselves only.
    """

    def __init__(self, sampling_strategy="auto", random_state=None):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    def fit_resample(self, X, y):
        rows, labels = _as_rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have different lengths")
        counts = Counter(labels)
        targets = _resolve_sampling_strategy(
            counts, self.sampling_strategy, mode="over")
        rng = _rng(self.random_state)
        by_class = defaultdict(list)
        for idx, lab in enumerate(labels):
            by_class[lab].append(idx)
        extra = []
        for lab in _sorted_categories(counts.keys()):
            need = targets[lab] - counts[lab]
            if need < 0:
                raise ValueError(
                    "over-sampling target below current count for "
                    f"class {lab!r}")
            for _ in range(need):
                extra.append(rng.choice(by_class[lab]))
        rng.shuffle(extra)
        order = list(range(len(rows))) + extra
        self.class_counts_ = dict(Counter(labels[i] for i in order))
        return [rows[i] for i in order], [labels[i] for i in order]


class RandomUnderSampler(_BaseSampler):
    """Randomly discard majority rows down to the target counts.

    ``replacement=True`` samples with replacement (bootstrap-style),
    which can also *grow* a class to an explicit dict target.
    """

    def __init__(self, sampling_strategy="auto", random_state=None,
                 replacement=False):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state
        self.replacement = replacement

    def fit_resample(self, X, y):
        rows, labels = _as_rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have different lengths")
        counts = Counter(labels)
        targets = _resolve_sampling_strategy(
            counts, self.sampling_strategy, mode="under")
        rng = _rng(self.random_state)
        by_class = defaultdict(list)
        for idx, lab in enumerate(labels):
            by_class[lab].append(idx)
        keep = []
        for lab in _sorted_categories(counts.keys()):
            idxs = list(by_class[lab])
            target = targets[lab]
            if target > len(idxs) and not self.replacement:
                raise ValueError(
                    "under-sampling target above current count for "
                    f"class {lab!r} without replacement")
            if self.replacement:
                keep.extend(rng.choice(idxs) for _ in range(target))
            else:
                rng.shuffle(idxs)
                keep.extend(idxs[:target])
        keep.sort()
        self.class_counts_ = dict(Counter(labels[i] for i in keep))
        return [rows[i] for i in keep], [labels[i] for i in keep]


def _euclidean(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2
                         for x, y in zip(a, b)))


class SMOTE(_BaseSampler):
    """Synthetic Minority Over-sampling TEchnique.

    Each synthetic point interpolates between a minority row and one of
    its ``k_neighbors`` nearest minority neighbours:
    ``x_new = x + u * (x_nn - x)`` with ``u ~ Uniform(0, 1)``.  Unlike
    random duplication this widens the minority decision region instead
    of memorising exact copies.  Numeric features only -- encode first.
    """

    def __init__(self, sampling_strategy="auto", k_neighbors=5,
                 random_state=None):
        if k_neighbors < 1:
            raise ValueError("k_neighbors must be >= 1")
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = int(k_neighbors)
        self.random_state = random_state

    def fit_resample(self, X, y):
        _, _ = validate_matrix(X)
        rows, labels = _as_rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have different lengths")
        counts = Counter(labels)
        targets = _resolve_sampling_strategy(
            counts, self.sampling_strategy, mode="over")
        rng = _rng(self.random_state)
        by_class = defaultdict(list)
        for idx, lab in enumerate(labels):
            by_class[lab].append(idx)
        synthetic_rows, synthetic_labels = [], []
        for lab in _sorted_categories(counts.keys()):
            need = targets[lab] - counts[lab]
            if need <= 0:
                continue
            members = [rows[i] for i in by_class[lab]]
            if len(members) < 2:
                raise ValueError(
                    f"SMOTE needs >= 2 samples of class {lab!r} to "
                    "interpolate; use RandomOverSampler instead")
            k = min(self.k_neighbors, len(members) - 1)
            # Precompute each member's k nearest same-class neighbours.
            neighbours = []
            for i, point in enumerate(members):
                ranked = sorted(
                    (j for j in range(len(members)) if j != i),
                    key=lambda j: _euclidean(point, members[j]))
                neighbours.append(ranked[:k])
            for _ in range(need):
                i = rng.randrange(len(members))
                j = rng.choice(neighbours[i])
                u = rng.random()
                synthetic_rows.append([
                    float(a) + u * (float(b) - float(a))
                    for a, b in zip(members[i], members[j])])
                synthetic_labels.append(lab)
        order = list(range(len(synthetic_rows)))
        rng.shuffle(order)
        new_rows = rows + [synthetic_rows[i] for i in order]
        new_labels = labels + [synthetic_labels[i] for i in order]
        self.class_counts_ = dict(Counter(new_labels))
        return new_rows, new_labels


class TomekLinks(_BaseSampler):
    """Remove Tomek links: mutual nearest neighbours of opposite classes.

    Such pairs sit on the decision boundary and mostly add label noise;
    by default only the majority-class member of each link is removed
    (``remove="majority"``), or both with ``remove="both"``.
    """

    def __init__(self, remove="majority"):
        if remove not in ("majority", "both", "minority"):
            raise ValueError("remove must be majority/minority/both")
        self.remove = remove

    def fit_resample(self, X, y):
        validate_matrix(X)
        rows, labels = _as_rows(X), list(y)
        if len(rows) != len(labels):
            raise ValueError("X and y have different lengths")
        n = len(rows)
        nearest = []
        for i in range(n):
            best_j, best_d = None, math.inf
            for j in range(n):
                if i == j:
                    continue
                d = _euclidean(rows[i], rows[j])
                if d < best_d:
                    best_j, best_d = j, d
            nearest.append(best_j)
        counts = Counter(labels)
        majority = max(counts, key=lambda c: counts[c])
        minority = min(counts, key=lambda c: counts[c])
        drop = set()
        self.tomek_pairs_ = []
        for i in range(n):
            j = nearest[i]
            if j is None or j <= i:
                continue
            if nearest[j] == i and labels[i] != labels[j]:
                self.tomek_pairs_.append((i, j))
                if self.remove == "both":
                    drop.update((i, j))
                elif self.remove == "majority":
                    drop.add(i if labels[i] == majority else j)
                else:
                    drop.add(i if labels[i] == minority else j)
        keep = [i for i in range(n) if i not in drop]
        self.class_counts_ = dict(Counter(labels[i] for i in keep))
        return [rows[i] for i in keep], [labels[i] for i in keep]
