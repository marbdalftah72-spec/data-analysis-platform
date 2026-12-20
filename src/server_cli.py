#!/usr/bin/env python3
"""Mega Data Analysis Platform - Module 8/8: HTTP JSON API + CLI.

Pure standard library. Self-contained: every statistic, parser, forecast
method and the synthetic demo generator live in this file. Sibling modules
from the other mega modules are imported only behind guards, so this file
runs correctly whether or not they exist yet.

HTTP API
--------
GET    /                         Arabic RTL / English dashboard (web/index.html)
GET    /api/health               liveness + version + dataset count
GET    /api/docs                 machine-readable endpoint catalogue
GET    /api/datasets             list stored datasets
POST   /api/datasets             upload a dataset via JSON body:
                                   {"name": "...", "format": "csv", "content": "a,b\\n1,2"}
                                   {"name": "...", "format": "json", "rows": [{...}, ...]}
                                   {"name": "...", "rows": [{...}, ...]}   (format inferred)
GET    /api/datasets/<id>        metadata + row preview (?limit=N)
DELETE /api/datasets/<id>        remove a dataset
POST   /api/demo                 generate + store a synthetic dataset
                                   {"scenario": "sales|finance|weather|users",
                                    "rows": 120, "seed": 42, "name": "demo"}
GET    /api/demo?scenario=sales&rows=60&seed=1   same, via query string
POST   /api/profile              {"dataset_id": "..."} or {"rows": [...]}
POST   /api/analyze              profile + group-by / histogram / correlation / outliers
POST   /api/query                filter / select / sort / aggregate rows
POST   /api/forecast             {"dataset_id": "...", "column": "revenue",
                                    "periods": 12, "method": "linear|moving_average|exponential|seasonal"}

Every JSON response uses the envelope {"ok": true, "data": ...} on success
and {"ok": false, "error": {"code": "...", "message": "..."}} on failure.

CLI
---
python -m server_cli serve   [--host 127.0.0.1] [--port 8765]
python -m server_cli demo    [--scenario sales] [--rows 120] [--seed 42]
                             [--format json|csv] [--output FILE]
python -m server_cli profile FILE.csv|FILE.json [--format json|table]
python -m server_cli analyze FILE [--group-by COL] [--metric COL] [--agg mean]
                             [--histogram COL] [--format json|table]
python -m server_cli query   FILE [--where "revenue>1000"]... [--select a,b]
                             [--sort-by COL] [--desc] [--limit 20]
python -m server_cli forecast FILE --column COL [--periods 12]
                             [--method linear] [--format json|table]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import uuid
from collections import Counter
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

# --- Guarded sibling imports (other mega modules may not exist yet) ---------
try:  # pragma: no cover - depends on sibling modules
    from . import stats_engine as _stats_engine  # type: ignore
except Exception:  # pragma: no cover
    try:
        import stats_engine as _stats_engine  # type: ignore
    except Exception:
        _stats_engine = None  # type: ignore

try:  # pragma: no cover
    from . import forecasting as _forecasting  # type: ignore
except Exception:  # pragma: no cover
    try:
        import forecasting as _forecasting  # type: ignore
    except Exception:
        _forecasting = None  # type: ignore

VERSION = "1.0.0"
MAX_BODY_BYTES = 10 * 1024 * 1024          # 10 MiB upload ceiling
MAX_ROWS = 200_000
MAX_DEMO_ROWS = 10_000
AGGREGATIONS = ("count", "sum", "mean", "median", "min", "max", "std")
FORECAST_METHODS = ("linear", "moving_average", "exponential", "seasonal")
DEMO_SCENARIOS = ("sales", "finance", "weather", "users")
FILTER_OPS = ("eq", "ne", "gt", "gte", "lt", "lte", "contains", "startswith",
              "in", "not_in", "is_null", "not_null")


class ApiError(Exception):
    """Error carrying an HTTP status and a stable machine-readable code."""

    def __init__(self, message: str, status: int = 400, code: str = "bad_request"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# Value coercion / type inference
# ---------------------------------------------------------------------------
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?$")
_NULL_TOKENS = {"", "null", "none", "na", "n/a", "nan", "-"}


def coerce_value(value: Any) -> Any:
    """Convert a raw cell (usually a CSV string) to int/float/bool/None/str."""
    if value is None or isinstance(value, (int, float, bool)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return value
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in _NULL_TOKENS:
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if _INT_RE.match(text):
        try:
            return int(text)
        except ValueError:
            return text
    if _FLOAT_RE.match(text) and any(c in text for c in ".eE"):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and not (isinstance(value, float) and (math.isnan(value) or math.isinf(value)))


def infer_type(values: Sequence[Any]) -> str:
    """Infer a column type: numeric | boolean | date | categorical | empty."""
    present = [v for v in values if v is not None]
    if not present:
        return "empty"
    if all(isinstance(v, bool) for v in present):
        return "boolean"
    if all(is_number(v) for v in present):
        return "numeric"
    if all(isinstance(v, str) and _DATE_RE.match(v) for v in present):
        return "date"
    return "categorical"


def columns_of(rows: Sequence[dict]) -> list[str]:
    """Ordered union of keys across all rows."""
    seen: dict[str, None] = {}
    for row in rows:
        for key in row.keys():
            seen.setdefault(str(key), None)
    return list(seen.keys())


def normalize_rows(raw_rows: Iterable[Any]) -> list[dict]:
    """Validate/coerce an iterable of mappings into clean row dicts."""
    rows: list[dict] = []
    for i, raw in enumerate(raw_rows):
        if not isinstance(raw, dict):
            raise ApiError(f"row {i} is not an object", code="invalid_rows")
        row = {str(k): coerce_value(v) for k, v in raw.items()}
        rows.append(row)
        if len(rows) > MAX_ROWS:
            raise ApiError(f"dataset exceeds {MAX_ROWS} rows", status=413,
                           code="too_many_rows")
    if not rows:
        raise ApiError("dataset contains no rows", code="empty_dataset")
    # Fill missing keys with None so every row has the same shape.
    cols = columns_of(rows)
    for row in rows:
        for col in cols:
            row.setdefault(col, None)
    return rows


def parse_csv_text(text: str) -> list[dict]:
    if not isinstance(text, str) or not text.strip():
        raise ApiError("CSV content is empty", code="empty_dataset")
    # Sniff the delimiter (comma / semicolon / tab / pipe), default comma.
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    if not reader.fieldnames or all(not (f or "").strip() for f in reader.fieldnames):
        raise ApiError("CSV content has no header row", code="invalid_csv")
    raw = []
    for record in reader:
        if record is None:
            continue
        # Skip fully blank lines; drop the None restkey bucket.
        cleaned = {k: v for k, v in record.items() if k is not None}
        if all(v is None or str(v).strip() == "" for v in cleaned.values()):
            continue
        raw.append(cleaned)
    return normalize_rows(raw)


def parse_json_text(text: str) -> list[dict]:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ApiError(f"invalid JSON: {exc}", code="invalid_json") from exc
    return rows_from_payload(payload)


def rows_from_payload(payload: Any) -> list[dict]:
    """Accept a list of objects, or {'rows'|'data': [...]}, or columnar dict."""
    if isinstance(payload, dict):
        for key in ("rows", "data", "records"):
            if key in payload:
                return rows_from_payload(payload[key])
        # Columnar form: {"revenue": [1, 2], "region": ["a", "b"]}
        if payload and all(isinstance(v, list) for v in payload.values()):
            lengths = {len(v) for v in payload.values()}
            if len(lengths) != 1:
                raise ApiError("columnar arrays have different lengths",
                               code="invalid_rows")
            n = lengths.pop()
            return normalize_rows(
                {col: payload[col][i] for col in payload} for i in range(n))
        raise ApiError("JSON object must contain 'rows'/'data' or columns",
                       code="invalid_rows")
    if isinstance(payload, list):
        return normalize_rows(payload)
    raise ApiError("expected a JSON array of row objects", code="invalid_rows")


def parse_dataset_body(body: dict) -> tuple[str, list[dict]]:
    """Extract (name, rows) from an upload request body."""
    if not isinstance(body, dict):
        raise ApiError("request body must be a JSON object", code="invalid_body")
    name = str(body.get("name") or "dataset").strip() or "dataset"
    fmt = str(body.get("format") or "").strip().lower()
    if "rows" in body or "data" in body or "records" in body:
        return name, rows_from_payload(body)
    content = body.get("content")
    if content is None:
        raise ApiError("provide 'rows' (array) or 'content' (csv/json text)",
                       code="missing_content")
    if isinstance(content, (list, dict)):
        return name, rows_from_payload(content)
    if fmt == "csv":
        return name, parse_csv_text(str(content))
    if fmt == "json":
        return name, parse_json_text(str(content))
    # Infer from the first non-space character.
    stripped = str(content).lstrip()
    if stripped.startswith(("[", "{")):
        return name, parse_json_text(str(content))
    return name, parse_csv_text(str(content))


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_vals[int(rank)])
    weight = rank - low
    return float(sorted_vals[low] * (1 - weight) + sorted_vals[high] * weight)


def numeric_summary(values: Sequence[float]) -> dict:
    vals = sorted(float(v) for v in values)
    n = len(vals)
    mean = statistics.fmean(vals)
    median = statistics.median(vals)
    std = statistics.pstdev(vals) if n > 1 else 0.0
    q1, q3 = _percentile(vals, 25), _percentile(vals, 75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = [v for v in vals if v < lower or v > upper]
    return {
        "count": n, "mean": round(mean, 6), "median": round(median, 6),
        "std": round(std, 6), "variance": round(std * std, 6),
        "min": vals[0], "max": vals[-1], "range": round(vals[-1] - vals[0], 6),
        "sum": round(math.fsum(vals), 6),
        "q1": round(q1, 6), "q3": round(q3, 6), "iqr": round(iqr, 6),
        "p10": round(_percentile(vals, 10), 6),
        "p90": round(_percentile(vals, 90), 6),
        "skewness": round(_skewness(vals, mean, std), 6),
        "outlier_count": len(outliers),
        "outliers": outliers[:20],
    }


def _skewness(vals: Sequence[float], mean: float, std: float) -> float:
    if std == 0 or len(vals) < 3:
        return 0.0
    return math.fsum(((v - mean) / std) ** 3 for v in vals) / len(vals)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys)
             if is_number(x) and is_number(y)]
    if len(pairs) < 3:
        return None
    mx = statistics.fmean(p[0] for p in pairs)
    my = statistics.fmean(p[1] for p in pairs)
    num = math.fsum((x - mx) * (y - my) for x, y in pairs)
    den = math.sqrt(math.fsum((x - mx) ** 2 for x, _ in pairs)
                    * math.fsum((y - my) ** 2 for _, y in pairs))
    if den == 0:
        return None
    return round(num / den, 6)


def profile_dataset(rows: Sequence[dict]) -> dict:
    """Full per-column profile plus shape / quality summary."""
    cols = columns_of(rows)
    column_profiles: list[dict] = []
    numeric_cols: list[str] = []
    total_missing = 0
    for col in cols:
        values = [row.get(col) for row in rows]
        present = [v for v in values if v is not None]
        missing = len(values) - len(present)
        total_missing += missing
        ctype = infer_type(values)
        entry: dict[str, Any] = {
            "name": col, "type": ctype, "count": len(present),
            "missing": missing,
            "missing_pct": round(100.0 * missing / len(values), 3) if values else 0.0,
            "unique": len({str(v) for v in present}),
        }
        if ctype == "numeric":
            numeric_cols.append(col)
            entry["stats"] = numeric_summary([float(v) for v in present])
        elif ctype in ("categorical", "boolean", "date"):
            counts = Counter(str(v) for v in present)
            entry["top_values"] = [
                {"value": val, "count": cnt,
                 "pct": round(100.0 * cnt / len(present), 3) if present else 0.0}
                for val, cnt in counts.most_common(10)
            ]
            if ctype == "date" and present:
                entry["min"] = min(str(v) for v in present)
                entry["max"] = max(str(v) for v in present)
        column_profiles.append(entry)

    correlations: dict[str, dict[str, Optional[float]]] = {}
    for a in numeric_cols:
        correlations[a] = {}
        for b in numeric_cols:
            correlations[a][b] = 1.0 if a == b else pearson(
                [r.get(a) for r in rows], [r.get(b) for r in rows])

    duplicate_rows = len(rows) - len({
        json.dumps(r, sort_keys=True, default=str) for r in rows})
    cells = max(len(rows) * len(cols), 1)
    return {
        "row_count": len(rows), "column_count": len(cols), "columns": cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": [c["name"] for c in column_profiles
                                 if c["type"] == "categorical"],
        "date_columns": [c["name"] for c in column_profiles if c["type"] == "date"],
        "missing_cells": total_missing,
        "missing_pct": round(100.0 * total_missing / cells, 3),
        "duplicate_rows": duplicate_rows,
        "column_profiles": column_profiles,
        "correlations": correlations,
    }


def histogram(values: Sequence[float], bins: int = 10) -> dict:
    vals = [float(v) for v in values if is_number(v)]
    if not vals:
        raise ApiError("histogram needs numeric values", code="no_numeric_values")
    bins = max(1, min(int(bins), 100))
    lo, hi = min(vals), max(vals)
    if lo == hi:
        return {"bins": [{"start": lo, "end": hi, "count": len(vals)}],
                "bin_width": 0.0, "min": lo, "max": hi}
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in vals:
        idx = min(int((v - lo) / width), bins - 1)
        counts[idx] += 1
    return {
        "bins": [{"start": round(lo + i * width, 6),
                  "end": round(lo + (i + 1) * width, 6),
                  "count": counts[i]} for i in range(bins)],
        "bin_width": round(width, 6), "min": lo, "max": hi,
    }


def aggregate(values: Sequence[Any], agg: str) -> Optional[float]:
    if agg == "count":
        return float(len([v for v in values if v is not None]))
    nums = [float(v) for v in values if is_number(v)]
    if not nums:
        return None
    if agg == "sum":
        return round(math.fsum(nums), 6)
    if agg == "mean":
        return round(statistics.fmean(nums), 6)
    if agg == "median":
        return round(statistics.median(nums), 6)
    if agg == "min":
        return min(nums)
    if agg == "max":
        return max(nums)
    if agg == "std":
        return round(statistics.pstdev(nums), 6) if len(nums) > 1 else 0.0
    raise ApiError(f"unknown aggregation '{agg}'; use one of {AGGREGATIONS}",
                   code="invalid_aggregation")


def group_by_aggregate(rows: Sequence[dict], group_col: str,
                       metric_col: Optional[str], agg: str = "mean",
                       limit: int = 50) -> list[dict]:
    cols = columns_of(rows)
    if group_col not in cols:
        raise ApiError(f"unknown column '{group_col}'", code="unknown_column")
    if agg != "count" and (not metric_col or metric_col not in cols):
        raise ApiError(f"unknown metric column '{metric_col}'",
                       code="unknown_column")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = row.get(group_col)
        groups.setdefault("(null)" if key is None else str(key), []).append(row)
    result = []
    for key, members in groups.items():
        values = [m.get(metric_col) for m in members] if metric_col else members
        result.append({"group": key, "rows": len(members),
                       "value": aggregate(values, agg),
                       "aggregation": agg, "metric": metric_col})
    result.sort(key=lambda r: (r["value"] is None,
                               -(r["value"] or 0)))
    return result[:max(1, int(limit))]


def strongest_correlations(profile: dict, limit: int = 10) -> list[dict]:
    pairs = []
    corr = profile.get("correlations", {})
    cols = list(corr.keys())
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            value = corr[a].get(b)
            if value is not None:
                pairs.append({"a": a, "b": b, "correlation": value,
                              "strength": _corr_strength(value)})
    pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)
    return pairs[:limit]


def _corr_strength(value: float) -> str:
    mag = abs(value)
    if mag >= 0.8:
        return "very_strong"
    if mag >= 0.6:
        return "strong"
    if mag >= 0.4:
        return "moderate"
    if mag >= 0.2:
        return "weak"
    return "negligible"


def analyze_dataset(rows: Sequence[dict], options: Optional[dict] = None) -> dict:
    """Profile + optional group-by, histogram, outliers and insights."""
    options = options or {}
    profile = profile_dataset(rows)
    result: dict[str, Any] = {"profile": profile,
                              "top_correlations": strongest_correlations(profile)}
    group_col = options.get("group_by")
    if group_col:
        agg = str(options.get("agg") or "mean").lower()
        if agg not in AGGREGATIONS:
            raise ApiError(f"agg must be one of {AGGREGATIONS}",
                           code="invalid_aggregation")
        metric = options.get("metric")
        if agg != "count" and not metric:
            metric = profile["numeric_columns"][0] if profile["numeric_columns"] else None
        result["group_by"] = {
            "column": group_col, "metric": metric, "aggregation": agg,
            "groups": group_by_aggregate(rows, str(group_col), metric, agg,
                                         int(options.get("limit") or 50)),
        }
    hist_col = options.get("histogram")
    if hist_col:
        if hist_col not in profile["columns"]:
            raise ApiError(f"unknown column '{hist_col}'", code="unknown_column")
        result["histogram"] = {"column": hist_col, **histogram(
            [r.get(hist_col) for r in rows], int(options.get("bins") or 10))}
    # Outlier summary for every numeric column + plain-language insights.
    result["outliers"] = {
        c["name"]: {"count": c["stats"]["outlier_count"],
                    "values": c["stats"]["outliers"]}
        for c in profile["column_profiles"] if c["type"] == "numeric"
    }
    result["insights"] = _insights(profile, result)
    return result


def _insights(profile: dict, analysis: dict) -> list[str]:
    notes: list[str] = []
    notes.append(f"{profile['row_count']} rows x {profile['column_count']} columns; "
                 f"{profile['missing_pct']}% of cells are missing.")
    if profile["duplicate_rows"]:
        notes.append(f"{profile['duplicate_rows']} duplicate row(s) detected.")
    for pair in analysis.get("top_correlations", [])[:3]:
        if abs(pair["correlation"]) >= 0.4:
            direction = "positive" if pair["correlation"] > 0 else "negative"
            notes.append(f"'{pair['a']}' and '{pair['b']}' show a "
                         f"{pair['strength'].replace('_', ' ')} {direction} "
                         f"correlation ({pair['correlation']}).")
    for col, info in analysis.get("outliers", {}).items():
        if info["count"]:
            notes.append(f"'{col}' has {info['count']} IQR outlier(s).")
    for col in profile["column_profiles"]:
        if col["missing_pct"] >= 20:
            notes.append(f"'{col['name']}' is missing in {col['missing_pct']}% of rows.")
    return notes


# ---------------------------------------------------------------------------
# Query engine
# ---------------------------------------------------------------------------
def _compare(cell: Any, op: str, target: Any) -> bool:
    if op == "is_null":
        return cell is None
    if op == "not_null":
        return cell is not None
    if cell is None:
        return op == "ne" and target is not None
    target = coerce_value(target) if isinstance(target, str) else target
    if op in ("in", "not_in"):
        options = target if isinstance(target, (list, tuple)) else [target]
        options = [coerce_value(o) if isinstance(o, str) else o for o in options]
        found = cell in options or str(cell) in {str(o) for o in options}
        return found if op == "in" else not found
    if op in ("contains", "startswith"):
        hay, needle = str(cell).lower(), str(target).lower()
        return needle in hay if op == "contains" else hay.startswith(needle)
    # Numeric comparison when both sides look numeric, else string compare.
    left, right = cell, target
    if is_number(cell) and is_number(target):
        left, right = float(cell), float(target)
    elif isinstance(cell, bool) or isinstance(target, bool):
        left, right = bool(cell), bool(target)
    else:
        left, right = str(cell), str(target)
    if op == "eq":
        return left == right
    if op == "ne":
        return left != right
    if op == "gt":
        return left > right
    if op == "gte":
        return left >= right
    if op == "lt":
        return left < right
    if op == "lte":
        return left <= right
    raise ApiError(f"unknown filter operator '{op}'; use one of {FILTER_OPS}",
                   code="invalid_operator")


def query_dataset(rows: Sequence[dict], spec: Optional[dict] = None) -> dict:
    """Filter / select / sort / paginate, or aggregate with group_by.

    spec = {"filters": [{"column": c, "op": "gt", "value": v}, ...],
            "select": [cols], "sort_by": col, "descending": bool,
            "limit": n, "offset": n,
            "group_by": col, "metric": col, "agg": "mean"}
    """
    spec = spec or {}
    cols = columns_of(rows)
    filters = spec.get("filters") or spec.get("where") or []
    if isinstance(filters, dict):
        filters = [filters]
    filtered = list(rows)
    for flt in filters:
        if not isinstance(flt, dict) or "column" not in flt:
            raise ApiError("each filter needs a 'column'", code="invalid_filter")
        col = str(flt["column"])
        if col not in cols:
            raise ApiError(f"unknown column '{col}'", code="unknown_column")
        op = str(flt.get("op") or "eq").lower()
        if op not in FILTER_OPS:
            raise ApiError(f"unknown filter operator '{op}'",
                           code="invalid_operator")
        value = flt.get("value")
        filtered = [r for r in filtered if _compare(r.get(col), op, value)]

    total = len(filtered)
    if spec.get("group_by"):
        agg = str(spec.get("agg") or "count").lower()
        if agg not in AGGREGATIONS:
            raise ApiError(f"agg must be one of {AGGREGATIONS}",
                           code="invalid_aggregation")
        groups = group_by_aggregate(filtered, str(spec["group_by"]),
                                    spec.get("metric"), agg,
                                    int(spec.get("limit") or 100)) \
            if filtered else []
        return {"mode": "aggregate", "total_matched": total,
                "group_by": spec["group_by"], "metric": spec.get("metric"),
                "aggregation": agg, "groups": groups,
                "rows": groups, "returned": len(groups)}

    sort_by = spec.get("sort_by") or spec.get("order_by")
    if sort_by:
        if sort_by not in cols:
            raise ApiError(f"unknown column '{sort_by}'", code="unknown_column")
        descending = bool(spec.get("descending") or spec.get("desc"))
        present = [r for r in filtered if r.get(sort_by) is not None]
        missing = [r for r in filtered if r.get(sort_by) is None]
        present.sort(
            key=lambda r: float(r[sort_by]) if is_number(r.get(sort_by))
            else str(r.get(sort_by)),
            reverse=descending)
        filtered = present + missing  # nulls always last, either direction
    offset = max(0, int(spec.get("offset") or 0))
    limit = int(spec.get("limit") or 100)
    limit = max(1, min(limit, 10_000))
    page = filtered[offset:offset + limit]
    select = spec.get("select")
    if select:
        if isinstance(select, str):
            select = [s.strip() for s in select.split(",") if s.strip()]
        unknown = [c for c in select if c not in cols]
        if unknown:
            raise ApiError(f"unknown column(s): {', '.join(unknown)}",
                           code="unknown_column")
        page = [{c: row.get(c) for c in select} for row in page]
        out_cols = list(select)
    else:
        out_cols = cols
    return {"mode": "rows", "total_matched": total, "returned": len(page),
            "offset": offset, "limit": limit, "columns": out_cols,
            "rows": page}


_WHERE_RE = re.compile(r"^\s*(.+?)\s*(>=|<=|!=|=|>|<|~)\s*(.+?)\s*$")
_WHERE_OPS = {"=": "eq", "!=": "ne", ">": "gt", ">=": "gte",
              "<": "lt", "<=": "lte", "~": "contains"}


def parse_where_clause(text: str) -> dict:
    """Parse a CLI clause like ``revenue>1000`` or ``region=Cairo``."""
    match = _WHERE_RE.match(text or "")
    if not match:
        raise ApiError(f"cannot parse filter '{text}'; expected column<op>value "
                       f"with op one of = != > >= < <= ~",
                       code="invalid_filter")
    column, symbol, raw = match.groups()
    return {"column": column.strip(), "op": _WHERE_OPS[symbol],
            "value": coerce_value(raw.strip().strip("'\""))}


# ---------------------------------------------------------------------------
# Forecasting (linear / moving average / exponential / seasonal naive)
# ---------------------------------------------------------------------------
def _linear_fit(values: Sequence[float]) -> tuple[float, float, float]:
    n = len(values)
    xs = list(range(n))
    mx, my = statistics.fmean(xs), statistics.fmean(values)
    den = math.fsum((x - mx) ** 2 for x in xs)
    slope = math.fsum((x - mx) * (y - my) for x, y in zip(xs, values)) / den \
        if den else 0.0
    intercept = my - slope * mx
    fitted = [intercept + slope * x for x in xs]
    ss_res = math.fsum((y - f) ** 2 for y, f in zip(values, fitted))
    ss_tot = math.fsum((y - my) ** 2 for y in values)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    return slope, intercept, r2


def _forecast_values(values: list[float], periods: int, method: str,
                     window: int = 3, alpha: float = 0.3,
                     season: int = 7) -> list[float]:
    n = len(values)
    if method == "linear":
        slope, intercept, _ = _linear_fit(values)
        return [intercept + slope * (n + h) for h in range(periods)]
    if method == "moving_average":
        window = max(1, min(int(window), n))
        history = list(values)
        out = []
        for _ in range(periods):
            nxt = statistics.fmean(history[-window:])
            out.append(nxt)
            history.append(nxt)
        return out
    if method == "exponential":
        alpha = min(max(float(alpha), 0.01), 0.99)
        level = values[0]
        for v in values[1:]:
            level = alpha * v + (1 - alpha) * level
        # Holt-style trend from the linear fit, damped, keeps it from flat-lining.
        slope, _, _ = _linear_fit(values)
        return [level + slope * (h + 1) * 0.5 for h in range(periods)]
    if method == "seasonal":
        season = max(1, min(int(season), n))
        slope, _, _ = _linear_fit(values)
        last_season = values[-season:]
        return [last_season[h % season] + slope * season * (h // season + 1)
                for h in range(periods)]
    raise ApiError(f"method must be one of {FORECAST_METHODS}",
                   code="invalid_method")


def forecast_series(values: Sequence[Any], periods: int = 12,
                    method: str = "linear", window: int = 3,
                    alpha: float = 0.3, season: int = 7) -> dict:
    """Forecast the next ``periods`` points with intervals + holdout metrics."""
    nums = [float(v) for v in values if is_number(v)]
    if len(nums) < 3:
        raise ApiError("forecasting needs at least 3 numeric values",
                       code="insufficient_data")
    periods = int(periods)
    if periods < 1 or periods > 365:
        raise ApiError("periods must be between 1 and 365",
                       code="invalid_periods")
    method = str(method or "linear").lower()
    if method not in FORECAST_METHODS:
        raise ApiError(f"method must be one of {FORECAST_METHODS}",
                       code="invalid_method")

    predictions = _forecast_values(nums, periods, method, window, alpha, season)
    slope, intercept, r2 = _linear_fit(nums)
    residuals = [y - (intercept + slope * i) for i, y in enumerate(nums)]
    resid_std = statistics.pstdev(residuals) if len(residuals) > 1 else 0.0
    points = []
    for h, pred in enumerate(predictions, start=1):
        margin = 1.96 * resid_std * math.sqrt(h)
        points.append({"step": h, "index": len(nums) + h - 1,
                       "forecast": round(pred, 6),
                       "lower": round(pred - margin, 6),
                       "upper": round(pred + margin, 6)})

    metrics = None
    if len(nums) >= 10:  # hold out the last 20% and score the same method
        cut = max(3, int(len(nums) * 0.8))
        train, actual = nums[:cut], nums[cut:]
        predicted = _forecast_values(train, len(actual), method,
                                     window, alpha, season)
        errors = [a - p for a, p in zip(actual, predicted)]
        metrics = {
            "holdout_points": len(actual),
            "mae": round(statistics.fmean(abs(e) for e in errors), 6),
            "rmse": round(math.sqrt(statistics.fmean(e * e for e in errors)), 6),
            "mape_pct": round(statistics.fmean(
                abs(e / a) * 100 for e, a in zip(errors, actual) if a != 0), 4)
            if any(a != 0 for a in actual) else None,
        }
    direction = "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat"
    return {
        "method": method, "periods": periods, "history_points": len(nums),
        "last_value": nums[-1], "history": nums,
        "trend": {"slope_per_step": round(slope, 6),
                  "intercept": round(intercept, 6), "r_squared": round(r2, 6),
                  "direction": direction},
        "residual_std": round(resid_std, 6),
        "forecast": points, "metrics": metrics,
    }


def forecast_dataset(rows: Sequence[dict], spec: Optional[dict] = None) -> dict:
    spec = spec or {}
    column = spec.get("column") or spec.get("metric")
    cols = columns_of(rows)
    if not column:
        numeric = [c for c in cols
                   if infer_type([r.get(c) for r in rows]) == "numeric"]
        if not numeric:
            raise ApiError("no numeric column available to forecast",
                           code="no_numeric_values")
        column = numeric[-1]
    if column not in cols:
        raise ApiError(f"unknown column '{column}'", code="unknown_column")
    # Optional chronological ordering before extracting the series.
    ordered = list(rows)
    date_col = spec.get("date_column")
    if date_col and date_col in cols:
        ordered.sort(key=lambda r: str(r.get(date_col)))
    result = forecast_series(
        [r.get(column) for r in ordered],
        periods=int(spec.get("periods") or 12),
        method=str(spec.get("method") or "linear"),
        window=int(spec.get("window") or 3),
        alpha=float(spec.get("alpha") or 0.3),
        season=int(spec.get("season") or 7))
    result["column"] = column
    return result


# ---------------------------------------------------------------------------
# Synthetic demo dataset generator
# ---------------------------------------------------------------------------
_REGIONS = ["القاهرة", "الجيزة", "الإسكندرية", "المنصورة", "أسيوط", "طنطا"]
_PRODUCTS = ["هاتف", "حاسوب محمول", "سماعات", "ساعة ذكية", "لوحة مفاتيح", "شاشة"]
_CHANNELS = ["متجر", "موقع إلكتروني", "تطبيق", "موزع"]
_CITIES = ["القاهرة", "الإسكندرية", "أسوان", "الغردقة", "شرم الشيخ"]
_SYMBOLS = ["EGX30", "COMI", "SWDY", "ETEL", "HRHO"]


def generate_demo(scenario: str = "sales", rows: int = 120,
                  seed: int = 42) -> list[dict]:
    """Deterministic synthetic dataset (same seed -> same rows)."""
    scenario = str(scenario or "sales").lower()
    if scenario not in DEMO_SCENARIOS:
        raise ApiError(f"scenario must be one of {DEMO_SCENARIOS}",
                       code="invalid_scenario")
    rows = int(rows)
    if rows < 1 or rows > MAX_DEMO_ROWS:
        raise ApiError(f"rows must be between 1 and {MAX_DEMO_ROWS}",
                       code="invalid_rows")
    rng = random.Random(seed)
    start = date(2024, 1, 1)
    out: list[dict] = []
    price_level = 100.0
    for i in range(rows):
        day = start + timedelta(days=i)
        weekly = math.sin(2 * math.pi * (i % 7) / 7.0)
        yearly = math.sin(2 * math.pi * i / 365.0)
        if scenario == "sales":
            units = max(1, int(40 + 0.25 * i + 18 * weekly + rng.gauss(0, 8)))
            price = round(rng.uniform(50, 500), 2)
            revenue = round(units * price, 2)
            cost = round(revenue * rng.uniform(0.55, 0.8), 2)
            out.append({
                "date": day.isoformat(), "region": rng.choice(_REGIONS),
                "product": rng.choice(_PRODUCTS),
                "channel": rng.choice(_CHANNELS), "units": units,
                "price": price, "revenue": revenue, "cost": cost,
                "profit": round(revenue - cost, 2),
                "discount_pct": round(rng.uniform(0, 25), 2),
            })
        elif scenario == "finance":
            drift = 0.0015 + 0.004 * weekly
            change = rng.gauss(drift, 0.018)
            open_price = price_level
            close = max(1.0, open_price * (1 + change))
            price_level = close
            out.append({
                "date": day.isoformat(), "symbol": rng.choice(_SYMBOLS),
                "open": round(open_price, 2), "close": round(close, 2),
                "high": round(max(open_price, close) * rng.uniform(1.0, 1.02), 2),
                "low": round(min(open_price, close) * rng.uniform(0.98, 1.0), 2),
                "volume": int(rng.uniform(10_000, 900_000)),
                "return_pct": round(change * 100, 4),
            })
        elif scenario == "weather":
            temp = 24 + 8 * yearly + 3 * weekly + rng.gauss(0, 2.5)
            out.append({
                "date": day.isoformat(), "city": rng.choice(_CITIES),
                "temperature": round(temp, 2),
                "humidity": round(min(95, max(10, 55 - 1.2 * (temp - 24)
                                               + rng.gauss(0, 8))), 2),
                "rainfall_mm": round(max(0.0, rng.gauss(1.5, 4.0)), 2),
                "wind_kmh": round(max(0.0, 14 + rng.gauss(0, 6)), 2),
            })
        else:  # users
            signups = max(0, int(220 + 1.8 * i + 90 * weekly + rng.gauss(0, 35)))
            active = int(signups * rng.uniform(2.5, 4.5))
            out.append({
                "date": day.isoformat(), "signups": signups,
                "active_users": active,
                "sessions": int(active * rng.uniform(1.2, 2.4)),
                "churn_pct": round(rng.uniform(1.5, 6.5), 2),
                "conversion_pct": round(rng.uniform(2.0, 9.0), 2),
            })
    return out


def rows_to_csv(rows: Sequence[dict]) -> str:
    cols = columns_of(rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: ("" if row.get(c) is None else row.get(c))
                         for c in cols})
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# In-memory dataset store (thread-safe)
# ---------------------------------------------------------------------------
class DatasetStore:
    """Thread-safe in-memory store; datasets live for the process lifetime."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._datasets: dict[str, dict] = {}

    def add(self, name: str, rows: list[dict], source: str = "upload") -> dict:
        dataset_id = uuid.uuid4().hex[:12]
        record = {
            "id": dataset_id, "name": name, "source": source,
            "rows": rows, "columns": columns_of(rows),
            "row_count": len(rows), "column_count": len(columns_of(rows)),
        }
        with self._lock:
            self._datasets[dataset_id] = record
        return self._public(record)

    def get(self, dataset_id: str) -> dict:
        with self._lock:
            record = self._datasets.get(str(dataset_id))
        if record is None:
            raise ApiError(f"dataset '{dataset_id}' not found", status=404,
                           code="dataset_not_found")
        return record

    def delete(self, dataset_id: str) -> dict:
        with self._lock:
            record = self._datasets.pop(str(dataset_id), None)
        if record is None:
            raise ApiError(f"dataset '{dataset_id}' not found", status=404,
                           code="dataset_not_found")
        return {"deleted": record["id"], "name": record["name"]}

    def list(self) -> list[dict]:
        with self._lock:
            return [self._public(r) for r in self._datasets.values()]

    def __len__(self) -> int:
        with self._lock:
            return len(self._datasets)

    @staticmethod
    def _public(record: dict) -> dict:
        return {k: record[k] for k in
                ("id", "name", "source", "columns", "row_count", "column_count")}


STORE = DatasetStore()


def resolve_rows(store: DatasetStore, body: dict) -> tuple[Optional[str], list[dict]]:
    """Rows for an analysis request: by dataset_id or inline in the body."""
    if not isinstance(body, dict):
        raise ApiError("request body must be a JSON object", code="invalid_body")
    dataset_id = body.get("dataset_id") or body.get("id")
    if dataset_id:
        return str(dataset_id), store.get(str(dataset_id))["rows"]
    if any(k in body for k in ("rows", "data", "records", "content")):
        _, rows = parse_dataset_body(body)
        return None, rows
    raise ApiError("provide 'dataset_id' or inline 'rows'/'content'",
                   code="missing_dataset")


API_DOCS = {
    "name": "Mega Data Analysis Platform API", "version": VERSION,
    "envelope": {"success": {"ok": True, "data": "..."},
                 "error": {"ok": False,
                           "error": {"code": "...", "message": "..."}}},
    "endpoints": [
        {"method": "GET", "path": "/", "description": "Arabic/English dashboard"},
        {"method": "GET", "path": "/api/health", "description": "Liveness check"},
        {"method": "GET", "path": "/api/docs", "description": "This catalogue"},
        {"method": "GET", "path": "/api/datasets", "description": "List datasets"},
        {"method": "POST", "path": "/api/datasets",
         "description": "Upload via JSON body {name, format: csv|json, content} or {name, rows}"},
        {"method": "GET", "path": "/api/datasets/<id>?limit=20",
         "description": "Dataset metadata + preview"},
        {"method": "DELETE", "path": "/api/datasets/<id>",
         "description": "Delete a dataset"},
        {"method": "POST", "path": "/api/demo",
         "description": "Generate synthetic dataset {scenario, rows, seed, name}"},
        {"method": "GET", "path": "/api/demo?scenario=sales&rows=120&seed=42",
         "description": "Generate synthetic dataset via query string"},
        {"method": "POST", "path": "/api/profile",
         "description": "Column profile {dataset_id} or {rows}"},
        {"method": "POST", "path": "/api/analyze",
         "description": "Profile + group_by/histogram/correlation/outliers"},
        {"method": "POST", "path": "/api/query",
         "description": "Filter/select/sort/aggregate {filters, select, sort_by, limit, group_by, metric, agg}"},
        {"method": "POST", "path": "/api/forecast",
         "description": "Forecast {column, periods, method: linear|moving_average|exponential|seasonal}"},
    ],
    "aggregations": list(AGGREGATIONS),
    "forecast_methods": list(FORECAST_METHODS),
    "demo_scenarios": list(DEMO_SCENARIOS),
    "filter_operators": list(FILTER_OPS),
    "sibling_modules": {"stats_engine": _stats_engine is not None,
                        "forecasting": _forecasting is not None},
}

_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<title>منصة تحليل البيانات</title></head><body>
<h1>منصة تحليل البيانات</h1>
<p>لوحة التحكم غير موجودة على القرص؛ واجهة API تعمل على <code>/api/health</code>.</p>
</body></html>"""


def _web_index_path() -> Path:
    here = Path(__file__).resolve()
    candidates = [here.parent.parent / "web" / "index.html",
                  here.parent / "web" / "index.html",
                  Path.cwd() / "web" / "index.html"]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
def make_handler(store: DatasetStore):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"MegaDataAnalysis/{VERSION}"
        protocol_version = "HTTP/1.1"

        # -- plumbing -------------------------------------------------------
        def log_message(self, fmt: str, *args: Any) -> None:  # quieter logs
            if os.environ.get("MEGA_DEBUG"):
                super().log_message(fmt, *args)

        def _send(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods",
                             "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(payload)

        def _send_json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False,
                                          default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _ok(self, data: Any, status: int = 200) -> None:
            self._send_json(status, {"ok": True, "data": data})

        def _fail(self, exc: ApiError) -> None:
            self._send_json(exc.status, {"ok": False, "error": {
                "code": exc.code, "message": exc.message}})

        def _read_body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise ApiError("request body too large", status=413,
                               code="body_too_large")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            content_type = (self.headers.get("Content-Type") or "").lower()
            if "text/csv" in content_type:
                return {"name": "upload", "format": "csv",
                        "content": raw.decode("utf-8-sig", errors="replace")}
            try:
                parsed = json.loads(raw.decode("utf-8-sig"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ApiError(f"invalid JSON body: {exc}",
                               code="invalid_json") from exc
            if isinstance(parsed, list):       # bare array of rows
                return {"rows": parsed}
            if not isinstance(parsed, dict):
                raise ApiError("request body must be a JSON object",
                               code="invalid_body")
            return parsed

        # -- routing --------------------------------------------------------
        def do_OPTIONS(self) -> None:
            self._send(204, b"", "text/plain")

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        def do_HEAD(self) -> None:
            self._dispatch("GET")

        def _dispatch(self, method: str) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path).rstrip("/") or "/"
            query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
            try:
                if method == "GET" and path in ("/", "/index.html"):
                    return self._serve_dashboard()
                if method == "GET" and path == "/api/health":
                    return self._ok({"status": "ok", "version": VERSION,
                                     "datasets": len(store),
                                     "scenarios": list(DEMO_SCENARIOS)})
                if method == "GET" and path == "/api/docs":
                    return self._ok(API_DOCS)
                if method == "GET" and path == "/api/datasets":
                    return self._ok({"datasets": store.list()})
                if method == "GET" and path == "/api/demo":
                    return self._demo(query)
                match = re.match(r"^/api/datasets/([^/]+)$", path)
                if match and method == "GET":
                    record = store.get(match.group(1))
                    limit = max(0, min(int(query.get("limit") or 20), 1000))
                    data = DatasetStore._public(record)
                    data["preview"] = record["rows"][:limit]
                    return self._ok(data)
                if match and method == "DELETE":
                    return self._ok(store.delete(match.group(1)))
                if method == "POST" and path == "/api/datasets":
                    name, rows = parse_dataset_body(self._read_body())
                    return self._ok(store.add(name, rows), status=201)
                if method == "POST" and path == "/api/demo":
                    return self._demo(self._read_body(), status=201)
                if method == "POST" and path in (
                        "/api/profile", "/api/analyze",
                        "/api/query", "/api/forecast"):
                    body = self._read_body()
                    dataset_id, rows = resolve_rows(store, body)
                    if path == "/api/profile":
                        data: Any = profile_dataset(rows)
                    elif path == "/api/analyze":
                        data = analyze_dataset(rows, body)
                    elif path == "/api/query":
                        data = query_dataset(rows, body)
                    else:
                        data = forecast_dataset(rows, body)
                    if dataset_id:
                        data = {"dataset_id": dataset_id, **data}
                    return self._ok(data)
                raise ApiError(f"no route for {method} {path}", status=404,
                               code="not_found")
            except ApiError as exc:
                self._fail(exc)
            except (ValueError, TypeError) as exc:
                self._fail(ApiError(str(exc), code="invalid_input"))
            except BrokenPipeError:
                pass
            except Exception as exc:  # never leak a stack trace to clients
                self._fail(ApiError(f"internal error: {exc}", status=500,
                                    code="internal_error"))

        def _demo(self, params: dict, status: int = 200) -> None:
            scenario = str(params.get("scenario") or "sales")
            rows = generate_demo(scenario, int(params.get("rows") or 120),
                                 int(params.get("seed") or 42))
            name = str(params.get("name") or f"demo-{scenario}")
            record = store.add(name, rows, source=f"demo:{scenario}")
            record["preview"] = rows[:10]
            record["scenario"] = scenario
            self._ok(record, status=status)

        def _serve_dashboard(self) -> None:
            index = _web_index_path()
            if index.is_file():
                payload = index.read_bytes()
            else:
                payload = _FALLBACK_HTML.encode("utf-8")
            self._send(200, payload, "text/html; charset=utf-8")

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8765,
                  store: Optional[DatasetStore] = None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(store or STORE))
    server.daemon_threads = True
    return server


def serve(host: str = "127.0.0.1", port: int = 8765) -> int:
    server = create_server(host, port)
    bound_host, bound_port = server.server_address[:2]
    print(f"Mega Data Analysis Platform {VERSION}")
    print(f"Dashboard : http://{bound_host}:{bound_port}/")
    print(f"API docs  : http://{bound_host}:{bound_port}/api/docs")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        server.server_close()
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_file(path: str) -> list[dict]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ApiError(f"file not found: {path}", status=404, code="file_not_found")
    text = file_path.read_text(encoding="utf-8-sig")
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return parse_json_text(text)
    if suffix in (".csv", ".tsv", ".txt"):
        return parse_csv_text(text)
    stripped = text.lstrip()
    return parse_json_text(text) if stripped.startswith(("[", "{")) \
        else parse_csv_text(text)


def format_table(rows: Sequence[dict], max_rows: int = 50) -> str:
    if not rows:
        return "(no rows)"
    cols = columns_of(rows)
    shown = rows[:max_rows]
    widths = {c: max(len(str(c)), *(len(_cell(r.get(c))) for r in shown))
              for c in cols}
    header = " | ".join(str(c).ljust(widths[c]) for c in cols)
    divider = "-+-".join("-" * widths[c] for c in cols)
    lines = [header, divider]
    for row in shown:
        lines.append(" | ".join(_cell(row.get(c)).ljust(widths[c]) for c in cols))
    if len(rows) > max_rows:
        lines.append(f"... ({len(rows) - max_rows} more rows)")
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def emit(data: Any, fmt: str = "json", table_rows: Optional[list] = None) -> None:
    if fmt == "table" and table_rows is not None:
        print(format_table(table_rows))
    elif fmt == "csv" and table_rows is not None:
        sys.stdout.write(rows_to_csv(table_rows))
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="server_cli",
        description="Mega Data Analysis Platform: HTTP JSON API + CLI "
                    "(pure standard library).")
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="run the HTTP API + dashboard server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)

    p = sub.add_parser("demo", help="generate a synthetic demo dataset")
    p.add_argument("--scenario", choices=DEMO_SCENARIOS, default="sales")
    p.add_argument("--rows", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=("json", "csv", "table"), default=None,
                   help="default: json, or inferred from --output extension")
    p.add_argument("--output", help="write to this file instead of stdout")

    p = sub.add_parser("profile", help="profile a CSV/JSON file")
    p.add_argument("file")
    p.add_argument("--format", choices=("json", "table"), default="json")

    p = sub.add_parser("analyze", help="profile + group-by/histogram/insights")
    p.add_argument("file")
    p.add_argument("--group-by")
    p.add_argument("--metric")
    p.add_argument("--agg", choices=AGGREGATIONS, default="mean")
    p.add_argument("--histogram")
    p.add_argument("--bins", type=int, default=10)
    p.add_argument("--format", choices=("json", "table"), default="json")

    p = sub.add_parser("query", help="filter/select/sort/aggregate rows")
    p.add_argument("file")
    p.add_argument("--where", action="append", default=[],
                   help="filter clause, e.g. \"revenue>1000\" (repeatable)")
    p.add_argument("--select", help="comma-separated columns to keep")
    p.add_argument("--sort-by")
    p.add_argument("--desc", action="store_true")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--group-by")
    p.add_argument("--metric")
    p.add_argument("--agg", choices=AGGREGATIONS, default="count")
    p.add_argument("--format", choices=("json", "table", "csv"), default="json")

    p = sub.add_parser("forecast", help="forecast a numeric column")
    p.add_argument("file")
    p.add_argument("--column", required=True)
    p.add_argument("--periods", type=int, default=12)
    p.add_argument("--method", choices=FORECAST_METHODS, default="linear")
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--season", type=int, default=7)
    p.add_argument("--date-column")
    p.add_argument("--format", choices=("json", "table"), default="json")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "serve":
            return serve(args.host, args.port)
        if args.command == "demo":
            rows = generate_demo(args.scenario, args.rows, args.seed)
            fmt = args.format or (
                "csv" if args.output and args.output.lower().endswith(".csv")
                else "json")
            if args.output:
                text = rows_to_csv(rows) if fmt == "csv" else json.dumps(
                    rows, ensure_ascii=False, indent=2)
                Path(args.output).write_text(text, encoding="utf-8")
                print(f"wrote {len(rows)} rows to {args.output}")
            else:
                emit({"scenario": args.scenario, "rows": rows},
                     fmt, table_rows=rows)
            return 0
        rows = load_file(args.file)
        if args.command == "profile":
            profile = profile_dataset(rows)
            emit(profile, args.format, table_rows=[
                {"column": c["name"], "type": c["type"], "count": c["count"],
                 "missing": c["missing"], "unique": c["unique"],
                 "mean": c.get("stats", {}).get("mean"),
                 "min": c.get("stats", {}).get("min"),
                 "max": c.get("stats", {}).get("max")}
                for c in profile["column_profiles"]])
        elif args.command == "analyze":
            result = analyze_dataset(rows, {
                "group_by": args.group_by, "metric": args.metric,
                "agg": args.agg, "histogram": args.histogram,
                "bins": args.bins})
            emit(result, args.format,
                 table_rows=result.get("group_by", {}).get("groups"))
        elif args.command == "query":
            result = query_dataset(rows, {
                "filters": [parse_where_clause(w) for w in args.where],
                "select": args.select, "sort_by": args.sort_by,
                "descending": args.desc, "limit": args.limit,
                "offset": args.offset, "group_by": args.group_by,
                "metric": args.metric, "agg": args.agg})
            emit(result, args.format, table_rows=result["rows"])
        elif args.command == "forecast":
            result = forecast_dataset(rows, {
                "column": args.column, "periods": args.periods,
                "method": args.method, "window": args.window,
                "alpha": args.alpha, "season": args.season,
                "date_column": args.date_column})
            emit(result, args.format, table_rows=result["forecast"])
        return 0
    except ApiError as exc:
        print(json.dumps({"ok": False, "error": {"code": exc.code,
                                                 "message": exc.message}},
                         ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
