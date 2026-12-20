"""Tabular data engine: Series, DataFrame, ingestion, transforms.

Pure standard library. Column-oriented storage, explicit missing-value
semantics, deterministic ordering everywhere.
"""
import csv
import io
import json
import math
import random
import re
import statistics
from collections import Counter, OrderedDict, defaultdict
from datetime import date, datetime
from functools import cmp_to_key

__all__ = [
    "Series", "DataFrame", "GroupBy", "Rolling",
    "read_csv", "read_json", "concat", "merge",
    "infer_dtype", "coerce_value", "is_missing", "MISSING_TOKENS",
]

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "nil", "-", "--"}
_BOOL_TRUE = {"true", "t", "yes", "y", "1"}
_BOOL_FALSE = {"false", "f", "no", "n", "0"}
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?$")
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%m/%d/%Y", "%Y-%m-%dT%H:%M:%S",
                 "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f")


def is_missing(value):
    """True for None, NaN, and recognised missing string tokens."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in MISSING_TOKENS:
        return True
    return False


def _parse_date(text):
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if "%H" in fmt:
            return parsed
        return parsed.date()
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def coerce_value(value, dtype=None):
    """Coerce one raw value. With dtype=None, infer the tightest type.

    Missing tokens become None. Inference order: bool, int, float,
    date/datetime, string. Strings are stripped.
    """
    if is_missing(value):
        return None
    if dtype is not None:
        return _coerce_typed(value, dtype)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, date, datetime)):
        return value
    if isinstance(value, str):
        text = value.strip()
        low = text.lower()
        if low in ("true", "false"):
            return low == "true"
        if _INT_RE.match(text):
            try:
                return int(text)
            except ValueError:
                pass
        if _FLOAT_RE.match(text) and ("." in text or "e" in low):
            try:
                return float(text)
            except ValueError:
                pass
        parsed = _parse_date(text)
        if parsed is not None:
            return parsed
        return text
    return value


def _coerce_typed(value, dtype):
    if is_missing(value):
        return None
    if dtype in ("int", int):
        if isinstance(value, bool):
            return int(value)
        return int(float(value)) if isinstance(value, str) and "." in value else int(value)
    if dtype in ("float", float):
        return float(value)
    if dtype in ("bool", bool):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        low = str(value).strip().lower()
        if low in _BOOL_TRUE:
            return True
        if low in _BOOL_FALSE:
            return False
        raise ValueError("cannot coerce %r to bool" % (value,))
    if dtype in ("str", "string", str):
        if isinstance(value, (date, datetime)):
            return value.isoformat()
        return str(value)
    if dtype in ("date", date):
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        parsed = _parse_date(str(value).strip())
        if parsed is None:
            raise ValueError("cannot coerce %r to date" % (value,))
        return parsed.date() if isinstance(parsed, datetime) else parsed
    if dtype in ("datetime", datetime):
        if isinstance(value, datetime):
            return value
        if isinstance(value, date):
            return datetime(value.year, value.month, value.day)
        parsed = _parse_date(str(value).strip())
        if parsed is None:
            raise ValueError("cannot coerce %r to datetime" % (value,))
        return parsed if isinstance(parsed, datetime) else datetime(parsed.year, parsed.month, parsed.day)
    raise ValueError("unknown dtype %r" % (dtype,))


def infer_dtype(values):
    """Infer a column dtype name from non-missing values.

    Returns one of: empty, bool, int, float, date, datetime, string, mixed.
    Int+float promotes to float; date+datetime promotes to datetime.
    """
    kinds = set()
    for value in values:
        if is_missing(value):
            continue
        if isinstance(value, bool):
            kinds.add("bool")
        elif isinstance(value, int):
            kinds.add("int")
        elif isinstance(value, float):
            kinds.add("float")
        elif isinstance(value, datetime):
            kinds.add("datetime")
        elif isinstance(value, date):
            kinds.add("date")
        elif isinstance(value, str):
            kinds.add("string")
        else:
            kinds.add("mixed")
    if not kinds:
        return "empty"
    if kinds == {"int", "float"}:
        return "float"
    if kinds == {"date", "datetime"}:
        return "datetime"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "mixed"


def _clean(values):
    return [v for v in values if not is_missing(v)]


def _numeric(values):
    out = []
    for v in values:
        if is_missing(v) or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out.append(v)
    return out


def _agg(values, func):
    """Aggregate a value list by name or callable, skipping missing."""
    if callable(func):
        return func(_clean(values))
    vals = _clean(values)
    if func == "count":
        return len(vals)
    if func == "nunique":
        return len(set(vals))
    if func == "first":
        return vals[0] if vals else None
    if func == "last":
        return vals[-1] if vals else None
    if func == "min":
        return min(vals) if vals else None
    if func == "max":
        return max(vals) if vals else None
    if func == "mode":
        if not vals:
            return None
        return Counter(vals).most_common(1)[0][0]
    nums = _numeric(values)
    if func == "sum":
        return sum(nums) if nums else 0
    if not nums:
        return None
    if func in ("mean", "avg"):
        return sum(nums) / len(nums)
    if func == "median":
        return statistics.median(nums)
    if func in ("std", "stdev"):
        return statistics.pstdev(nums) if len(nums) > 1 else 0.0
    if func in ("var", "variance"):
        return statistics.pvariance(nums) if len(nums) > 1 else 0.0
    if func == "prod":
        result = 1
        for n in nums:
            result *= n
        return result
    raise ValueError("unknown aggregation %r" % (func,))


AGGREGATIONS = ("sum", "mean", "avg", "count", "min", "max", "median",
                "std", "var", "nunique", "first", "last", "mode", "prod")


def _compare(a, b):
    """Total order helper: missing sorts last, mixed types by repr."""
    am, bm = is_missing(a), is_missing(b)
    if am and bm:
        return 0
    if am:
        return 1
    if bm:
        return -1
    try:
        return (a > b) - (a < b)
    except TypeError:
        ra, rb = repr(a), repr(b)
        return (ra > rb) - (ra < rb)


class Series:
    """One named column: ordered values with missing-aware operations."""

    def __init__(self, data=None, name=None):
        self.name = name
        self._data = list(data) if data is not None else []

    # -- container protocol -------------------------------------------------
    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __contains__(self, value):
        return value in self._data

    def __repr__(self):
        shown = self._data[:10]
        suffix = ", ..." if len(self._data) > 10 else ""
        return "Series(name=%r, dtype=%s, data=%r%s)" % (
            self.name, self.dtype, shown, suffix)

    def __getitem__(self, key):
        if isinstance(key, Series):
            key = key.to_list()
        if isinstance(key, slice):
            return Series(self._data[key], name=self.name)
        if isinstance(key, (list, tuple)):
            if key and all(isinstance(k, bool) for k in key):
                if len(key) != len(self._data):
                    raise ValueError("boolean mask length mismatch")
                return Series([v for v, keep in zip(self._data, key) if keep],
                              name=self.name)
            return Series([self._data[k] for k in key], name=self.name)
        return self._data[key]

    def __setitem__(self, index, value):
        self._data[index] = value

    def __eq__(self, other):
        if isinstance(other, Series):
            return Series([a == b for a, b in zip(self._data, other._data)],
                          name=self.name)
        return Series([a == other for a in self._data], name=self.name)

    def __ne__(self, other):
        if isinstance(other, Series):
            return Series([a != b for a, b in zip(self._data, other._data)],
                          name=self.name)
        return Series([a != other for a in self._data], name=self.name)

    __hash__ = None

    def _compare_op(self, other, op):
        if isinstance(other, Series):
            if len(other) != len(self):
                raise ValueError("length mismatch")
            pairs = zip(self._data, other._data)
        else:
            pairs = ((v, other) for v in self._data)
        out = []
        for a, b in pairs:
            if is_missing(a) or is_missing(b):
                out.append(False)
            else:
                out.append(op(a, b))
        return Series(out, name=self.name)

    def __lt__(self, other):
        return self._compare_op(other, lambda a, b: a < b)

    def __le__(self, other):
        return self._compare_op(other, lambda a, b: a <= b)

    def __gt__(self, other):
        return self._compare_op(other, lambda a, b: a > b)

    def __ge__(self, other):
        return self._compare_op(other, lambda a, b: a >= b)

    def _arith(self, other, op):
        if isinstance(other, Series):
            if len(other) != len(self):
                raise ValueError("length mismatch")
            pairs = list(zip(self._data, other._data))
        else:
            pairs = [(v, other) for v in self._data]
        out = []
        for a, b in pairs:
            if is_missing(a) or is_missing(b):
                out.append(None)
                continue
            try:
                out.append(op(a, b))
            except (ZeroDivisionError, TypeError, ValueError):
                out.append(None)
        return Series(out, name=self.name)

    def __add__(self, other):
        return self._arith(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._arith(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return Series(self._data, name=self.name)._arith(other, lambda a, b: b - a) \
            if not isinstance(other, Series) else other.__sub__(self)

    def __mul__(self, other):
        return self._arith(other, lambda a, b: a * b)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._arith(other, lambda a, b: a / b)

    def __floordiv__(self, other):
        return self._arith(other, lambda a, b: a // b)

    def __mod__(self, other):
        return self._arith(other, lambda a, b: a % b)

    def __pow__(self, other):
        return self._arith(other, lambda a, b: a ** b)

    def __neg__(self):
        return Series([None if is_missing(v) else -v for v in self._data],
                      name=self.name)

    def __abs__(self):
        return Series([None if is_missing(v) else abs(v) for v in self._data],
                      name=self.name)

    def __and__(self, other):
        if isinstance(other, Series):
            return Series([bool(a) and bool(b)
                           for a, b in zip(self._data, other._data)], name=self.name)
        return Series([bool(a) and bool(other) for a in self._data], name=self.name)

    def __or__(self, other):
        if isinstance(other, Series):
            return Series([bool(a) or bool(b)
                           for a, b in zip(self._data, other._data)], name=self.name)
        return Series([bool(a) or bool(other) for a in self._data], name=self.name)

    def __invert__(self):
        return Series([not bool(v) for v in self._data], name=self.name)

    # -- basics -------------------------------------------------------------
    @property
    def dtype(self):
        return infer_dtype(self._data)

    @property
    def shape(self):
        return (len(self._data),)

    def to_list(self):
        return list(self._data)

    def copy(self):
        return Series(list(self._data), name=self.name)

    def head(self, n=5):
        return Series(self._data[:n], name=self.name)

    def tail(self, n=5):
        return Series(self._data[-n:] if n else [], name=self.name)

    def rename(self, name):
        return Series(list(self._data), name=name)

    def append(self, value):
        return Series(self._data + [value], name=self.name)

    def apply(self, func):
        return Series([None if is_missing(v) else func(v) for v in self._data],
                      name=self.name)

    def map(self, mapping, default=None):
        if callable(mapping):
            return self.apply(mapping)
        return Series([mapping.get(v, default) if not is_missing(v) else None
                       for v in self._data], name=self.name)

    def astype(self, dtype):
        return Series([_coerce_typed(v, dtype) for v in self._data], name=self.name)

    def coerce(self):
        """Infer and coerce every value (strings become typed values)."""
        return Series([coerce_value(v) for v in self._data], name=self.name)

    # -- missing data -------------------------------------------------------
    def isna(self):
        return Series([is_missing(v) for v in self._data], name=self.name)

    def notna(self):
        return Series([not is_missing(v) for v in self._data], name=self.name)

    def null_count(self):
        return sum(1 for v in self._data if is_missing(v))

    def count(self):
        return len(_clean(self._data))

    def fillna(self, value=None, method=None):
        if method == "ffill":
            out, last = [], None
            for v in self._data:
                if is_missing(v):
                    out.append(last)
                else:
                    last = v
                    out.append(v)
            return Series(out, name=self.name)
        if method == "bfill":
            out = [None] * len(self._data)
            nxt = None
            for i in range(len(self._data) - 1, -1, -1):
                if is_missing(self._data[i]):
                    out[i] = nxt
                else:
                    nxt = self._data[i]
                    out[i] = self._data[i]
            return Series(out, name=self.name)
        if method in ("mean", "median", "mode"):
            fill = _agg(self._data, method)
            return self.fillna(fill)
        return Series([value if is_missing(v) else v for v in self._data],
                      name=self.name)

    def dropna(self):
        return Series(_clean(self._data), name=self.name)

    # -- statistics ---------------------------------------------------------
    def sum(self):
        return _agg(self._data, "sum")

    def mean(self):
        return _agg(self._data, "mean")

    def median(self):
        return _agg(self._data, "median")

    def mode(self):
        return _agg(self._data, "mode")

    def min(self):
        return _agg(self._data, "min")

    def max(self):
        return _agg(self._data, "max")

    def std(self):
        return _agg(self._data, "std")

    def var(self):
        return _agg(self._data, "var")

    def prod(self):
        return _agg(self._data, "prod")

    def nunique(self):
        return len(set(_clean(self._data)))

    def unique(self):
        seen, out = set(), []
        for v in self._data:
            if is_missing(v) or v in seen:
                continue
            seen.add(v)
            out.append(v)
        return out

    def value_counts(self, normalize=False):
        counts = Counter(_clean(self._data))
        total = sum(counts.values()) or 1
        items = sorted(counts.items(), key=lambda kv: (-kv[1], repr(kv[0])))
        if normalize:
            items = [(k, c / total) for k, c in items]
        return OrderedDict(items)

    def quantile(self, q):
        if not 0 <= q <= 1:
            raise ValueError("q must be within [0, 1]")
        nums = sorted(_numeric(self._data))
        if not nums:
            return None
        if len(nums) == 1:
            return nums[0]
        pos = q * (len(nums) - 1)
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        if lo == hi:
            return nums[lo]
        return nums[lo] + (nums[hi] - nums[lo]) * (pos - lo)

    def describe(self):
        nums = _numeric(self._data)
        return {
            "count": len(nums), "nulls": self.null_count(),
            "mean": self.mean(), "std": self.std(),
            "min": min(nums) if nums else None,
            "25%": self.quantile(0.25), "50%": self.quantile(0.5),
            "75%": self.quantile(0.75),
            "max": max(nums) if nums else None,
        }

    def clip(self, lower=None, upper=None):
        out = []
        for v in self._data:
            if is_missing(v):
                out.append(None)
                continue
            if lower is not None and v < lower:
                v = lower
            if upper is not None and v > upper:
                v = upper
            out.append(v)
        return Series(out, name=self.name)

    def round(self, ndigits=0):
        return Series([None if is_missing(v) else round(v, ndigits)
                       for v in self._data], name=self.name)

    def isin(self, values):
        allowed = set(values)
        return Series([v in allowed for v in self._data], name=self.name)

    def between(self, low, high, inclusive=True):
        out = []
        for v in self._data:
            if is_missing(v):
                out.append(False)
            elif inclusive:
                out.append(low <= v <= high)
            else:
                out.append(low < v < high)
        return Series(out, name=self.name)

    def str_contains(self, pattern, regex=False):
        out = []
        for v in self._data:
            if is_missing(v):
                out.append(False)
            elif regex:
                out.append(bool(re.search(pattern, str(v))))
            else:
                out.append(pattern in str(v))
        return Series(out, name=self.name)

    # -- ordering / window --------------------------------------------------
    def sort_values(self, ascending=True):
        ordered = sorted(self._data, key=cmp_to_key(_compare))
        if not ascending:
            present = [v for v in ordered if not is_missing(v)]
            missing = [v for v in ordered if is_missing(v)]
            ordered = list(reversed(present)) + missing
        return Series(ordered, name=self.name)

    def argsort(self, ascending=True):
        idx = sorted(range(len(self._data)),
                     key=cmp_to_key(lambda i, j: _compare(self._data[i], self._data[j])))
        if not ascending:
            present = [i for i in idx if not is_missing(self._data[i])]
            missing = [i for i in idx if is_missing(self._data[i])]
            idx = list(reversed(present)) + missing
        return idx

    def rank(self, method="average", ascending=True):
        """Ranks starting at 1; missing stays None.

        Methods: average, min, max, first, dense.
        """
        if method not in ("average", "min", "max", "first", "dense"):
            raise ValueError("unknown rank method %r" % (method,))
        present = [(v, i) for i, v in enumerate(self._data) if not is_missing(v)]
        present.sort(key=cmp_to_key(lambda a, b: _compare(a[0], b[0])))
        if not ascending:
            present.reverse()
        ranks = [None] * len(self._data)
        dense_rank = 0
        i = 0
        while i < len(present):
            j = i
            while j + 1 < len(present) and present[j + 1][0] == present[i][0]:
                j += 1
            dense_rank += 1
            for k in range(i, j + 1):
                if method == "average":
                    ranks[present[k][1]] = (i + 1 + j + 1) / 2
                elif method == "min":
                    ranks[present[k][1]] = i + 1
                elif method == "max":
                    ranks[present[k][1]] = j + 1
                elif method == "dense":
                    ranks[present[k][1]] = dense_rank
                else:  # first: order of appearance within ties
                    ranks[present[k][1]] = k + 1
            i = j + 1
        return Series(ranks, name=self.name)

    def shift(self, periods=1, fill=None):
        """Lag (positive periods) or lead (negative periods)."""
        n = len(self._data)
        out = [fill] * n
        for i in range(n):
            src = i - periods
            if 0 <= src < n:
                out[i] = self._data[src]
        return Series(out, name=self.name)

    def lag(self, periods=1):
        return self.shift(abs(periods))

    def lead(self, periods=1):
        return self.shift(-abs(periods))

    def diff(self, periods=1):
        shifted = self.shift(periods)._data
        out = []
        for a, b in zip(self._data, shifted):
            out.append(None if is_missing(a) or is_missing(b) else a - b)
        return Series(out, name=self.name)

    def pct_change(self, periods=1):
        shifted = self.shift(periods)._data
        out = []
        for a, b in zip(self._data, shifted):
            if is_missing(a) or is_missing(b) or b == 0:
                out.append(None)
            else:
                out.append((a - b) / b)
        return Series(out, name=self.name)

    def _cumulative(self, func, start):
        out, acc = [], start
        started = False
        for v in self._data:
            if is_missing(v):
                out.append(acc if started else None)
                continue
            acc = func(acc, v) if started else v
            started = True
            out.append(acc)
        return Series(out, name=self.name)

    def cumsum(self):
        return self._cumulative(lambda a, b: a + b, 0)

    def cumprod(self):
        return self._cumulative(lambda a, b: a * b, 1)

    def cummax(self):
        return self._cumulative(lambda a, b: a if _compare(a, b) >= 0 else b, None)

    def cummin(self):
        return self._cumulative(lambda a, b: a if _compare(a, b) <= 0 else b, None)

    def rolling(self, window, min_periods=None):
        return Rolling(self, window, min_periods)

    def expanding(self):
        return Rolling(self, None)

    def duplicated(self, keep="first"):
        seen, out = set(), []
        iterable = range(len(self._data)) if keep == "first" else \
            range(len(self._data) - 1, -1, -1)
        flags = [False] * len(self._data)
        for i in iterable:
            v = self._data[i]
            if is_missing(v):
                continue
            if v in seen:
                flags[i] = True
            seen.add(v)
        return Series(flags, name=self.name)


class Rolling:
    """Rolling / expanding window over a Series."""

    def __init__(self, series, window, min_periods=None):
        if window is not None and window < 1:
            raise ValueError("window must be >= 1")
        self._series = series
        self._window = window
        self._min = min_periods if min_periods is not None else (
            window if window is not None else 1)

    def _windows(self):
        data = self._series._data
        for i in range(len(data)):
            start = 0 if self._window is None else max(0, i - self._window + 1)
            yield data[start:i + 1]

    def _apply(self, func):
        out = []
        for chunk in self._windows():
            if len(_clean(chunk)) < self._min:
                out.append(None)
            else:
                out.append(_agg(chunk, func))
        return Series(out, name=self._series.name)

    def mean(self):
        return self._apply("mean")

    def sum(self):
        return self._apply("sum")

    def min(self):
        return self._apply("min")

    def max(self):
        return self._apply("max")

    def std(self):
        return self._apply("std")

    def median(self):
        return self._apply("median")

    def count(self):
        return Series([len(_clean(c)) for c in self._windows()],
                      name=self._series.name)

    def apply(self, func):
        out = []
        for chunk in self._windows():
            clean = _clean(chunk)
            out.append(func(clean) if len(clean) >= self._min else None)
        return Series(out, name=self._series.name)


class DataFrame:
    """Column-oriented table. Columns keep insertion order; every column
    has the same length. Rows are views materialised on demand."""

    def __init__(self, data=None, columns=None):
        self._cols = OrderedDict()
        if data is None:
            rows = []
            cols = list(columns or [])
            for col in cols:
                self._cols[col] = []
            return
        if isinstance(data, DataFrame):
            for col in data.columns:
                self._cols[col] = list(data._cols[col])
            if columns:
                self._cols = OrderedDict(
                    (c, self._cols.get(c, [None] * len(data))) for c in columns)
            return
        if isinstance(data, dict):
            cols = list(columns) if columns else list(data.keys())
            lengths = {len(v) for v in data.values()
                       if isinstance(v, (list, tuple, Series))}
            if len(lengths) > 1:
                raise ValueError("columns have unequal lengths")
            n = lengths.pop() if lengths else 0
            for col in cols:
                value = data.get(col)
                if value is None:
                    self._cols[col] = [None] * n
                elif isinstance(value, Series):
                    self._cols[col] = value.to_list()
                elif isinstance(value, (list, tuple)):
                    self._cols[col] = list(value)
                else:
                    self._cols[col] = [value] * n
            return
        if isinstance(data, (list, tuple)):
            rows = list(data)
            if rows and all(isinstance(r, dict) for r in rows):
                cols = list(columns) if columns else []
                if not cols:
                    for row in rows:
                        for key in row:
                            if key not in cols:
                                cols.append(key)
                for col in cols:
                    self._cols[col] = [row.get(col) for row in rows]
                return
            cols = list(columns) if columns else (
                ["col_%d" % i for i in range(len(rows[0]))] if rows else [])
            for j, col in enumerate(cols):
                self._cols[col] = [row[j] if j < len(row) else None for row in rows]
            return
        raise TypeError("unsupported data type %r" % type(data).__name__)

    # -- structure ----------------------------------------------------------
    @property
    def columns(self):
        return list(self._cols.keys())

    @property
    def shape(self):
        return (len(self), len(self._cols))

    @property
    def dtypes(self):
        return OrderedDict((c, infer_dtype(v)) for c, v in self._cols.items())

    def __len__(self):
        if not self._cols:
            return 0
        return len(next(iter(self._cols.values())))

    def __contains__(self, column):
        return column in self._cols

    def __iter__(self):
        return iter(self.columns)

    def __repr__(self):
        return "DataFrame(shape=%r, columns=%r)" % (self.shape, self.columns)

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in self._cols:
                raise KeyError(key)
            return Series(list(self._cols[key]), name=key)
        if isinstance(key, Series):
            key = key.to_list()
        if isinstance(key, (list, tuple)):
            if key and all(isinstance(k, bool) for k in key):
                return self.filter(key)
            missing = [c for c in key if c not in self._cols]
            if missing:
                raise KeyError(missing[0])
            return DataFrame(OrderedDict((c, list(self._cols[c])) for c in key))
        if isinstance(key, slice):
            return self.iloc(key)
        raise TypeError("unsupported key %r" % (key,))

    def __setitem__(self, column, value):
        n = len(self)
        if isinstance(value, Series):
            values = value.to_list()
        elif isinstance(value, (list, tuple)):
            values = list(value)
        else:
            values = [value] * n if self._cols else [value]
        if self._cols and len(values) != n:
            raise ValueError("length %d does not match frame length %d"
                             % (len(values), n))
        self._cols[column] = values

    def __delitem__(self, column):
        del self._cols[column]

    def copy(self):
        return DataFrame(OrderedDict((c, list(v)) for c, v in self._cols.items()))

    def head(self, n=5):
        return self.iloc(slice(0, n))

    def tail(self, n=5):
        return self.iloc(slice(max(0, len(self) - n), len(self))) if n else self.iloc(slice(0, 0))

    def iloc(self, key):
        n = len(self)
        if isinstance(key, slice):
            idx = list(range(n))[key]
        elif isinstance(key, (list, tuple)):
            idx = [k if k >= 0 else n + k for k in key]
        elif isinstance(key, int):
            return self.row(key)
        else:
            raise TypeError("unsupported iloc key")
        return DataFrame(OrderedDict(
            (c, [vals[i] for i in idx]) for c, vals in self._cols.items()))

    def row(self, index):
        n = len(self)
        i = index if index >= 0 else n + index
        if not 0 <= i < n:
            raise IndexError(index)
        return OrderedDict((c, vals[i]) for c, vals in self._cols.items())

    def rows(self):
        for i in range(len(self)):
            yield self.row(i)

    def to_records(self):
        return [dict(r) for r in self.rows()]

    def to_dict(self, orient="list"):
        if orient == "list":
            return OrderedDict((c, list(v)) for c, v in self._cols.items())
        if orient == "records":
            return self.to_records()
        raise ValueError("orient must be 'list' or 'records'")

    def values(self):
        cols = self.columns
        return [[self._cols[c][i] for c in cols] for i in range(len(self))]

    # -- column operations --------------------------------------------------
    def select(self, *columns):
        flat = []
        for c in columns:
            flat.extend(c if isinstance(c, (list, tuple)) else [c])
        return self[flat]

    def drop(self, columns=None, rows=None):
        frame = self.copy()
        if columns:
            cols = [columns] if isinstance(columns, str) else list(columns)
            for col in cols:
                frame._cols.pop(col, None)
        if rows is not None:
            drop_idx = {rows} if isinstance(rows, int) else set(rows)
            keep = [i for i in range(len(frame)) if i not in drop_idx]
            frame = frame.iloc(keep)
        return frame

    def rename(self, mapping):
        return DataFrame(OrderedDict(
            (mapping.get(c, c), list(v)) for c, v in self._cols.items()))

    def assign(self, **new_columns):
        frame = self.copy()
        for col, value in new_columns.items():
            if callable(value):
                value = value(frame)
            frame[col] = value
        return frame

    def astype(self, mapping):
        """mapping: {column: dtype} or a single dtype for all columns."""
        frame = self.copy()
        if isinstance(mapping, dict):
            for col, dtype in mapping.items():
                frame._cols[col] = [_coerce_typed(v, dtype)
                                    for v in frame._cols[col]]
        else:
            for col in frame.columns:
                frame._cols[col] = [_coerce_typed(v, mapping)
                                    for v in frame._cols[col]]
        return frame

    def coerce_types(self, columns=None):
        frame = self.copy()
        for col in (columns or frame.columns):
            frame._cols[col] = [coerce_value(v) for v in frame._cols[col]]
        return frame

    def numeric_columns(self):
        return [c for c in self.columns
                if infer_dtype(self._cols[c]) in ("int", "float")]

    def string_columns(self):
        return [c for c in self.columns if infer_dtype(self._cols[c]) == "string"]

    # -- filtering / sorting ------------------------------------------------
    def filter(self, mask):
        if isinstance(mask, Series):
            mask = mask.to_list()
        mask = list(mask)
        if len(mask) != len(self):
            raise ValueError("mask length mismatch")
        idx = [i for i, keep in enumerate(mask) if keep]
        return self.iloc(idx)

    def where(self, column, op, value):
        ops = {"==": lambda a: a == value, "!=": lambda a: a != value,
               "<": lambda a: a < value, "<=": lambda a: a <= value,
               ">": lambda a: a > value, ">=": lambda a: a >= value,
               "in": lambda a: a in value, "not_in": lambda a: a not in value,
               "contains": lambda a: value in str(a),
               "isna": lambda a: is_missing(a),
               "notna": lambda a: not is_missing(a)}
        if op not in ops:
            raise ValueError("unknown operator %r" % (op,))
        fn = ops[op]
        mask = []
        for v in self._cols[column]:
            if is_missing(v) and op not in ("isna", "notna", "!="):
                mask.append(False)
            else:
                try:
                    mask.append(bool(fn(v)))
                except TypeError:
                    mask.append(False)
        return self.filter(mask)

    def query(self, func):
        """Keep rows where func(row_dict) is truthy."""
        return self.filter([bool(func(r)) for r in self.rows()])

    def sort_values(self, by, ascending=True, na_last=True):
        cols = [by] if isinstance(by, str) else list(by)
        if isinstance(ascending, bool):
            directions = [ascending] * len(cols)
        else:
            directions = list(ascending)
        for col in cols:
            if col not in self._cols:
                raise KeyError(col)

        def cmp_rows(i, j):
            for col, asc in zip(cols, directions):
                a, b = self._cols[col][i], self._cols[col][j]
                if is_missing(a) or is_missing(b):
                    if is_missing(a) and is_missing(b):
                        continue
                    if na_last:
                        return 1 if is_missing(a) else -1
                    return -1 if is_missing(a) else 1
                result = _compare(a, b)
                if result:
                    return result if asc else -result
            return 0

        idx = sorted(range(len(self)), key=cmp_to_key(cmp_rows))
        return self.iloc(idx)

    def sort_columns(self):
        return self[sorted(self.columns)]

    # -- missing data -------------------------------------------------------
    def null_counts(self):
        return OrderedDict((c, sum(1 for v in vals if is_missing(v)))
                           for c, vals in self._cols.items())

    def dropna(self, subset=None, how="any", thresh=None):
        cols = subset or self.columns
        if isinstance(cols, str):
            cols = [cols]
        mask = []
        for i in range(len(self)):
            present = sum(1 for c in cols if not is_missing(self._cols[c][i]))
            if thresh is not None:
                mask.append(present >= thresh)
            elif how == "all":
                mask.append(present > 0)
            else:
                mask.append(present == len(cols))
        return self.filter(mask)

    def fillna(self, value=None, method=None, columns=None):
        frame = self.copy()
        cols = columns or frame.columns
        if isinstance(cols, str):
            cols = [cols]
        for col in cols:
            fill = value.get(col) if isinstance(value, dict) else value
            if isinstance(value, dict) and col not in value and method is None:
                continue
            frame._cols[col] = Series(frame._cols[col]).fillna(fill, method).to_list()
        return frame

    # -- duplicates / sampling ----------------------------------------------
    def duplicated(self, subset=None, keep="first"):
        cols = subset or self.columns
        if isinstance(cols, str):
            cols = [cols]
        keys = [tuple(self._cols[c][i] for c in cols) for i in range(len(self))]
        seen, flags = set(), [False] * len(self)
        order = range(len(self)) if keep == "first" else range(len(self) - 1, -1, -1)
        for i in order:
            if keys[i] in seen:
                flags[i] = True
            seen.add(keys[i])
        return flags

    def drop_duplicates(self, subset=None, keep="first"):
        flags = self.duplicated(subset, keep)
        return self.filter([not f for f in flags])

    def sample(self, n=None, frac=None, seed=None):
        total = len(self)
        if frac is not None:
            n = int(round(total * frac))
        if n is None:
            n = 1
        n = min(n, total)
        rng = random.Random(seed)
        return self.iloc(sorted(rng.sample(range(total), n))) if n else self.iloc([])

    def shuffle(self, seed=None):
        idx = list(range(len(self)))
        random.Random(seed).shuffle(idx)
        return self.iloc(idx)

    # -- aggregation --------------------------------------------------------
    def describe(self):
        return OrderedDict((c, Series(self._cols[c]).describe())
                           for c in self.numeric_columns())

    def agg(self, mapping):
        """{column: func} or {column: [funcs]} -> flat dict."""
        out = OrderedDict()
        for col, funcs in mapping.items():
            if isinstance(funcs, (list, tuple)):
                for func in funcs:
                    label = func if isinstance(func, str) else getattr(func, "__name__", "func")
                    out["%s_%s" % (col, label)] = _agg(self._cols[col], func)
            else:
                label = funcs if isinstance(funcs, str) else getattr(funcs, "__name__", "func")
                out["%s_%s" % (col, label)] = _agg(self._cols[col], funcs)
        return out

    def groupby(self, by):
        return GroupBy(self, by)

    def value_counts(self, column, normalize=False):
        return Series(self._cols[column]).value_counts(normalize)

    def nunique(self):
        return OrderedDict((c, len(set(_clean(v))))
                           for c, v in self._cols.items())

    def apply(self, func, axis=0):
        """axis=0: func(Series) per column; axis=1: func(row) per row."""
        if axis == 1:
            return [func(r) for r in self.rows()]
        return OrderedDict((c, func(Series(list(v), name=c)))
                           for c, v in self._cols.items())

    def map_values(self, func, columns=None):
        frame = self.copy()
        for col in (columns or frame.columns):
            frame._cols[col] = [None if is_missing(v) else func(v)
                                for v in frame._cols[col]]
        return frame

    # -- window columns -----------------------------------------------------
    def with_rank(self, column, method="average", ascending=True, into=None):
        frame = self.copy()
        frame[into or (column + "_rank")] = Series(
            self._cols[column]).rank(method, ascending)
        return frame

    def with_lag(self, column, periods=1, into=None):
        frame = self.copy()
        frame[into or ("%s_lag%d" % (column, periods))] = Series(
            self._cols[column]).shift(periods)
        return frame

    def with_lead(self, column, periods=1, into=None):
        frame = self.copy()
        frame[into or ("%s_lead%d" % (column, periods))] = Series(
            self._cols[column]).shift(-periods)
        return frame

    def with_rolling(self, column, window, func="mean", into=None, min_periods=None):
        frame = self.copy()
        rolling = Series(self._cols[column]).rolling(window, min_periods)
        frame[into or ("%s_roll%d_%s" % (column, window, func))] = getattr(rolling, func)()
        return frame

    def with_cumulative(self, column, func="cumsum", into=None):
        frame = self.copy()
        frame[into or ("%s_%s" % (column, func))] = getattr(
            Series(self._cols[column]), func)()
        return frame

    # -- pivot --------------------------------------------------------------
    def pivot(self, index, columns, values, aggfunc="sum", fill=None):
        """Long -> wide. Rows keyed by index, one column per distinct
        value of `columns`, cells aggregated with aggfunc."""
        index_cols = [index] if isinstance(index, str) else list(index)
        col_values = []
        for v in self._cols[columns]:
            if not is_missing(v) and v not in col_values:
                col_values.append(v)
        col_values.sort(key=cmp_to_key(_compare))
        buckets = {}
        order = []
        for i in range(len(self)):
            key = tuple(self._cols[c][i] for c in index_cols)
            if key not in buckets:
                buckets[key] = defaultdict(list)
                order.append(key)
            buckets[key][self._cols[columns][i]].append(self._cols[values][i])
        order.sort(key=cmp_to_key(
            lambda a, b: next((r for r in (_compare(x, y) for x, y in zip(a, b)) if r), 0)))
        data = OrderedDict()
        for j, col in enumerate(index_cols):
            data[col] = [key[j] for key in order]
        for col_value in col_values:
            cells = []
            for key in order:
                vals = buckets[key].get(col_value)
                cells.append(_agg(vals, aggfunc) if vals else fill)
            data[str(col_value)] = cells
        return DataFrame(data)

    pivot_table = pivot

    def melt(self, id_vars, value_vars=None, var_name="variable", value_name="value"):
        ids = [id_vars] if isinstance(id_vars, str) else list(id_vars)
        vals = value_vars or [c for c in self.columns if c not in ids]
        records = []
        for i in range(len(self)):
            for col in vals:
                record = OrderedDict((c, self._cols[c][i]) for c in ids)
                record[var_name] = col
                record[value_name] = self._cols[col][i]
                records.append(record)
        return DataFrame(records)

    # -- joins --------------------------------------------------------------
    def merge(self, other, on=None, left_on=None, right_on=None, how="inner",
              suffixes=("_x", "_y")):
        return merge(self, other, on=on, left_on=left_on, right_on=right_on,
                     how=how, suffixes=suffixes)

    def join(self, other, on, how="left", suffixes=("_x", "_y")):
        return merge(self, other, on=on, how=how, suffixes=suffixes)

    def concat(self, other):
        return concat([self, other])

    # -- IO -----------------------------------------------------------------
    def to_csv(self, path=None, index=False, delimiter=","):
        buffer = io.StringIO()
        writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
        writer.writerow(self.columns)
        for i in range(len(self)):
            writer.writerow([_format_cell(self._cols[c][i]) for c in self.columns])
        text = buffer.getvalue()
        if path:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_json(self, path=None, orient="records", indent=None):
        if orient == "records":
            payload = [{c: _jsonable(self._cols[c][i]) for c in self.columns}
                       for i in range(len(self))]
        elif orient == "columns":
            payload = {c: [_jsonable(v) for v in vals]
                       for c, vals in self._cols.items()}
        elif orient == "split":
            payload = {"columns": self.columns,
                       "data": [[_jsonable(self._cols[c][i]) for c in self.columns]
                                for i in range(len(self))]}
        else:
            raise ValueError("unknown orient %r" % (orient,))
        text = json.dumps(payload, indent=indent, ensure_ascii=False)
        if path:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return text

    def to_markdown(self):
        def fmt(v):
            return "" if is_missing(v) else str(v)
        lines = ["| " + " | ".join(self.columns) + " |",
                 "| " + " | ".join("---" for _ in self.columns) + " |"]
        for i in range(len(self)):
            lines.append("| " + " | ".join(fmt(self._cols[c][i])
                                            for c in self.columns) + " |")
        return "\n".join(lines)

    def equals(self, other):
        return (isinstance(other, DataFrame) and self.columns == other.columns
                and all(self._cols[c] == other._cols[c] for c in self.columns))


def _format_cell(value):
    if is_missing(value):
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _jsonable(value):
    if is_missing(value):
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


class GroupBy:
    """Split-apply-combine over one or more key columns."""

    def __init__(self, frame, by):
        self._frame = frame
        self._by = [by] if isinstance(by, str) else list(by)
        for col in self._by:
            if col not in frame._cols:
                raise KeyError(col)
        self._groups = OrderedDict()
        for i in range(len(frame)):
            key = tuple(frame._cols[c][i] for c in self._by)
            self._groups.setdefault(key, []).append(i)

    def _sorted_keys(self):
        def cmp_keys(a, b):
            for x, y in zip(a, b):
                result = _compare(x, y)
                if result:
                    return result
            return 0
        return sorted(self._groups.keys(), key=cmp_to_key(cmp_keys))

    @property
    def ngroups(self):
        return len(self._groups)

    def groups(self):
        return {key[0] if len(key) == 1 else key: list(idx)
                for key, idx in self._groups.items()}

    def get_group(self, key):
        lookup = (key,) if len(self._by) == 1 and not isinstance(key, tuple) else key
        return self._frame.iloc(self._groups[lookup])

    def size(self):
        records = []
        for key in self._sorted_keys():
            record = OrderedDict(zip(self._by, key))
            record["size"] = len(self._groups[key])
            records.append(record)
        return DataFrame(records)

    def agg(self, mapping):
        """{column: func} or {column: [funcs]} per group."""
        records = []
        for key in self._sorted_keys():
            idx = self._groups[key]
            record = OrderedDict(zip(self._by, key))
            for col, funcs in mapping.items():
                vals = [self._frame._cols[col][i] for i in idx]
                if isinstance(funcs, (list, tuple)):
                    for func in funcs:
                        label = func if isinstance(func, str) else getattr(func, "__name__", "func")
                        record["%s_%s" % (col, label)] = _agg(vals, func)
                else:
                    record[col] = _agg(vals, funcs)
            records.append(record)
        return DataFrame(records)

    def _single(self, func, columns=None):
        cols = columns or [c for c in self._frame.numeric_columns()
                           if c not in self._by]
        if isinstance(cols, str):
            cols = [cols]
        return self.agg({c: func for c in cols})

    def sum(self, columns=None):
        return self._single("sum", columns)

    def mean(self, columns=None):
        return self._single("mean", columns)

    def count(self, columns=None):
        cols = columns or [c for c in self._frame.columns if c not in self._by]
        if isinstance(cols, str):
            cols = [cols]
        return self.agg({c: "count" for c in cols})

    def min(self, columns=None):
        return self._single("min", columns)

    def max(self, columns=None):
        return self._single("max", columns)

    def median(self, columns=None):
        return self._single("median", columns)

    def std(self, columns=None):
        return self._single("std", columns)

    def first(self, columns=None):
        cols = columns or [c for c in self._frame.columns if c not in self._by]
        return self.agg({c: "first" for c in cols})

    def last(self, columns=None):
        cols = columns or [c for c in self._frame.columns if c not in self._by]
        return self.agg({c: "last" for c in cols})

    def nunique(self, columns=None):
        cols = columns or [c for c in self._frame.columns if c not in self._by]
        return self.agg({c: "nunique" for c in cols})

    def filter(self, func):
        """Keep whole groups where func(group_frame) is truthy."""
        keep = []
        for key in self._sorted_keys():
            idx = self._groups[key]
            if func(self._frame.iloc(idx)):
                keep.extend(idx)
        return self._frame.iloc(sorted(keep))

    def transform(self, column, func):
        """Broadcast a per-group aggregate back to row order."""
        out = [None] * len(self._frame)
        for idx in self._groups.values():
            vals = [self._frame._cols[column][i] for i in idx]
            value = _agg(vals, func)
            for i in idx:
                out[i] = value
        return Series(out, name=column)

    def rank_within(self, column, method="average", ascending=True):
        out = [None] * len(self._frame)
        for idx in self._groups.values():
            sub = Series([self._frame._cols[column][i] for i in idx])
            ranks = sub.rank(method, ascending).to_list()
            for pos, i in enumerate(idx):
                out[i] = ranks[pos]
        return Series(out, name=column + "_rank")

    def lag_within(self, column, periods=1):
        out = [None] * len(self._frame)
        for idx in self._groups.values():
            sub = Series([self._frame._cols[column][i] for i in idx])
            shifted = sub.shift(periods).to_list()
            for pos, i in enumerate(idx):
                out[i] = shifted[pos]
        return Series(out, name=column)

    def cumsum_within(self, column):
        out = [None] * len(self._frame)
        for idx in self._groups.values():
            sub = Series([self._frame._cols[column][i] for i in idx])
            cumulative = sub.cumsum().to_list()
            for pos, i in enumerate(idx):
                out[i] = cumulative[pos]
        return Series(out, name=column)

    def rolling_within(self, column, window, func="mean", min_periods=None):
        out = [None] * len(self._frame)
        for idx in self._groups.values():
            sub = Series([self._frame._cols[column][i] for i in idx])
            rolled = getattr(sub.rolling(window, min_periods), func)().to_list()
            for pos, i in enumerate(idx):
                out[i] = rolled[pos]
        return Series(out, name=column)

    def apply(self, func):
        frames = [func(self._frame.iloc(self._groups[key]))
                  for key in self._sorted_keys()]
        return concat(frames) if frames else DataFrame(columns=self._frame.columns)


def concat(frames, ignore_index=True):
    """Stack frames vertically; columns are the union, missing filled None."""
    frames = list(frames)
    if not frames:
        return DataFrame()
    cols = []
    for frame in frames:
        for col in frame.columns:
            if col not in cols:
                cols.append(col)
    data = OrderedDict((c, []) for c in cols)
    for frame in frames:
        for col in cols:
            if col in frame._cols:
                data[col].extend(frame._cols[col])
            else:
                data[col].extend([None] * len(frame))
    return DataFrame(data)


def merge(left, right, on=None, left_on=None, right_on=None, how="inner",
          suffixes=("_x", "_y")):
    """Join two frames. how: inner, left, right, outer, cross.

    Key matching is exact; missing keys never match (except that outer
    joins still emit those rows with None on the other side).
    Many-to-many keys produce the full cartesian product per key.
    """
    if how not in ("inner", "left", "right", "outer", "cross"):
        raise ValueError("unknown join type %r" % (how,))
    if how == "cross":
        pairs = [(i, j) for i in range(len(left)) for j in range(len(right))]
        left_keys, right_keys = [], []
    else:
        if on is not None:
            left_keys = [on] if isinstance(on, str) else list(on)
            right_keys = list(left_keys)
        elif left_on is not None and right_on is not None:
            left_keys = [left_on] if isinstance(left_on, str) else list(left_on)
            right_keys = [right_on] if isinstance(right_on, str) else list(right_on)
        else:
            shared = [c for c in left.columns if c in right.columns]
            if not shared:
                raise ValueError("no join keys given and no shared columns")
            left_keys = right_keys = shared
        if len(left_keys) != len(right_keys):
            raise ValueError("left_on/right_on length mismatch")
        for col in left_keys:
            if col not in left._cols:
                raise KeyError(col)
        for col in right_keys:
            if col not in right._cols:
                raise KeyError(col)

        def key_of(frame, cols, i):
            key = tuple(frame._cols[c][i] for c in cols)
            return None if any(is_missing(v) for v in key) else key

        right_index = defaultdict(list)
        for j in range(len(right)):
            key = key_of(right, right_keys, j)
            if key is not None:
                right_index[key].append(j)
        pairs = []
        matched_right = set()
        for i in range(len(left)):
            key = key_of(left, left_keys, i)
            matches = right_index.get(key, []) if key is not None else []
            if matches:
                for j in matches:
                    pairs.append((i, j))
                    matched_right.add(j)
            elif how in ("left", "outer"):
                pairs.append((i, None))
        if how in ("right", "outer"):
            # Rebuild in right order for right joins; append unmatched
            # right rows for outer joins.
            if how == "right":
                left_index = defaultdict(list)
                for i in range(len(left)):
                    key = key_of(left, left_keys, i)
                    if key is not None:
                        left_index[key].append(i)
                pairs = []
                for j in range(len(right)):
                    key = key_of(right, right_keys, j)
                    matches = left_index.get(key, []) if key is not None else []
                    if matches:
                        pairs.extend((i, j) for i in matches)
                    else:
                        pairs.append((None, j))
            else:
                for j in range(len(right)):
                    if j not in matched_right:
                        pairs.append((None, j))

    same_keys = left_keys == right_keys
    overlap = [c for c in left.columns
               if c in right.columns and not (same_keys and c in left_keys)]
    out_cols = []
    plan = []  # (output_name, side, source_column)
    for col in left.columns:
        name = col + suffixes[0] if col in overlap else col
        plan.append((name, "left", col))
        out_cols.append(name)
    for col in right.columns:
        if same_keys and col in right_keys:
            continue
        name = col + suffixes[1] if col in overlap else col
        plan.append((name, "right", col))
        out_cols.append(name)

    data = OrderedDict((name, []) for name in out_cols)
    for i, j in pairs:
        for name, side, col in plan:
            if side == "left":
                if i is not None:
                    data[name].append(left._cols[col][i])
                elif same_keys and col in left_keys and j is not None:
                    data[name].append(right._cols[col][j])
                else:
                    data[name].append(None)
            else:
                data[name].append(right._cols[col][j] if j is not None else None)
    return DataFrame(data)


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def _read_text(source):
    if hasattr(source, "read"):
        return source.read()
    if isinstance(source, str) and ("\n" in source or source.lstrip()[:1] in "[{"):
        return source
    with open(source, "r", encoding="utf-8-sig", newline="") as handle:
        return handle.read()


def read_csv(source, delimiter=None, header=True, infer=True,
             na_values=None, skip_rows=0, limit=None, dtype=None):
    """Parse CSV text or a path. Delimiter auto-detected when omitted.

    Quoted fields, embedded commas/newlines follow the csv module.
    With infer=True each cell is coerced (int/float/bool/date/str/None).
    dtype may map column -> dtype name, applied after inference.
    """
    text = _read_text(source)
    lines = text.splitlines(True)
    if skip_rows:
        lines = lines[skip_rows:]
        text = "".join(lines)
    if delimiter is None:
        sample = "\n".join(text.splitlines()[:20])
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
        except csv.Error:
            delimiter = ","
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [row for row in reader if row and any(cell.strip() for cell in row)]
    if not rows:
        return DataFrame()
    if header:
        columns = [c.strip() or "col_%d" % i for i, c in enumerate(rows[0])]
        # Disambiguate duplicate headers deterministically.
        seen = Counter()
        unique_columns = []
        for col in columns:
            seen[col] += 1
            unique_columns.append(col if seen[col] == 1
                                  else "%s_%d" % (col, seen[col]))
        columns = unique_columns
        body = rows[1:]
    else:
        columns = ["col_%d" % i for i in range(max(len(r) for r in rows))]
        body = rows
    if limit is not None:
        body = body[:limit]
    extra_missing = {str(v).strip().lower() for v in (na_values or [])}
    data = OrderedDict((c, []) for c in columns)
    for row in body:
        for j, col in enumerate(columns):
            cell = row[j] if j < len(row) else ""
            if cell.strip().lower() in extra_missing:
                data[col].append(None)
            elif infer:
                data[col].append(coerce_value(cell))
            else:
                data[col].append(None if is_missing(cell) else cell.strip())
    frame = DataFrame(data)
    if dtype:
        frame = frame.astype(dtype)
    return frame


def read_json(source, orient="records", infer=False):
    """Parse JSON text/path. Orients: records, columns, split, lines.

    JSON already carries types, so inference is off by default; pass
    infer=True to coerce string cells (dates, numbers-as-strings).
    """
    text = _read_text(source)
    if orient == "lines":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        frame = DataFrame(records)
    else:
        payload = json.loads(text)
        if orient == "records":
            if isinstance(payload, dict):
                payload = [payload]
            frame = DataFrame(payload)
        elif orient == "columns":
            frame = DataFrame(payload)
        elif orient == "split":
            frame = DataFrame(payload["data"], columns=payload["columns"])
        else:
            raise ValueError("unknown orient %r" % (orient,))
    if infer:
        frame = frame.coerce_types()
    else:
        for col in frame.columns:
            frame._cols[col] = [None if is_missing(v) and not isinstance(v, str)
                                or v is None else v for v in frame._cols[col]]
    return frame


def read_csv_string(text, **kwargs):
    return read_csv(io.StringIO(text), **kwargs)


def read_json_string(text, **kwargs):
    return read_json(io.StringIO(text), **kwargs)
