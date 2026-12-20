#!/usr/bin/env python3
"""
report_gen.py -- Profile-report generator for the Data Analysis Platform.

Module 7/8 of the mega DATA ANALYSIS PLATFORM (``01_data_analysis``).

Pure standard library only (``html``, ``json``, ``math``, ``statistics``,
``dataclasses``, ``datetime``, ``collections``, ``re``).  No third-party
package is imported, so the module works in any Python >= 3.10 install.

What it produces
----------------
* **HTML profile report** -- a single self-contained ``.html`` document with
  embedded CSS (no external assets), containing:

  - an overview section (rows, columns, cells, missing cells, duplicates,
    memory estimate, type breakdown),
  - per-column statistics (count, missing, unique, mean, median, std,
    min/max, quartiles, IQR, skewness, kurtosis, top values),
  - a missing-values section with proportional bars,
  - a correlations section (pair table + colour-coded matrix),
  - an alerts section (info / warning / critical data-quality findings),
  - optional embedded charts (raw SVG or generated placeholders).

* **Markdown export** -- the same sections as GitHub-flavoured Markdown
  tables, suitable for READMEs, wikis and pull-request comments.

* **JSON summary** -- a machine-readable, JSON-serialisable ``dict``
  (NaN / Infinity are normalised to ``None``) plus a pretty-printed
  string form.

* **PDF-ready print CSS** -- ``@media print`` and ``@page`` rules: page
  numbers, running footer, ``page-break-inside: avoid`` on cards/tables,
  exact colour printing and sensible margins.  Print the HTML from any
  browser ("Save as PDF") to get a clean PDF; no PDF library is needed.

* **Arabic RTL + English templates** -- every label is translated, the
  document gets ``lang="ar" dir="rtl"`` or ``lang="en" dir="ltr"``, and
  the CSS uses logical properties / mirrored alignment where it matters.
  Numbers are always rendered left-to-right inside ``<bdi>``/``dir="ltr"``
  spans so they never scramble in RTL text.

* **Table rendering** -- generic HTML and Markdown table renderers with
  alignment, captions, zebra striping, numeric alignment and escaping.

* **Embedded SVG placeholder support** -- :class:`ChartPlaceholder`
  either embeds caller-supplied SVG markup verbatim (trusted input) or
  renders a dashed placeholder box; :func:`generate_placeholder_svg`
  builds a valid standalone SVG placeholder, and :func:`svg_bar_chart`
  builds a real (dependency-free) SVG bar chart.

Security notes
--------------
All user data (column names, cell values, titles, ...) is HTML-escaped
before interpolation, and Markdown cells have ``|`` / newlines escaped.
The only verbatim-embedded content is ``ChartPlaceholder.svg_content``
and ``ReportConfig.custom_css``, which are documented as trusted,
developer-supplied input -- never pass raw end-user input there.

Typical use
-----------
>>> rows = [{"age": 30, "city": "Cairo"}, {"age": 41, "city": "Giza"}]
>>> profile = profile_dataset(rows, name="people")
>>> gen = ReportGenerator(ReportConfig(title="People", language="en"))
>>> html_doc = gen.generate_html(profile)          # doctest: +SKIP
>>> markdown = gen.generate_markdown(profile)      # doctest: +SKIP
>>> summary = gen.generate_json(profile)           # doctest: +SKIP

Arabic example::

    gen = ReportGenerator(ReportConfig(title="تقرير البيانات", language="ar"))
    html_doc = gen.generate_html(profile)   # lang="ar" dir="rtl"
"""

from __future__ import annotations

import html
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

__all__ = [
    "Alert",
    "ChartPlaceholder",
    "ColumnProfile",
    "Correlation",
    "DatasetProfile",
    "ReportConfig",
    "ReportGenerator",
    "TRANSLATIONS",
    "SUPPORTED_LANGUAGES",
    "correlation_matrix",
    "detect_alerts",
    "escape_html",
    "escape_markdown",
    "fmt_bytes",
    "fmt_int",
    "fmt_number",
    "fmt_pct",
    "generate_html_report",
    "generate_json_summary",
    "generate_markdown_report",
    "generate_placeholder_svg",
    "pearson_correlation",
    "profile_columns",
    "profile_dataset",
    "render_table_html",
    "render_table_markdown",
    "svg_bar_chart",
    "translate",
]

__version__ = "1.0.0"

SUPPORTED_LANGUAGES = ("en", "ar")
RTL_LANGUAGES = frozenset({"ar", "he", "fa", "ur"})
ALERT_LEVELS = ("info", "warning", "critical")
NUMERIC_DTYPES = frozenset({"integer", "float", "numeric", "int", "double", "number"})

# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------
# Every user-visible label lives here.  Adding a language means adding one
# dict with the same keys; missing keys fall back to English (see translate).
TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "report": "Data Profile Report",
        "overview": "Overview",
        "columns": "Column Statistics",
        "missing": "Missing Values",
        "correlations": "Correlations",
        "alerts": "Alerts",
        "charts": "Charts",
        "dataset": "Dataset",
        "rows": "Rows",
        "column_count": "Columns",
        "cells": "Total cells",
        "missing_cells": "Missing cells",
        "duplicate_rows": "Duplicate rows",
        "memory": "Memory (est.)",
        "generated_at": "Generated at",
        "author": "Author",
        "column": "Column",
        "type": "Type",
        "count": "Count",
        "missing_col": "Missing",
        "unique": "Unique",
        "mean": "Mean",
        "median": "Median",
        "std": "Std dev",
        "min": "Min",
        "max": "Max",
        "q1": "Q1",
        "q3": "Q3",
        "iqr": "IQR",
        "skewness": "Skewness",
        "kurtosis": "Kurtosis",
        "top_values": "Top values",
        "value": "Value",
        "frequency": "Frequency",
        "share": "Share",
        "pair": "Column pair",
        "coefficient": "Coefficient",
        "method": "Method",
        "strength": "Strength",
        "level": "Level",
        "message": "Message",
        "code": "Code",
        "no_alerts": "No alerts. The dataset passed all quality checks.",
        "no_correlations": "No numeric column pairs to correlate.",
        "no_missing": "No missing values in any column.",
        "no_columns": "This dataset has no columns.",
        "no_data": "No data available.",
        "type_breakdown": "Column types",
        "contents": "Contents",
        "footer_note": "Generated by the Data Analysis Platform (report_gen).",
        "page": "Page",
        "of": "of",
        "strong": "strong",
        "moderate": "moderate",
        "weak": "weak",
        "negligible": "negligible",
        "positive": "positive",
        "negative": "negative",
        "placeholder": "Chart placeholder",
        "alert_high_missing": "Column '{column}' is {pct} missing.",
        "alert_constant": "Column '{column}' is constant (single unique value).",
        "alert_high_cardinality": "Column '{column}' has very high cardinality ({unique} unique values).",
        "alert_skewed": "Column '{column}' is highly skewed (skewness {value}).",
        "alert_zero_variance": "Column '{column}' has zero variance.",
        "alert_duplicates": "Dataset contains {count} duplicate row(s).",
        "alert_strong_correlation": "Columns '{a}' and '{b}' are strongly correlated (r = {r}).",
        "alert_all_missing": "Column '{column}' is entirely missing.",
        "alert_empty_dataset": "Dataset contains no rows.",
        "completeness": "Completeness",
        "sample_values": "Sample values",
    },
    "ar": {
        "report": "تقرير توصيف البيانات",
        "overview": "نظرة عامة",
        "columns": "إحصائيات الأعمدة",
        "missing": "القيم المفقودة",
        "correlations": "الارتباطات",
        "alerts": "التنبيهات",
        "charts": "الرسوم البيانية",
        "dataset": "مجموعة البيانات",
        "rows": "الصفوف",
        "column_count": "الأعمدة",
        "cells": "إجمالي الخلايا",
        "missing_cells": "الخلايا المفقودة",
        "duplicate_rows": "الصفوف المكررة",
        "memory": "الذاكرة (تقديري)",
        "generated_at": "أُنشئ في",
        "author": "المؤلف",
        "column": "العمود",
        "type": "النوع",
        "count": "العدد",
        "missing_col": "المفقود",
        "unique": "الفريد",
        "mean": "المتوسط",
        "median": "الوسيط",
        "std": "الانحراف المعياري",
        "min": "الأدنى",
        "max": "الأعلى",
        "q1": "الربيع الأول",
        "q3": "الربيع الثالث",
        "iqr": "المدى الربيعي",
        "skewness": "الالتواء",
        "kurtosis": "التفرطح",
        "top_values": "أكثر القيم تكرارًا",
        "value": "القيمة",
        "frequency": "التكرار",
        "share": "النسبة",
        "pair": "زوج الأعمدة",
        "coefficient": "المعامل",
        "method": "الطريقة",
        "strength": "القوة",
        "level": "المستوى",
        "message": "الرسالة",
        "code": "الرمز",
        "no_alerts": "لا توجد تنبيهات. اجتازت مجموعة البيانات جميع فحوص الجودة.",
        "no_correlations": "لا توجد أزواج أعمدة رقمية لحساب الارتباط.",
        "no_missing": "لا توجد قيم مفقودة في أي عمود.",
        "no_columns": "لا تحتوي مجموعة البيانات هذه على أعمدة.",
        "no_data": "لا توجد بيانات متاحة.",
        "type_breakdown": "أنواع الأعمدة",
        "contents": "المحتويات",
        "footer_note": "أُنشئ بواسطة منصة تحليل البيانات (report_gen).",
        "page": "صفحة",
        "of": "من",
        "strong": "قوي",
        "moderate": "متوسط",
        "weak": "ضعيف",
        "negligible": "مهمل",
        "positive": "موجب",
        "negative": "سالب",
        "placeholder": "عنصر نائب لرسم بياني",
        "alert_high_missing": "العمود '{column}' مفقود بنسبة {pct}.",
        "alert_constant": "العمود '{column}' ثابت (قيمة فريدة واحدة).",
        "alert_high_cardinality": "العمود '{column}' ذو عدد فريد مرتفع جدًا ({unique} قيمة فريدة).",
        "alert_skewed": "العمود '{column}' شديد الالتواء (الالتواء {value}).",
        "alert_zero_variance": "العمود '{column}' ذو تباين صفري.",
        "alert_duplicates": "تحتوي مجموعة البيانات على {count} صف مكرر.",
        "alert_strong_correlation": "العمودان '{a}' و'{b}' مرتبطان بقوة (r = {r}).",
        "alert_all_missing": "العمود '{column}' مفقود بالكامل.",
        "alert_empty_dataset": "لا تحتوي مجموعة البيانات على صفوف.",
        "completeness": "الاكتمال",
        "sample_values": "قيم عينة",
    },
}


def translate(key: str, language: str = "en", **fmt: Any) -> str:
    """Return the label for ``key`` in ``language`` (English fallback).

    Extra keyword arguments are substituted with ``str.format``; a failed
    substitution returns the unformatted template rather than raising, so a
    malformed template can never break report generation.
    """
    lang = language if language in TRANSLATIONS else "en"
    template = TRANSLATIONS[lang].get(key) or TRANSLATIONS["en"].get(key) or key
    if fmt:
        try:
            return template.format(**fmt)
        except (KeyError, IndexError, ValueError):
            return template
    return template


def is_rtl(language: str) -> bool:
    """True when ``language`` is written right-to-left."""
    return language in RTL_LANGUAGES


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ReportConfig:
    """All knobs for a report.  Every field has a sensible default."""

    title: str = "Data Profile Report"
    subtitle: str = ""
    language: str = "en"                     # "en" or "ar"
    author: str = ""
    dataset_name: str = ""
    generated_at: Optional[str] = None       # ISO string; None -> now (UTC)
    theme: str = "light"                     # "light" or "dark"
    decimal_places: int = 4
    max_top_values: int = 5
    max_correlation_rows: int = 50
    max_sample_values: int = 5
    show_overview: bool = True
    show_columns: bool = True
    show_missing: bool = True
    show_correlations: bool = True
    show_alerts: bool = True
    show_charts: bool = True
    show_toc: bool = True
    include_print_css: bool = True
    # Alert thresholds (fractions, not percents).
    high_missing_threshold: float = 0.30     # >= 30% missing -> warning
    critical_missing_threshold: float = 0.80  # >= 80% missing -> critical
    high_cardinality_ratio: float = 0.95     # unique/count >= this -> info
    skewness_threshold: float = 2.0          # |skew| >= this -> warning
    strong_correlation_threshold: float = 0.90
    # Trusted, developer-supplied extras (embedded verbatim).
    custom_css: str = ""
    footer_text: str = ""

    def __post_init__(self) -> None:
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language {self.language!r}; "
                f"expected one of {SUPPORTED_LANGUAGES}"
            )
        if self.theme not in ("light", "dark"):
            raise ValueError(f"Unsupported theme {self.theme!r}; expected 'light' or 'dark'")
        if self.decimal_places < 0:
            raise ValueError("decimal_places must be >= 0")
        if self.max_top_values < 0 or self.max_correlation_rows < 0:
            raise ValueError("max_* limits must be >= 0")
        for name in ("high_missing_threshold", "critical_missing_threshold",
                     "high_cardinality_ratio", "strong_correlation_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")

    @property
    def direction(self) -> str:
        return "rtl" if is_rtl(self.language) else "ltr"

    def timestamp(self) -> str:
        """The generation timestamp (explicit value or current UTC time)."""
        if self.generated_at:
            return self.generated_at
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def t(self, key: str, **fmt: Any) -> str:
        return translate(key, self.language, **fmt)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Alert:
    """One data-quality finding. ``level`` is info/warning/critical."""

    level: str
    code: str
    message: str
    column: Optional[str] = None
    value: Optional[float] = None

    def __post_init__(self) -> None:
        if self.level not in ALERT_LEVELS:
            raise ValueError(f"Invalid alert level {self.level!r}; expected {ALERT_LEVELS}")

    def to_dict(self) -> dict[str, Any]:
        return {"level": self.level, "code": self.code, "message": self.message,
                "column": self.column, "value": _json_safe(self.value)}


@dataclass
class Correlation:
    """Pearson (or other-method) correlation between two columns."""

    column_a: str
    column_b: str
    coefficient: float
    method: str = "pearson"

    @property
    def strength(self) -> str:
        a = abs(self.coefficient)
        if a >= 0.7:
            return "strong"
        if a >= 0.4:
            return "moderate"
        if a >= 0.1:
            return "weak"
        return "negligible"

    @property
    def direction_label(self) -> str:
        return "positive" if self.coefficient >= 0 else "negative"

    def to_dict(self) -> dict[str, Any]:
        return {"column_a": self.column_a, "column_b": self.column_b,
                "coefficient": _json_safe(self.coefficient), "method": self.method,
                "strength": self.strength}


@dataclass
class ColumnProfile:
    """Statistics for one column.  Numeric fields are None for text data."""

    name: str
    dtype: str = "string"
    count: int = 0                    # non-missing values
    missing: int = 0
    unique: int = 0
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    q1: Optional[float] = None
    q3: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    top_values: list[tuple[Any, int]] = field(default_factory=list)
    sample_values: list[Any] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)

    @property
    def total(self) -> int:
        return self.count + self.missing

    @property
    def missing_pct(self) -> float:
        """Missing share as a fraction in [0, 1] (0 for an empty column)."""
        return self.missing / self.total if self.total else 0.0

    @property
    def unique_pct(self) -> float:
        return self.unique / self.count if self.count else 0.0

    @property
    def completeness(self) -> float:
        return 1.0 - self.missing_pct

    @property
    def iqr(self) -> Optional[float]:
        if self.q1 is None or self.q3 is None:
            return None
        return self.q3 - self.q1

    @property
    def is_numeric(self) -> bool:
        return self.dtype.lower() in NUMERIC_DTYPES or self.mean is not None

    @property
    def is_constant(self) -> bool:
        return self.count > 0 and self.unique <= 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "dtype": self.dtype, "count": self.count,
            "missing": self.missing, "missing_pct": _round(self.missing_pct),
            "unique": self.unique, "unique_pct": _round(self.unique_pct),
            "completeness": _round(self.completeness),
            "mean": _json_safe(self.mean), "median": _json_safe(self.median),
            "std": _json_safe(self.std), "min": _json_safe(self.minimum),
            "max": _json_safe(self.maximum), "q1": _json_safe(self.q1),
            "q3": _json_safe(self.q3), "iqr": _json_safe(self.iqr),
            "skewness": _json_safe(self.skewness),
            "kurtosis": _json_safe(self.kurtosis),
            "is_numeric": self.is_numeric, "is_constant": self.is_constant,
            "top_values": [{"value": _json_safe(v), "count": c}
                           for v, c in self.top_values],
            "sample_values": [_json_safe(v) for v in self.sample_values],
            "alerts": [a.to_dict() for a in self.alerts],
        }


@dataclass
class DatasetProfile:
    """A whole-dataset profile: columns, correlations and alerts."""

    name: str = "dataset"
    row_count: int = 0
    columns: list[ColumnProfile] = field(default_factory=list)
    correlations: list[Correlation] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    duplicate_rows: int = 0
    memory_bytes: Optional[int] = None
    source: str = ""

    @property
    def column_count(self) -> int:
        return len(self.columns)

    @property
    def total_cells(self) -> int:
        return self.row_count * self.column_count

    @property
    def missing_cells(self) -> int:
        return sum(c.missing for c in self.columns)

    @property
    def missing_pct(self) -> float:
        return self.missing_cells / self.total_cells if self.total_cells else 0.0

    @property
    def completeness(self) -> float:
        return 1.0 - self.missing_pct

    @property
    def numeric_columns(self) -> list[ColumnProfile]:
        return [c for c in self.columns if c.is_numeric]

    @property
    def type_breakdown(self) -> dict[str, int]:
        return dict(sorted(Counter(c.dtype for c in self.columns).items()))

    @property
    def all_alerts(self) -> list[Alert]:
        """Dataset alerts followed by every column alert, in column order."""
        out = list(self.alerts)
        for col in self.columns:
            out.extend(col.alerts)
        return out

    def column(self, name: str) -> Optional[ColumnProfile]:
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def sorted_correlations(self) -> list[Correlation]:
        """Correlations strongest-first (by |coefficient|)."""
        return sorted(self.correlations, key=lambda c: abs(c.coefficient), reverse=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "source": self.source,
            "row_count": self.row_count, "column_count": self.column_count,
            "total_cells": self.total_cells,
            "missing_cells": self.missing_cells,
            "missing_pct": _round(self.missing_pct),
            "completeness": _round(self.completeness),
            "duplicate_rows": self.duplicate_rows,
            "memory_bytes": self.memory_bytes,
            "type_breakdown": self.type_breakdown,
            "columns": [c.to_dict() for c in self.columns],
            "correlations": [c.to_dict() for c in self.sorted_correlations()],
            "alerts": [a.to_dict() for a in self.all_alerts],
        }


@dataclass
class ChartPlaceholder:
    """An embedded chart: real SVG markup, or a placeholder box.

    ``svg_content`` is trusted developer input and is embedded verbatim
    when it looks like SVG.  Otherwise a dashed placeholder carrying the
    title/caption/dimensions is rendered (HTML) or a fenced note
    (Markdown), so layouts can be designed before charts exist.
    """

    chart_id: str
    title: str = ""
    svg_content: str = ""
    width: int = 640
    height: int = 360
    caption: str = ""
    alt_text: str = ""

    @property
    def has_svg(self) -> bool:
        return "<svg" in self.svg_content.lower()

    def render_html(self, language: str = "en") -> str:
        title = self.title or translate("placeholder", language)
        caption = (f'<figcaption>{escape_html(self.caption)}</figcaption>'
                   if self.caption else "")
        if self.has_svg:
            body = self.svg_content  # trusted input, see module docstring
        else:
            body = generate_placeholder_svg(title, self.width, self.height, language)
        return (f'<figure class="chart" id="chart-{escape_html(self.chart_id)}" '
                f'role="img" aria-label="{escape_html(self.alt_text or title)}">'
                f"{body}{caption}</figure>")

    def render_markdown(self, language: str = "en") -> str:
        title = self.title or translate("placeholder", language)
        lines = [f"**{escape_markdown(title)}**", ""]
        if self.has_svg:
            lines.append(self.svg_content)
        else:
            lines.append(f"<!-- {translate('placeholder', language)}: "
                         f"{escape_markdown(self.chart_id)} "
                         f"({self.width}x{self.height}) -->")
            lines.append(f"_[{escape_markdown(title)} — {self.width}×{self.height}]_")
        if self.caption:
            lines += ["", f"_{escape_markdown(self.caption)}_"]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.chart_id, "title": self.title, "width": self.width,
                "height": self.height, "caption": self.caption,
                "has_svg": self.has_svg}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def escape_html(value: Any) -> str:
    """HTML-escape any value (quotes included) for text/attribute use."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def escape_markdown(value: Any) -> str:
    """Escape a value for a Markdown table cell / inline text."""
    if value is None:
        return ""
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _json_safe(value: Any) -> Any:
    """Make a value JSON-serialisable: NaN/Inf -> None, tuples -> lists."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _round(value: Optional[float], places: int = 6) -> Optional[float]:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), places)


def fmt_number(value: Optional[float], places: int = 4) -> str:
    """Format a number: thousands separators, trimmed trailing zeros.

    ``None``/NaN/Inf render as an em dash.  Integers-valued floats render
    without a decimal part; very large/small magnitudes use exponent form.
    """
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "—"
    if number != 0 and (abs(number) >= 1e15 or abs(number) < 1e-4):
        return f"{number:.{max(places, 2)}e}"
    text = f"{number:,.{places}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def fmt_int(value: Optional[int]) -> str:
    """Format an integer with thousands separators (``—`` for None)."""
    if value is None:
        return "—"
    return f"{int(value):,}"


def fmt_pct(fraction: Optional[float], places: int = 1) -> str:
    """Format a fraction in [0, 1] as a percentage string."""
    if fraction is None or (isinstance(fraction, float) and not math.isfinite(fraction)):
        return "—"
    return f"{fraction * 100:.{places}f}%"


def fmt_bytes(num_bytes: Optional[int]) -> str:
    """Human-readable byte size (B, KB, MB, GB, TB; binary units)."""
    if num_bytes is None:
        return "—"
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if abs(size) < 1024 or unit == "PB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.2f} {unit}"
        size /= 1024
    return f"{size:,.2f} PB"  # pragma: no cover - unreachable


def _slugify(text: str) -> str:
    """Anchor-safe slug; keeps Arabic letters, drops other punctuation."""
    slug = re.sub(r"[^\w\-]+", "-", str(text).strip().lower(), flags=re.UNICODE)
    return slug.strip("-") or "section"


# ---------------------------------------------------------------------------
# Profiling: build ColumnProfile / DatasetProfile from raw data
# ---------------------------------------------------------------------------
_MISSING_STRINGS = frozenset({"", "na", "n/a", "null", "none", "nan", "-", "?"})
_TRUE_STRINGS = frozenset({"true", "yes", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "0"})


def _is_missing(value: Any) -> bool:
    """Missing = None, NaN, or a recognised missing-value string."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip().lower() in _MISSING_STRINGS:
        return True
    return False


def _as_number(value: Any) -> Optional[float]:
    """Coerce a value to float, or return None if it is not numeric.

    Booleans are deliberately *not* numeric here (they are their own type).
    Numeric strings ("42", "3.14", "1,000") are accepted.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _infer_dtype(values: Sequence[Any]) -> str:
    """Infer a coarse dtype from non-missing values."""
    if not values:
        return "empty"
    if all(isinstance(v, bool) for v in values):
        return "boolean"
    numbers = [_as_number(v) for v in values]
    if all(n is not None for n in numbers):
        if all(float(n).is_integer() for n in numbers if n is not None):
            return "integer"
        return "float"
    lowered = {str(v).strip().lower() for v in values}
    if lowered <= (_TRUE_STRINGS | _FALSE_STRINGS) and lowered & {"true", "false"}:
        return "boolean"
    return "string"


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile of pre-sorted values (pct in 0..1)."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = pct * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[int(rank)])
    weight = rank - low
    return float(sorted_values[low] * (1 - weight) + sorted_values[high] * weight)


def _skewness(numbers: Sequence[float], mean: float, std: float) -> Optional[float]:
    """Sample (Fisher-Pearson adjusted) skewness; None when undefined."""
    n = len(numbers)
    if n < 3 or std == 0:
        return None
    m3 = sum((x - mean) ** 3 for x in numbers) / n
    m2 = sum((x - mean) ** 2 for x in numbers) / n
    if m2 == 0:
        return None
    return (math.sqrt(n * (n - 1)) / (n - 2)) * (m3 / m2 ** 1.5)


def _kurtosis(numbers: Sequence[float], mean: float) -> Optional[float]:
    """Excess kurtosis (population form); None when undefined."""
    n = len(numbers)
    if n < 4:
        return None
    m2 = sum((x - mean) ** 2 for x in numbers) / n
    if m2 == 0:
        return None
    m4 = sum((x - mean) ** 4 for x in numbers) / n
    return m4 / (m2 ** 2) - 3.0


def profile_column(name: str, values: Iterable[Any],
                   config: Optional[ReportConfig] = None) -> ColumnProfile:
    """Compute a :class:`ColumnProfile` from raw values (missing-aware)."""
    cfg = config or ReportConfig()
    raw = list(values)
    present = [v for v in raw if not _is_missing(v)]
    missing = len(raw) - len(present)
    dtype = _infer_dtype(present)
    counter = Counter(str(v) for v in present)
    # Keep the original-typed representative for each stringified value.
    representative: dict[str, Any] = {}
    for v in present:
        representative.setdefault(str(v), v)
    top = [(representative[key], count)
           for key, count in counter.most_common(cfg.max_top_values)]
    col = ColumnProfile(
        name=str(name), dtype=dtype, count=len(present), missing=missing,
        unique=len(counter), top_values=top,
        sample_values=present[:cfg.max_sample_values],
    )
    if dtype in ("integer", "float") and present:
        numbers = sorted(n for n in (_as_number(v) for v in present) if n is not None)
        if numbers:
            mean = statistics.fmean(numbers)
            col.mean = mean
            col.median = statistics.median(numbers)
            col.std = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
            col.minimum = numbers[0]
            col.maximum = numbers[-1]
            col.q1 = _percentile(numbers, 0.25)
            col.q3 = _percentile(numbers, 0.75)
            col.skewness = _skewness(numbers, mean, col.std)
            col.kurtosis = _kurtosis(numbers, mean)
    col.alerts = detect_column_alerts(col, cfg)
    return col


def profile_columns(columns: Mapping[str, Iterable[Any]],
                    config: Optional[ReportConfig] = None) -> list[ColumnProfile]:
    """Profile a ``{column_name: values}`` mapping, preserving order."""
    return [profile_column(name, values, config) for name, values in columns.items()]


def pearson_correlation(xs: Sequence[Any], ys: Sequence[Any]) -> Optional[float]:
    """Pearson r over pairwise-complete observations.

    Returns None when fewer than 3 complete pairs exist or either side has
    zero variance (r is undefined, not 0, in those cases).
    """
    pairs = [(a, b) for a, b in ((_as_number(x), _as_number(y))
                                 for x, y in zip(xs, ys))
             if a is not None and b is not None]
    if len(pairs) < 3:
        return None
    mean_x = statistics.fmean(p[0] for p in pairs)
    mean_y = statistics.fmean(p[1] for p in pairs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    syy = sum((y - mean_y) ** 2 for _, y in pairs)
    if sxx == 0 or syy == 0:
        return None
    r = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, r))  # clamp float noise


def correlation_matrix(columns: Mapping[str, Sequence[Any]]) -> list[Correlation]:
    """All pairwise Pearson correlations among numeric columns.

    Non-numeric columns (no coercible values at all) are skipped, as are
    undefined pairs (see :func:`pearson_correlation`).
    """
    numeric = {name: list(values) for name, values in columns.items()
               if any(_as_number(v) is not None for v in values)}
    names = list(numeric)
    out: list[Correlation] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = pearson_correlation(numeric[a], numeric[b])
            if r is not None:
                out.append(Correlation(a, b, r))
    return sorted(out, key=lambda c: abs(c.coefficient), reverse=True)


def profile_dataset(rows: Sequence[Mapping[str, Any]], name: str = "dataset",
                    config: Optional[ReportConfig] = None,
                    source: str = "") -> DatasetProfile:
    """Profile a list of row dicts end-to-end (columns+correlations+alerts).

    Column order is first-seen order across rows; a key absent from a row
    counts as missing for that column.  Duplicate rows are exact duplicates
    over the union of keys.  ``memory_bytes`` is a rough estimate
    (sum of ``len(str(value))`` over present cells + per-cell overhead).
    """
    cfg = config or ReportConfig()
    column_names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                column_names.append(str(key))
    columns_data: dict[str, list[Any]] = {
        col: [row.get(col) for row in rows] for col in column_names
    }
    profiles = profile_columns(columns_data, cfg)
    seen_rows: set[tuple[str, ...]] = set()
    duplicates = 0
    for row in rows:
        signature = tuple(repr(row.get(col)) for col in column_names)
        if signature in seen_rows:
            duplicates += 1
        else:
            seen_rows.add(signature)
    memory = sum(len(str(v)) + 8 for values in columns_data.values()
                 for v in values if not _is_missing(v))
    profile = DatasetProfile(
        name=name, row_count=len(rows), columns=profiles,
        correlations=correlation_matrix(columns_data),
        duplicate_rows=duplicates, memory_bytes=memory, source=source,
    )
    profile.alerts = detect_dataset_alerts(profile, cfg)
    return profile


# ---------------------------------------------------------------------------
# Alert detection
# ---------------------------------------------------------------------------
def detect_column_alerts(col: ColumnProfile,
                         config: Optional[ReportConfig] = None) -> list[Alert]:
    """Data-quality alerts for a single column, using config thresholds."""
    cfg = config or ReportConfig()
    alerts: list[Alert] = []
    if col.total and col.count == 0:
        alerts.append(Alert("critical", "ALL_MISSING",
                            cfg.t("alert_all_missing", column=col.name),
                            col.name, 1.0))
        return alerts
    if col.missing_pct >= cfg.critical_missing_threshold and col.missing:
        alerts.append(Alert("critical", "HIGH_MISSING",
                            cfg.t("alert_high_missing", column=col.name,
                                  pct=fmt_pct(col.missing_pct)),
                            col.name, col.missing_pct))
    elif col.missing_pct >= cfg.high_missing_threshold and col.missing:
        alerts.append(Alert("warning", "HIGH_MISSING",
                            cfg.t("alert_high_missing", column=col.name,
                                  pct=fmt_pct(col.missing_pct)),
                            col.name, col.missing_pct))
    if col.is_constant:
        alerts.append(Alert("warning", "CONSTANT_COLUMN",
                            cfg.t("alert_constant", column=col.name), col.name))
    elif (col.count >= 20 and col.unique_pct >= cfg.high_cardinality_ratio
          and col.dtype == "string"):
        alerts.append(Alert("info", "HIGH_CARDINALITY",
                            cfg.t("alert_high_cardinality", column=col.name,
                                  unique=fmt_int(col.unique)),
                            col.name, col.unique_pct))
    if col.is_numeric and col.count > 1 and col.std == 0 and not col.is_constant:
        alerts.append(Alert("warning", "ZERO_VARIANCE",
                            cfg.t("alert_zero_variance", column=col.name), col.name))
    if col.skewness is not None and abs(col.skewness) >= cfg.skewness_threshold:
        alerts.append(Alert("warning", "HIGH_SKEWNESS",
                            cfg.t("alert_skewed", column=col.name,
                                  value=fmt_number(col.skewness, 2)),
                            col.name, col.skewness))
    return alerts


def detect_dataset_alerts(profile: DatasetProfile,
                          config: Optional[ReportConfig] = None) -> list[Alert]:
    """Dataset-level alerts (empty, duplicates, strong correlations)."""
    cfg = config or ReportConfig()
    alerts: list[Alert] = []
    if profile.row_count == 0:
        alerts.append(Alert("critical", "EMPTY_DATASET",
                            cfg.t("alert_empty_dataset")))
    if profile.duplicate_rows:
        alerts.append(Alert("warning", "DUPLICATE_ROWS",
                            cfg.t("alert_duplicates",
                                  count=fmt_int(profile.duplicate_rows)),
                            value=float(profile.duplicate_rows)))
    for corr in profile.correlations:
        if abs(corr.coefficient) >= cfg.strong_correlation_threshold:
            alerts.append(Alert(
                "info", "STRONG_CORRELATION",
                cfg.t("alert_strong_correlation", a=corr.column_a,
                      b=corr.column_b, r=fmt_number(corr.coefficient, 3)),
                value=corr.coefficient))
    return alerts


def detect_alerts(profile: DatasetProfile,
                  config: Optional[ReportConfig] = None) -> list[Alert]:
    """Recompute every alert (dataset + columns) from scratch."""
    cfg = config or ReportConfig()
    out = detect_dataset_alerts(profile, cfg)
    for col in profile.columns:
        out.extend(detect_column_alerts(col, cfg))
    return out


# ---------------------------------------------------------------------------
# Generic table rendering
# ---------------------------------------------------------------------------
def _cell_text(value: Any, places: int) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return fmt_number(value, places)
    if isinstance(value, int):
        return fmt_int(value)
    return str(value)


def render_table_html(headers: Sequence[Any], rows: Sequence[Sequence[Any]],
                      caption: str = "", alignments: Optional[Sequence[str]] = None,
                      decimal_places: int = 4, css_class: str = "data-table",
                      first_col_header: bool = False) -> str:
    """Render an escaped, zebra-striped HTML table.

    ``alignments`` entries are ``"left"``/``"center"``/``"right"`` per
    column; by default numeric cells are right-aligned automatically.
    An empty ``rows`` renders a single "no data" row spanning all columns.
    """
    aligns = list(alignments or [])
    parts: list[str] = [f'<table class="{escape_html(css_class)}">']
    if caption:
        parts.append(f"<caption>{escape_html(caption)}</caption>")
    parts.append("<thead><tr>")
    for i, header in enumerate(headers):
        align = aligns[i] if i < len(aligns) else "left"
        parts.append(f'<th scope="col" class="align-{escape_html(align)}">'
                     f"{escape_html(header)}</th>")
    parts.append("</tr></thead><tbody>")
    if not rows:
        span = max(len(headers), 1)
        parts.append(f'<tr><td colspan="{span}" class="empty">—</td></tr>')
    for row in rows:
        parts.append("<tr>")
        for i, value in enumerate(row):
            if i < len(aligns):
                align = aligns[i]
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                align = "right"
            else:
                align = "left"
            tag = "th" if (first_col_header and i == 0) else "td"
            scope = ' scope="row"' if tag == "th" else ""
            parts.append(f'<{tag}{scope} class="align-{align}">'
                         f"{escape_html(_cell_text(value, decimal_places))}</{tag}>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def render_table_markdown(headers: Sequence[Any], rows: Sequence[Sequence[Any]],
                          alignments: Optional[Sequence[str]] = None,
                          decimal_places: int = 4) -> str:
    """Render a GitHub-flavoured Markdown table (cells escaped)."""
    aligns = list(alignments or [])
    header_cells = [escape_markdown(h) for h in headers]
    separators = []
    for i in range(len(headers)):
        align = aligns[i] if i < len(aligns) else "left"
        separators.append({"right": "---:", "center": ":---:"}.get(align, ":---"))
    lines = ["| " + " | ".join(header_cells) + " |",
             "| " + " | ".join(separators) + " |"]
    for row in rows:
        cells = [escape_markdown(_cell_text(v, decimal_places)) for v in row]
        # Pad / trim ragged rows so the table stays rectangular.
        cells = (cells + [""] * len(headers))[:len(headers)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SVG: placeholders and a dependency-free bar chart
# ---------------------------------------------------------------------------
def generate_placeholder_svg(title: str, width: int = 640, height: int = 360,
                             language: str = "en") -> str:
    """A valid standalone SVG placeholder (dashed box + centred label)."""
    width, height = max(int(width), 40), max(int(height), 40)
    label = escape_html(title or translate("placeholder", language))
    sub = escape_html(f"{width} × {height}")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{label}" class="chart-placeholder">'
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="8" '
        f'fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="8 6"/>'
        f'<line x1="0" y1="0" x2="{width}" y2="{height}" stroke="#e2e8f0" stroke-width="1"/>'
        f'<line x1="{width}" y1="0" x2="0" y2="{height}" stroke="#e2e8f0" stroke-width="1"/>'
        f'<text x="{width / 2:.0f}" y="{height / 2 - 6:.0f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="16" fill="#475569">{label}</text>'
        f'<text x="{width / 2:.0f}" y="{height / 2 + 18:.0f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" fill="#94a3b8">{sub}</text>'
        f"</svg>"
    )


def svg_bar_chart(data: Mapping[str, float], title: str = "",
                  width: int = 640, height: int = 360,
                  color: str = "#2563eb") -> str:
    """A simple vertical SVG bar chart from ``{label: value}``.

    Negative values are drawn below the axis.  Labels are escaped and
    truncated to 18 characters; an empty mapping yields a placeholder.
    """
    if not data:
        return generate_placeholder_svg(title or "No data", width, height)
    width, height = max(int(width), 120), max(int(height), 120)
    items = [(str(k), float(v)) for k, v in data.items() if math.isfinite(float(v))]
    if not items:
        return generate_placeholder_svg(title or "No data", width, height)
    pad_left, pad_right, pad_top, pad_bottom = 48, 16, 36, 44
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    v_max = max([v for _, v in items] + [0.0])
    v_min = min([v for _, v in items] + [0.0])
    span = (v_max - v_min) or 1.0
    zero_y = pad_top + plot_h * (v_max / span)
    slot = plot_w / len(items)
    bar_w = max(slot * 0.62, 2.0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape_html(title)}" class="chart-svg">'
    ]
    if title:
        parts.append(f'<text x="{width / 2:.0f}" y="22" text-anchor="middle" '
                     f'font-family="sans-serif" font-size="15" font-weight="600" '
                     f'fill="#0f172a">{escape_html(title)}</text>')
    parts.append(f'<line x1="{pad_left}" y1="{zero_y:.1f}" x2="{width - pad_right}" '
                 f'y2="{zero_y:.1f}" stroke="#94a3b8" stroke-width="1"/>')
    for i, (label, value) in enumerate(items):
        x = pad_left + i * slot + (slot - bar_w) / 2
        bar_h = abs(value) / span * plot_h
        y = zero_y - bar_h if value >= 0 else zero_y
        short = label if len(label) <= 18 else label[:17] + "…"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
                     f'height="{max(bar_h, 1.0):.1f}" rx="3" fill="{escape_html(color)}">'
                     f"<title>{escape_html(label)}: {escape_html(fmt_number(value, 2))}</title></rect>")
        value_y = (y - 5) if value >= 0 else (y + bar_h + 14)
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{value_y:.1f}" text-anchor="middle" '
                     f'font-family="sans-serif" font-size="11" fill="#334155">'
                     f"{escape_html(fmt_number(value, 2))}</text>")
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{height - pad_bottom + 18:.1f}" '
                     f'text-anchor="middle" font-family="sans-serif" font-size="11" '
                     f'fill="#475569">{escape_html(short)}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# CSS (screen + PDF-ready print)
# ---------------------------------------------------------------------------
def _base_css(config: ReportConfig) -> str:
    """Embedded stylesheet. Logical properties keep RTL correct for free."""
    if config.theme == "dark":
        bg, surface, text, muted, border = "#0f172a", "#1e293b", "#e2e8f0", "#94a3b8", "#334155"
        head_bg, zebra = "#0b1220", "#16213a"
    else:
        bg, surface, text, muted, border = "#f1f5f9", "#ffffff", "#0f172a", "#64748b", "#e2e8f0"
        head_bg, zebra = "#f8fafc", "#f8fafc"
    font = ("'Segoe UI', Tahoma, 'Noto Naskh Arabic', Arial, sans-serif"
            if config.language == "ar"
            else "'Segoe UI', Roboto, Helvetica, Arial, sans-serif")
    return f"""
:root {{ --bg:{bg}; --surface:{surface}; --text:{text}; --muted:{muted};
  --border:{border}; --head:{head_bg}; --zebra:{zebra}; --accent:#2563eb;
  --ok:#16a34a; --warn:#d97706; --crit:#dc2626; --info:#0284c7; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--text);
  font-family:{font}; line-height:1.55; font-size:15px; }}
.report {{ max-width:1100px; margin:0 auto; }}
header.report-header {{ background:var(--surface); border:1px solid var(--border);
  border-radius:14px; padding:28px 32px; margin-bottom:20px; }}
header.report-header h1 {{ margin:0 0 6px; font-size:28px; line-height:1.25; }}
.subtitle {{ color:var(--muted); margin:0 0 14px; font-size:16px; }}
.meta {{ display:flex; flex-wrap:wrap; gap:8px 28px; color:var(--muted);
  font-size:13px; border-top:1px solid var(--border); padding-top:12px; }}
.meta b {{ color:var(--text); font-weight:600; }}
nav.toc {{ background:var(--surface); border:1px solid var(--border);
  border-radius:14px; padding:16px 24px; margin-bottom:20px; }}
nav.toc h2 {{ font-size:15px; margin:0 0 8px; text-transform:uppercase;
  letter-spacing:.04em; color:var(--muted); }}
nav.toc ul {{ margin:0; padding-inline-start:20px; }}
nav.toc a {{ color:var(--accent); text-decoration:none; }}
nav.toc a:hover {{ text-decoration:underline; }}
section.card {{ background:var(--surface); border:1px solid var(--border);
  border-radius:14px; padding:24px 28px; margin-bottom:20px; }}
section.card > h2 {{ margin:0 0 16px; font-size:21px;
  border-bottom:2px solid var(--accent); padding-bottom:8px; }}
section.card h3 {{ margin:20px 0 8px; font-size:16px; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:14px; margin-bottom:18px; }}
.kpi {{ border:1px solid var(--border); border-radius:12px; padding:16px;
  text-align:center; background:var(--head); }}
.kpi .kpi-value {{ display:block; font-size:26px; font-weight:700;
  font-variant-numeric:tabular-nums; }}
.kpi .kpi-label {{ display:block; color:var(--muted); font-size:13px; margin-top:4px; }}
.table-wrap {{ overflow-x:auto; }}
table.data-table {{ width:100%; border-collapse:collapse; font-size:14px;
  font-variant-numeric:tabular-nums; }}
table.data-table caption {{ caption-side:top; text-align:start; font-weight:600;
  padding:6px 0; }}
table.data-table th, table.data-table td {{ border:1px solid var(--border);
  padding:8px 10px; vertical-align:top; }}
table.data-table thead th {{ background:var(--head); font-weight:600; }}
table.data-table tbody tr:nth-child(even) {{ background:var(--zebra); }}
.align-left {{ text-align:left; }} .align-right {{ text-align:right; }}
.align-center {{ text-align:center; }}
[dir="rtl"] .align-left {{ text-align:right; }}
[dir="rtl"] .align-right {{ text-align:left; }}
td.empty, p.empty {{ color:var(--muted); text-align:center; padding:18px; }}
.badge {{ display:inline-block; padding:1px 9px; border-radius:999px;
  font-size:12px; font-weight:600; color:#fff; background:var(--muted); }}
.badge-integer,.badge-float,.badge-numeric {{ background:var(--accent); }}
.badge-string {{ background:#7c3aed; }} .badge-boolean {{ background:#0891b2; }}
.badge-empty {{ background:#94a3b8; }}
.badge-info {{ background:var(--info); }} .badge-warning {{ background:var(--warn); }}
.badge-critical {{ background:var(--crit); }}
.bar {{ background:var(--border); border-radius:999px; height:10px;
  min-width:90px; overflow:hidden; }}
.bar > span {{ display:block; height:100%; background:var(--warn);
  border-radius:999px; }}
.bar.ok > span {{ background:var(--ok); }} .bar.crit > span {{ background:var(--crit); }}
.alert {{ border-inline-start:5px solid var(--info); background:var(--head);
  border-radius:8px; padding:12px 16px; margin:10px 0; }}
.alert-warning {{ border-inline-start-color:var(--warn); }}
.alert-critical {{ border-inline-start-color:var(--crit); }}
.alert .alert-code {{ font-family:ui-monospace,Consolas,monospace;
  font-size:12px; color:var(--muted); margin-inline-start:8px; }}
.corr-cell {{ text-align:center; font-variant-numeric:tabular-nums; }}
figure.chart {{ margin:16px 0; text-align:center; }}
figure.chart svg {{ max-width:100%; height:auto; }}
figure.chart figcaption {{ color:var(--muted); font-size:13px; margin-top:6px; }}
details.column-detail {{ border:1px solid var(--border); border-radius:10px;
  padding:12px 16px; margin:10px 0; }}
details.column-detail summary {{ cursor:pointer; font-weight:600; }}
.top-values {{ margin:6px 0; padding-inline-start:20px; }}
footer.report-footer {{ color:var(--muted); font-size:13px; text-align:center;
  padding:10px 0 24px; }}
.num {{ direction:ltr; unicode-bidi:embed; font-variant-numeric:tabular-nums; }}
@media (max-width:640px) {{ body {{ padding:12px; }}
  header.report-header, section.card {{ padding:18px; }}
  header.report-header h1 {{ font-size:22px; }} }}
""".strip()


def _print_css(config: ReportConfig) -> str:
    """PDF-ready print rules (browser "Save as PDF" / WeasyPrint / wkhtml)."""
    footer = escape_html(config.footer_text or config.t("footer_note"))
    return f"""
@page {{ size:A4; margin:18mm 15mm 20mm 15mm;
  @bottom-center {{ content:"{footer}"; font-size:9pt; color:#64748b; }}
  @bottom-right {{ content:"{config.t('page')} " counter(page)
    " {config.t('of')} " counter(pages); font-size:9pt; color:#64748b; }} }}
@media print {{
  * {{ -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
  body {{ background:#fff !important; color:#000; padding:0; font-size:11pt; }}
  .report {{ max-width:none; }}
  nav.toc {{ page-break-after:always; }}
  header.report-header, section.card {{ border:none; border-radius:0;
    box-shadow:none; padding:0 0 14pt; margin-bottom:14pt; }}
  section.card > h2 {{ page-break-after:avoid; }}
  table.data-table, .kpi, .alert, figure.chart, details.column-detail {{
    page-break-inside:avoid; break-inside:avoid; }}
  table.data-table thead {{ display:table-header-group; }}
  table.data-table tr {{ page-break-inside:avoid; break-inside:avoid; }}
  a {{ color:#000; text-decoration:none; }}
  .table-wrap {{ overflow:visible; }}
  details.column-detail {{ border:1px solid #ccc; }}
  footer.report-footer {{ page-break-before:avoid; }}
}}
""".strip()


# ---------------------------------------------------------------------------
# Report generator
# ---------------------------------------------------------------------------
class ReportGenerator:
    """Render a :class:`DatasetProfile` as HTML, Markdown or JSON."""

    def __init__(self, config: Optional[ReportConfig] = None) -> None:
        self.config = config or ReportConfig()

    # -- small helpers ------------------------------------------------------
    def _num(self, value: Optional[float]) -> str:
        """Formatted number wrapped so it stays LTR inside RTL text."""
        return f'<span class="num">{escape_html(fmt_number(value, self.config.decimal_places))}</span>'

    def _pct(self, fraction: Optional[float]) -> str:
        return f'<span class="num">{escape_html(fmt_pct(fraction))}</span>'

    def _section(self, section_id: str, title_key: str, body: str) -> str:
        return (f'<section class="card" id="{escape_html(section_id)}">'
                f"<h2>{escape_html(self.config.t(title_key))}</h2>{body}</section>")

    # -- HTML sections ------------------------------------------------------
    def _overview_html(self, profile: DatasetProfile) -> str:
        cfg = self.config
        kpis = [
            (fmt_int(profile.row_count), cfg.t("rows")),
            (fmt_int(profile.column_count), cfg.t("column_count")),
            (fmt_int(profile.total_cells), cfg.t("cells")),
            (fmt_pct(profile.missing_pct), cfg.t("missing_cells")),
            (fmt_pct(profile.completeness), cfg.t("completeness")),
            (fmt_int(profile.duplicate_rows), cfg.t("duplicate_rows")),
        ]
        kpi_html = "".join(
            f'<div class="kpi"><span class="kpi-value num">{escape_html(v)}</span>'
            f'<span class="kpi-label">{escape_html(label)}</span></div>'
            for v, label in kpis)
        rows = [
            [cfg.t("dataset"), profile.name],
            [cfg.t("rows"), profile.row_count],
            [cfg.t("column_count"), profile.column_count],
            [cfg.t("cells"), profile.total_cells],
            [cfg.t("missing_cells"),
             f"{fmt_int(profile.missing_cells)} ({fmt_pct(profile.missing_pct)})"],
            [cfg.t("duplicate_rows"), profile.duplicate_rows],
            [cfg.t("memory"), fmt_bytes(profile.memory_bytes)],
        ]
        if profile.source:
            rows.append(["Source" if cfg.language == "en" else "المصدر", profile.source])
        table = render_table_html(["", ""], rows, first_col_header=True,
                                  decimal_places=cfg.decimal_places)
        # Drop the empty header row visually by keeping it (screen readers).
        breakdown = ""
        if profile.type_breakdown:
            breakdown = (f"<h3>{escape_html(cfg.t('type_breakdown'))}</h3>"
                         + render_table_html(
                             [cfg.t("type"), cfg.t("column_count"), cfg.t("share")],
                             [[dtype, count,
                               fmt_pct(count / profile.column_count)
                               if profile.column_count else "—"]
                              for dtype, count in profile.type_breakdown.items()],
                             alignments=["left", "right", "right"]))
        return self._section("overview", "overview",
                             f'<div class="kpis">{kpi_html}</div>'
                             f'<div class="table-wrap">{table}</div>{breakdown}')

    def _columns_html(self, profile: DatasetProfile) -> str:
        cfg = self.config
        if not profile.columns:
            return self._section("columns", "columns",
                                 f'<p class="empty">{escape_html(cfg.t("no_columns"))}</p>')
        headers = [cfg.t("column"), cfg.t("type"), cfg.t("count"),
                   cfg.t("missing_col"), cfg.t("unique"), cfg.t("mean"),
                   cfg.t("median"), cfg.t("std"), cfg.t("min"), cfg.t("max")]
        rows = []
        for col in profile.columns:
            rows.append([
                col.name, col.dtype, col.count,
                f"{fmt_int(col.missing)} ({fmt_pct(col.missing_pct)})",
                col.unique,
                fmt_number(col.mean, cfg.decimal_places),
                fmt_number(col.median, cfg.decimal_places),
                fmt_number(col.std, cfg.decimal_places),
                fmt_number(col.minimum, cfg.decimal_places),
                fmt_number(col.maximum, cfg.decimal_places),
            ])
        summary = render_table_html(
            headers, rows,
            alignments=["left", "center", "right", "right", "right",
                        "right", "right", "right", "right", "right"])
        details = "".join(self._column_detail_html(col) for col in profile.columns)
        return self._section("columns", "columns",
                             f'<div class="table-wrap">{summary}</div>{details}')

    def _column_detail_html(self, col: ColumnProfile) -> str:
        cfg = self.config
        stats: list[list[Any]] = [
            [cfg.t("type"), col.dtype],
            [cfg.t("count"), col.count],
            [cfg.t("missing_col"),
             f"{fmt_int(col.missing)} ({fmt_pct(col.missing_pct)})"],
            [cfg.t("unique"),
             f"{fmt_int(col.unique)} ({fmt_pct(col.unique_pct)})"],
            [cfg.t("completeness"), fmt_pct(col.completeness)],
        ]
        if col.is_numeric:
            for key, value in (("mean", col.mean), ("median", col.median),
                               ("std", col.std), ("min", col.minimum),
                               ("q1", col.q1), ("q3", col.q3),
                               ("iqr", col.iqr), ("max", col.maximum),
                               ("skewness", col.skewness),
                               ("kurtosis", col.kurtosis)):
                stats.append([cfg.t(key), fmt_number(value, cfg.decimal_places)])
        body = render_table_html(["", ""], stats, first_col_header=True)
        if col.top_values:
            items = "".join(
                f"<li><bdi>{escape_html(v)}</bdi> — "
                f'<span class="num">{fmt_int(c)}</span> '
                f"({escape_html(fmt_pct(c / col.count if col.count else 0))})</li>"
                for v, c in col.top_values[:cfg.max_top_values])
            body += (f"<h3>{escape_html(cfg.t('top_values'))}</h3>"
                     f'<ul class="top-values">{items}</ul>')
        if col.sample_values:
            samples = ", ".join(str(v) for v in col.sample_values[:cfg.max_sample_values])
            body += (f"<p><b>{escape_html(cfg.t('sample_values'))}:</b> "
                     f"<bdi>{escape_html(samples)}</bdi></p>")
        badge = (f'<span class="badge badge-{escape_html(col.dtype)}">'
                 f"{escape_html(col.dtype)}</span>")
        return (f'<details class="column-detail" id="col-{_slugify(col.name)}">'
                f"<summary><bdi>{escape_html(col.name)}</bdi> {badge}</summary>"
                f'<div class="table-wrap">{body}</div></details>')

    def _missing_html(self, profile: DatasetProfile) -> str:
        cfg = self.config
        if not profile.columns:
            body = f'<p class="empty">{escape_html(cfg.t("no_columns"))}</p>'
            return self._section("missing", "missing", body)
        if profile.missing_cells == 0:
            body = f'<p class="empty">{escape_html(cfg.t("no_missing"))}</p>'
            return self._section("missing", "missing", body)
        ordered = sorted(profile.columns, key=lambda c: c.missing_pct, reverse=True)
        rows_html = []
        for col in ordered:
            pct = col.missing_pct
            bar_class = "crit" if pct >= cfg.critical_missing_threshold else (
                "" if pct >= cfg.high_missing_threshold else "ok")
            width = max(min(pct * 100, 100.0), 0.0)
            rows_html.append(
                f"<tr><th scope=\"row\" class=\"align-left\"><bdi>{escape_html(col.name)}</bdi></th>"
                f'<td class="align-right num">{fmt_int(col.missing)}</td>'
                f'<td class="align-right num">{fmt_pct(pct)}</td>'
                f'<td class="align-right num">{fmt_pct(col.completeness)}</td>'
                f'<td><div class="bar {bar_class}" role="progressbar" '
                f'aria-valuenow="{pct * 100:.1f}" aria-valuemin="0" aria-valuemax="100" '
                f'aria-label="{escape_html(col.name)}">'
                f'<span style="width:{width:.1f}%"></span></div></td></tr>')
        table = (
            '<table class="data-table"><thead><tr>'
            f'<th scope="col" class="align-left">{escape_html(cfg.t("column"))}</th>'
            f'<th scope="col" class="align-right">{escape_html(cfg.t("missing_col"))}</th>'
            f'<th scope="col" class="align-right">{escape_html(cfg.t("share"))}</th>'
            f'<th scope="col" class="align-right">{escape_html(cfg.t("completeness"))}</th>'
            "<th scope=\"col\"></th></tr></thead><tbody>"
            + "".join(rows_html) + "</tbody></table>")
        return self._section("missing", "missing",
                             f'<div class="table-wrap">{table}</div>')

    def _correlations_html(self, profile: DatasetProfile) -> str:
        cfg = self.config
        if not profile.correlations:
            body = f'<p class="empty">{escape_html(cfg.t("no_correlations"))}</p>'
            return self._section("correlations", "correlations", body)
        ordered = profile.sorted_correlations()[:cfg.max_correlation_rows]
        rows = [[f"{c.column_a} ↔ {c.column_b}",
                 fmt_number(c.coefficient, 3), c.method,
                 f"{cfg.t(c.strength)} ({cfg.t(c.direction_label)})"]
                for c in ordered]
        table = render_table_html(
            [cfg.t("pair"), cfg.t("coefficient"), cfg.t("method"), cfg.t("strength")],
            rows, alignments=["left", "right", "center", "left"])
        matrix = self._correlation_matrix_html(profile)
        return self._section("correlations", "correlations",
                             f'<div class="table-wrap">{table}</div>{matrix}')

    def _correlation_matrix_html(self, profile: DatasetProfile) -> str:
        """Colour-coded square matrix over the numeric columns involved."""
        cfg = self.config
        names: list[str] = []
        for corr in profile.correlations:
            for name in (corr.column_a, corr.column_b):
                if name not in names:
                    names.append(name)
        if len(names) < 2 or len(names) > 30:
            return ""
        lookup = {(c.column_a, c.column_b): c.coefficient
                  for c in profile.correlations}
        lookup.update({(b, a): v for (a, b), v in list(lookup.items())})
        head = "".join(f'<th scope="col" class="corr-cell"><bdi>{escape_html(n)}</bdi></th>'
                       for n in names)
        body_rows = []
        for a in names:
            cells = [f'<th scope="row" class="align-left"><bdi>{escape_html(a)}</bdi></th>']
            for b in names:
                if a == b:
                    cells.append('<td class="corr-cell" style="background:#2563eb;color:#fff">1.00</td>')
                    continue
                value = lookup.get((a, b))
                if value is None:
                    cells.append('<td class="corr-cell">—</td>')
                    continue
                # Blue intensity for positive, red for negative.
                alpha = min(abs(value), 1.0) * 0.75
                rgb = "37,99,235" if value >= 0 else "220,38,38"
                cells.append(
                    f'<td class="corr-cell" style="background:rgba({rgb},{alpha:.2f})">'
                    f"{value:.2f}</td>")
            body_rows.append("<tr>" + "".join(cells) + "</tr>")
        return (f"<h3>{escape_html(cfg.t('correlations'))} — "
                f"{escape_html(cfg.t('coefficient'))}</h3>"
                f'<div class="table-wrap"><table class="data-table">'
                f"<thead><tr><th></th>{head}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table></div>")

    def _alerts_html(self, profile: DatasetProfile) -> str:
        cfg = self.config
        alerts = profile.all_alerts
        if not alerts:
            body = f'<p class="empty">{escape_html(cfg.t("no_alerts"))}</p>'
            return self._section("alerts", "alerts", body)
        order = {"critical": 0, "warning": 1, "info": 2}
        alerts = sorted(alerts, key=lambda a: order.get(a.level, 3))
        cards = "".join(
            f'<div class="alert alert-{escape_html(a.level)}" role="alert">'
            f'<span class="badge badge-{escape_html(a.level)}">'
            f"{escape_html(a.level)}</span>"
            f'<span class="alert-code">{escape_html(a.code)}</span>'
            f"<p>{escape_html(a.message)}</p></div>"
            for a in alerts)
        return self._section("alerts", "alerts", cards)

    def _charts_html(self, charts: Sequence[ChartPlaceholder]) -> str:
        if not charts:
            return ""
        body = "".join(c.render_html(self.config.language) for c in charts)
        return self._section("charts", "charts", body)

    # -- public HTML --------------------------------------------------------
    def generate_html(self, profile: DatasetProfile,
                      charts: Optional[Sequence[ChartPlaceholder]] = None) -> str:
        """A complete, self-contained HTML document for ``profile``."""
        cfg = self.config
        charts = list(charts or [])
        title = cfg.title or cfg.t("report")
        dataset_label = cfg.dataset_name or profile.name
        meta_items = [
            (cfg.t("dataset"), dataset_label),
            (cfg.t("generated_at"), cfg.timestamp()),
        ]
        if cfg.author:
            meta_items.append((cfg.t("author"), cfg.author))
        meta = "".join(
            f"<span>{escape_html(k)}: <b><bdi>{escape_html(v)}</bdi></b></span>"
            for k, v in meta_items)
        subtitle = (f'<p class="subtitle">{escape_html(cfg.subtitle)}</p>'
                    if cfg.subtitle else "")

        toc_entries: list[tuple[str, str]] = []
        sections: list[str] = []
        plan = [
            (cfg.show_overview, "overview", "overview",
             lambda: self._overview_html(profile)),
            (cfg.show_columns, "columns", "columns",
             lambda: self._columns_html(profile)),
            (cfg.show_missing, "missing", "missing",
             lambda: self._missing_html(profile)),
            (cfg.show_correlations, "correlations", "correlations",
             lambda: self._correlations_html(profile)),
            (cfg.show_alerts, "alerts", "alerts",
             lambda: self._alerts_html(profile)),
            (cfg.show_charts and bool(charts), "charts", "charts",
             lambda: self._charts_html(charts)),
        ]
        for enabled, section_id, label_key, builder in plan:
            if enabled:
                toc_entries.append((section_id, cfg.t(label_key)))
                sections.append(builder())
        toc = ""
        if cfg.show_toc and toc_entries:
            items = "".join(
                f'<li><a href="#{escape_html(sid)}">{escape_html(label)}</a></li>'
                for sid, label in toc_entries)
            toc = (f'<nav class="toc"><h2>{escape_html(cfg.t("contents"))}</h2>'
                   f"<ul>{items}</ul></nav>")
        css = _base_css(cfg)
        if cfg.include_print_css:
            css += "\n" + _print_css(cfg)
        if cfg.custom_css:
            css += "\n/* custom */\n" + cfg.custom_css  # trusted input
        footer = escape_html(cfg.footer_text or cfg.t("footer_note"))
        return (
            "<!DOCTYPE html>\n"
            f'<html lang="{escape_html(cfg.language)}" dir="{cfg.direction}">\n'
            "<head>\n<meta charset=\"utf-8\">\n"
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{escape_html(title)}</title>\n"
            f'<meta name="generator" content="report_gen {__version__}">\n'
            f"<style>\n{css}\n</style>\n</head>\n<body>\n"
            '<main class="report">\n'
            f'<header class="report-header"><h1>{escape_html(title)}</h1>'
            f"{subtitle}<div class=\"meta\">{meta}</div></header>\n"
            f"{toc}\n" + "\n".join(sections) + "\n"
            f'<footer class="report-footer">{footer}</footer>\n'
            "</main>\n</body>\n</html>\n"
        )

    # -- Markdown -----------------------------------------------------------
    def generate_markdown(self, profile: DatasetProfile,
                          charts: Optional[Sequence[ChartPlaceholder]] = None) -> str:
        """GitHub-flavoured Markdown export of the same report sections."""
        cfg = self.config
        charts = list(charts or [])
        title = cfg.title or cfg.t("report")
        lines: list[str] = [f"# {escape_markdown(title)}", ""]
        if cfg.subtitle:
            lines += [f"_{escape_markdown(cfg.subtitle)}_", ""]
        if cfg.language == "ar":
            # Hint for renderers that honour raw HTML direction.
            lines += ['<div dir="rtl" lang="ar">', ""]
        meta = [[cfg.t("dataset"), cfg.dataset_name or profile.name],
                [cfg.t("generated_at"), cfg.timestamp()]]
        if cfg.author:
            meta.append([cfg.t("author"), cfg.author])
        lines += [render_table_markdown(["", ""], meta), ""]

        if cfg.show_overview:
            lines += [f"## {cfg.t('overview')}", ""]
            rows = [
                [cfg.t("rows"), profile.row_count],
                [cfg.t("column_count"), profile.column_count],
                [cfg.t("cells"), profile.total_cells],
                [cfg.t("missing_cells"),
                 f"{fmt_int(profile.missing_cells)} ({fmt_pct(profile.missing_pct)})"],
                [cfg.t("completeness"), fmt_pct(profile.completeness)],
                [cfg.t("duplicate_rows"), profile.duplicate_rows],
                [cfg.t("memory"), fmt_bytes(profile.memory_bytes)],
            ]
            lines += [render_table_markdown(["", ""], rows,
                                            alignments=["left", "right"]), ""]
            if profile.type_breakdown:
                lines += [f"### {cfg.t('type_breakdown')}", "",
                          render_table_markdown(
                              [cfg.t("type"), cfg.t("column_count"), cfg.t("share")],
                              [[d, c, fmt_pct(c / profile.column_count)
                                if profile.column_count else "—"]
                               for d, c in profile.type_breakdown.items()],
                              alignments=["left", "right", "right"]), ""]

        if cfg.show_columns:
            lines += [f"## {cfg.t('columns')}", ""]
            if not profile.columns:
                lines += [cfg.t("no_columns"), ""]
            else:
                headers = [cfg.t("column"), cfg.t("type"), cfg.t("count"),
                           cfg.t("missing_col"), cfg.t("unique"), cfg.t("mean"),
                           cfg.t("median"), cfg.t("std"), cfg.t("min"), cfg.t("max")]
                rows = [[col.name, col.dtype, col.count,
                         f"{fmt_int(col.missing)} ({fmt_pct(col.missing_pct)})",
                         col.unique,
                         fmt_number(col.mean, cfg.decimal_places),
                         fmt_number(col.median, cfg.decimal_places),
                         fmt_number(col.std, cfg.decimal_places),
                         fmt_number(col.minimum, cfg.decimal_places),
                         fmt_number(col.maximum, cfg.decimal_places)]
                        for col in profile.columns]
                lines += [render_table_markdown(
                    headers, rows,
                    alignments=["left", "center"] + ["right"] * 8), ""]
                for col in profile.columns:
                    lines += [f"### {escape_markdown(col.name)}", ""]
                    detail: list[list[Any]] = [
                        [cfg.t("type"), col.dtype],
                        [cfg.t("count"), col.count],
                        [cfg.t("missing_col"),
                         f"{fmt_int(col.missing)} ({fmt_pct(col.missing_pct)})"],
                        [cfg.t("unique"),
                         f"{fmt_int(col.unique)} ({fmt_pct(col.unique_pct)})"],
                    ]
                    if col.is_numeric:
                        for key, value in (("mean", col.mean), ("median", col.median),
                                           ("std", col.std), ("min", col.minimum),
                                           ("q1", col.q1), ("q3", col.q3),
                                           ("iqr", col.iqr), ("max", col.maximum),
                                           ("skewness", col.skewness),
                                           ("kurtosis", col.kurtosis)):
                            detail.append([cfg.t(key),
                                           fmt_number(value, cfg.decimal_places)])
                    lines += [render_table_markdown(["", ""], detail,
                                                    alignments=["left", "right"]), ""]
                    if col.top_values:
                        lines += [f"**{cfg.t('top_values')}**", "",
                                  render_table_markdown(
                                      [cfg.t("value"), cfg.t("frequency"),
                                       cfg.t("share")],
                                      [[v, c, fmt_pct(c / col.count if col.count else 0)]
                                       for v, c in col.top_values[:cfg.max_top_values]],
                                      alignments=["left", "right", "right"]), ""]

        if cfg.show_missing:
            lines += [f"## {cfg.t('missing')}", ""]
            if not profile.columns:
                lines += [cfg.t("no_columns"), ""]
            elif profile.missing_cells == 0:
                lines += [cfg.t("no_missing"), ""]
            else:
                ordered = sorted(profile.columns,
                                 key=lambda c: c.missing_pct, reverse=True)
                lines += [render_table_markdown(
                    [cfg.t("column"), cfg.t("missing_col"), cfg.t("share"),
                     cfg.t("completeness")],
                    [[c.name, c.missing, fmt_pct(c.missing_pct),
                      fmt_pct(c.completeness)] for c in ordered],
                    alignments=["left", "right", "right", "right"]), ""]

        if cfg.show_correlations:
            lines += [f"## {cfg.t('correlations')}", ""]
            if not profile.correlations:
                lines += [cfg.t("no_correlations"), ""]
            else:
                ordered = profile.sorted_correlations()[:cfg.max_correlation_rows]
                lines += [render_table_markdown(
                    [cfg.t("pair"), cfg.t("coefficient"), cfg.t("method"),
                     cfg.t("strength")],
                    [[f"{c.column_a} ↔ {c.column_b}",
                      fmt_number(c.coefficient, 3), c.method,
                      f"{cfg.t(c.strength)} ({cfg.t(c.direction_label)})"]
                     for c in ordered],
                    alignments=["left", "right", "center", "left"]), ""]

        if cfg.show_alerts:
            lines += [f"## {cfg.t('alerts')}", ""]
            alerts = profile.all_alerts
            if not alerts:
                lines += [cfg.t("no_alerts"), ""]
            else:
                order = {"critical": 0, "warning": 1, "info": 2}
                alerts = sorted(alerts, key=lambda a: order.get(a.level, 3))
                icons = {"critical": "🔴", "warning": "🟠", "info": "🔵"}
                lines += [render_table_markdown(
                    [cfg.t("level"), cfg.t("code"), cfg.t("column"),
                     cfg.t("message")],
                    [[f"{icons.get(a.level, '')} {a.level}", a.code,
                      a.column or "—", a.message] for a in alerts],
                    alignments=["left", "left", "left", "left"]), ""]

        if cfg.show_charts and charts:
            lines += [f"## {cfg.t('charts')}", ""]
            for chart in charts:
                lines += [chart.render_markdown(cfg.language), ""]

        lines += ["---", "", f"_{escape_markdown(cfg.footer_text or cfg.t('footer_note'))}_", ""]
        if cfg.language == "ar":
            lines += ["</div>", ""]
        return "\n".join(lines)

    # -- JSON ---------------------------------------------------------------
    def generate_json(self, profile: DatasetProfile,
                      charts: Optional[Sequence[ChartPlaceholder]] = None) -> dict[str, Any]:
        """Machine-readable summary dict (safe for ``json.dumps``)."""
        cfg = self.config
        alerts = profile.all_alerts
        return {
            "report": {
                "title": cfg.title or cfg.t("report"),
                "subtitle": cfg.subtitle,
                "language": cfg.language,
                "direction": cfg.direction,
                "author": cfg.author,
                "generated_at": cfg.timestamp(),
                "generator": f"report_gen {__version__}",
            },
            "dataset": profile.to_dict(),
            "alert_counts": {
                level: sum(1 for a in alerts if a.level == level)
                for level in ALERT_LEVELS
            },
            "charts": [c.to_dict() for c in (charts or [])],
        }

    def generate_json_string(self, profile: DatasetProfile,
                             charts: Optional[Sequence[ChartPlaceholder]] = None,
                             indent: int = 2) -> str:
        """Pretty-printed JSON summary (Arabic kept unescaped)."""
        return json.dumps(self.generate_json(profile, charts),
                          ensure_ascii=False, indent=indent, allow_nan=False)


# ---------------------------------------------------------------------------
# Convenience one-shot functions
# ---------------------------------------------------------------------------
def generate_html_report(profile: DatasetProfile,
                         config: Optional[ReportConfig] = None,
                         charts: Optional[Sequence[ChartPlaceholder]] = None) -> str:
    """One-shot HTML report without explicitly building a generator."""
    return ReportGenerator(config).generate_html(profile, charts)


def generate_markdown_report(profile: DatasetProfile,
                             config: Optional[ReportConfig] = None,
                             charts: Optional[Sequence[ChartPlaceholder]] = None) -> str:
    """One-shot Markdown report."""
    return ReportGenerator(config).generate_markdown(profile, charts)


def generate_json_summary(profile: DatasetProfile,
                          config: Optional[ReportConfig] = None,
                          charts: Optional[Sequence[ChartPlaceholder]] = None) -> dict[str, Any]:
    """One-shot JSON summary dict."""
    return ReportGenerator(config).generate_json(profile, charts)


if __name__ == "__main__":  # pragma: no cover - manual smoke demo
    demo_rows = [
        {"age": 30, "salary": 5000, "city": "Cairo"},
        {"age": 41, "salary": 7200, "city": "Giza"},
        {"age": None, "salary": 6100, "city": "Cairo"},
        {"age": 35, "salary": 6100, "city": None},
    ]
    demo_profile = profile_dataset(demo_rows, name="demo")
    demo_gen = ReportGenerator(ReportConfig(title="Demo Report"))
    print(demo_gen.generate_markdown(demo_profile))
    print(demo_gen.generate_json_string(demo_profile))
