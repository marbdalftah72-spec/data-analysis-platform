"""viz_svg.py -- Pure-stdlib SVG chart engine, built from scratch.

Module 4/8 of the mega DATA ANALYSIS PLATFORM.

No third-party dependencies: only ``math``, ``statistics``-free hand-rolled
helpers, ``xml.sax.saxutils`` for escaping and ``xml.etree`` for validation.

Chart types
-----------
bar (grouped / stacked / horizontal), line (markers, smoothing, log-y),
scatter (size + colour encoding, trend line), histogram (several binning
rules), boxplot (Tukey, outliers, jittered points), heatmap (colour scale,
annotations, colour-bar), pie / donut, area (stacked), dual-axis
(bar+line or line+line) and faceting / small multiples.

Every chart returns a complete, valid SVG document as a ``str`` and can be
written to disk with :func:`save_svg`.  Marks carry ``<title>`` children and
``data-*`` attributes so a host page can build rich tooltips from the
embedded tooltip data without re-computing anything.

Design notes
------------
* All geometry goes through explicit scale objects (:class:`LinearScale`,
  :class:`LogScale`, :class:`BandScale`) so axes, gridlines and marks can
  never disagree.
* Tick placement uses Heckbert's "nice numbers" algorithm.
* Colour handling is hex/RGB arithmetic: interpolation, lightening,
  darkening, luminance/contrast and generated sequential/diverging ramps.
* Themes are plain data (:class:`Theme`); palettes are named lists.
* Invalid input raises ``ValueError`` with a specific message; degenerate
  input (constant series, single point, all zeros) renders sensibly.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as _ET
from xml.sax.saxutils import escape as _xml_escape, quoteattr as _quoteattr

__all__ = [
    # palettes / themes / colour
    "PALETTES", "THEMES", "Theme", "get_palette", "get_theme",
    "hex_to_rgb", "rgb_to_hex", "interpolate_color", "lighten", "darken",
    "luminance", "contrast_text_color", "sequential_palette",
    "diverging_palette", "color_scale",
    # scales / ticks / formatting
    "LinearScale", "LogScale", "BandScale", "nice_ticks", "nice_number",
    "fmt_num", "fmt_pct", "esc", "quantile", "five_number_summary",
    "mean", "median", "stdev", "histogram_bins", "linear_regression",
    # charts
    "bar_chart", "line_chart", "scatter_chart", "histogram", "boxplot",
    "heatmap", "pie_chart", "donut_chart", "area_chart", "dual_axis_chart",
    "facet_chart", "small_multiples", "sparkline",
    # plumbing
    "save_svg", "validate_svg", "Chart", "CHART_TYPES",
]

Number = float

# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------

PALETTES: Dict[str, List[str]] = {
    # Tableau-10 style categorical
    "default": ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f",
                "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"],
    "vivid": ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
              "#a65628", "#f781bf", "#999999", "#66c2a5", "#fc8d62"],
    "pastel": ["#a6cee3", "#fdbf6f", "#fb9a99", "#b2df8a", "#cab2d6",
               "#ffff99", "#1f78b4", "#33a02c", "#e31a1c", "#6a3d9a"],
    "ocean": ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6",
              "#9ecae1", "#c6dbef", "#deebf7", "#f7fbff", "#08306b"],
    "sunset": ["#7f2704", "#a63603", "#d94801", "#f16913", "#fd8d3c",
               "#fdae6b", "#fdd0a2", "#fee6ce", "#fff5eb", "#7f2704"],
    "forest": ["#00441b", "#006d2c", "#238b45", "#41ab5d", "#74c476",
               "#a1d99b", "#c7e9c0", "#e5f5e0", "#f7fcf5", "#00441b"],
    "mono": ["#222222", "#444444", "#666666", "#888888", "#aaaaaa",
             "#bbbbbb", "#cccccc", "#dddddd", "#333333", "#555555"],
    "colorblind": ["#0072b2", "#e69f00", "#009e73", "#cc79a7", "#56b4e9",
                   "#d55e00", "#f0e442", "#000000", "#0072b2", "#e69f00"],
    "viridis_like": ["#440154", "#482777", "#3f4a8a", "#31688e", "#26838e",
                     "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"],
    "earth": ["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#c7eae5",
              "#80cdc1", "#35978f", "#01665e", "#5e4fa2", "#9e0142"],
}


def get_palette(name: str = "default") -> List[str]:
    """Return a copy of a named palette; raise for unknown names."""
    if name not in PALETTES:
        raise ValueError(
            f"unknown palette {name!r}; choose from {sorted(PALETTES)}")
    return list(PALETTES[name])


def _palette_or(palette: Optional[Sequence[str]], theme: "Theme") -> List[str]:
    if palette is None:
        return get_palette(theme.palette)
    if isinstance(palette, str):
        return get_palette(palette)
    colors = list(palette)
    if not colors:
        raise ValueError("palette must contain at least one colour")
    for c in colors:
        hex_to_rgb(c)  # validate eagerly
    return colors


# ---------------------------------------------------------------------------
# Colour arithmetic
# ---------------------------------------------------------------------------

def hex_to_rgb(color: str) -> Tuple[int, int, int]:
    """Parse ``#rgb`` or ``#rrggbb`` into an (r, g, b) tuple of 0-255 ints."""
    if not isinstance(color, str):
        raise ValueError(f"colour must be a string, got {type(color).__name__}")
    s = color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"invalid hex colour {color!r}")
    try:
        v = int(s, 16)
    except ValueError:
        raise ValueError(f"invalid hex colour {color!r}") from None
    return (v >> 16) & 255, (v >> 8) & 255, v & 255


def rgb_to_hex(r: float, g: float, b: float) -> str:
    """Clamp/round RGB channels and format as ``#rrggbb``."""
    def clamp(x: float) -> int:
        return max(0, min(255, int(round(x))))
    return "#%02x%02x%02x" % (clamp(r), clamp(g), clamp(b))


def interpolate_color(c1: str, c2: str, t: float) -> str:
    """Linearly interpolate two hex colours; ``t`` is clamped to [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    a, b = hex_to_rgb(c1), hex_to_rgb(c2)
    return rgb_to_hex(*(a[i] + (b[i] - a[i]) * t for i in range(3)))


def lighten(color: str, amount: float = 0.2) -> str:
    """Mix ``color`` toward white by ``amount`` in [0, 1]."""
    return interpolate_color(color, "#ffffff", amount)


def darken(color: str, amount: float = 0.2) -> str:
    """Mix ``color`` toward black by ``amount`` in [0, 1]."""
    return interpolate_color(color, "#000000", amount)


def luminance(color: str) -> float:
    """WCAG relative luminance of a hex colour, in [0, 1]."""
    def channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    r, g, b = hex_to_rgb(color)
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_text_color(background: str) -> str:
    """Return black or white, whichever contrasts better on ``background``."""
    return "#000000" if luminance(background) > 0.35 else "#ffffff"


def sequential_palette(low: str, high: str, n: int) -> List[str]:
    """Generate ``n`` colours evenly spaced from ``low`` to ``high``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return [interpolate_color(low, high, 0.5)]
    return [interpolate_color(low, high, i / (n - 1)) for i in range(n)]


def diverging_palette(low: str, mid: str, high: str, n: int) -> List[str]:
    """Generate ``n`` colours low -> mid -> high (for signed data)."""
    if n < 2:
        raise ValueError("n must be >= 2 for a diverging palette")
    out = []
    for i in range(n):
        t = i / (n - 1)
        out.append(interpolate_color(low, mid, t * 2) if t <= 0.5
                   else interpolate_color(mid, high, (t - 0.5) * 2))
    return out


def color_scale(value: float, vmin: float, vmax: float,
                low: str = "#deebf7", high: str = "#08306b",
                mid: Optional[str] = None) -> str:
    """Map ``value`` in [vmin, vmax] onto a (optionally diverging) ramp."""
    if vmax == vmin:
        t = 0.5
    else:
        t = (float(value) - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))
    if mid is None:
        return interpolate_color(low, high, t)
    return (interpolate_color(low, mid, t * 2) if t <= 0.5
            else interpolate_color(mid, high, (t - 0.5) * 2))


# ---------------------------------------------------------------------------
# Themes
# ---------------------------------------------------------------------------

@dataclass
class Theme:
    """All visual constants a chart needs.  Plain data, freely copyable."""
    name: str = "light"
    background: str = "#ffffff"
    plot_background: str = "#ffffff"
    text: str = "#222222"
    muted_text: str = "#666666"
    axis: str = "#444444"
    grid: str = "#e3e3e3"
    palette: str = "default"
    font_family: str = "Helvetica, Arial, sans-serif"
    title_size: int = 17
    subtitle_size: int = 12
    label_size: int = 12
    tick_size: int = 11
    legend_size: int = 12
    stroke_width: float = 2.0
    grid_dash: str = ""          # e.g. "4,3" for dashed gridlines
    opacity: float = 0.92


THEMES: Dict[str, Theme] = {
    "light": Theme(name="light"),
    "dark": Theme(name="dark", background="#1a1a2e", plot_background="#16213e",
                  text="#eaeaea", muted_text="#b0b0c0", axis="#ccccdd",
                  grid="#333355", palette="vivid"),
    "minimal": Theme(name="minimal", background="#ffffff",
                     plot_background="#ffffff", text="#111111",
                     muted_text="#888888", axis="#bbbbbb", grid="#f0f0f0",
                     palette="mono", stroke_width=1.5),
    "colorful": Theme(name="colorful", background="#fff8e7",
                      plot_background="#ffffff", text="#333333",
                      muted_text="#777777", axis="#555555", grid="#f0e0c0",
                      palette="vivid", grid_dash="4,3"),
    "publication": Theme(name="publication", background="#ffffff",
                         plot_background="#ffffff", text="#000000",
                         muted_text="#444444", axis="#000000",
                         grid="#dddddd", palette="colorblind",
                         font_family="Georgia, 'Times New Roman', serif",
                         title_size=15, stroke_width=1.8),
    "ocean": Theme(name="ocean", background="#eaf4fb",
                   plot_background="#ffffff", text="#08306b",
                   muted_text="#4a7ca5", axis="#2171b5", grid="#c6dbef",
                   palette="ocean"),
}


def get_theme(theme: Any = "light") -> Theme:
    """Accept a theme name, a :class:`Theme`, or a dict of overrides."""
    if isinstance(theme, Theme):
        return theme
    if isinstance(theme, dict):
        base = THEMES.get(theme.get("name", "light"), THEMES["light"])
        known = {f for f in Theme.__dataclass_fields__}
        unknown = set(theme) - known
        if unknown:
            raise ValueError(f"unknown theme keys: {sorted(unknown)}")
        return replace(base, **theme)
    if theme not in THEMES:
        raise ValueError(f"unknown theme {theme!r}; choose from {sorted(THEMES)}")
    return THEMES[theme]


# ---------------------------------------------------------------------------
# Formatting / escaping
# ---------------------------------------------------------------------------

def esc(value: Any) -> str:
    """XML-escape a value for use as SVG text content."""
    return _xml_escape(str(value), {'"': "&quot;"})


def _attr(value: Any) -> str:
    """Quote a value as an XML attribute (including the quotes)."""
    return _quoteattr(str(value))


def fmt_num(value: float, decimals: Optional[int] = None) -> str:
    """Human-friendly number: thousands separators, trimmed zeros, k/M/B."""
    v = float(value)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "∞" if v > 0 else "-∞"
    if decimals is not None:
        return f"{v:,.{decimals}f}"
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 1e9:
        return _trim(v / 1e9) + "B"
    if av >= 1e6:
        return _trim(v / 1e6) + "M"
    if av >= 1e4:
        return _trim(v / 1e3) + "k"
    if float(v).is_integer() and av < 1e7:
        return f"{int(v):,}"
    if av >= 100:
        return _trim(round(v, 1))
    if av >= 1:
        return _trim(round(v, 2))
    if av >= 0.01:
        return _trim(round(v, 3))
    return f"{v:.2g}"


def _trim(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def fmt_pct(fraction: float, decimals: int = 1) -> str:
    """Format a fraction (0.25) as a percentage string (``25.0%``)."""
    return f"{float(fraction) * 100:.{decimals}f}%"


def _f(v: float) -> str:
    """Compact coordinate formatting for SVG attributes."""
    s = f"{float(v):.2f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


# ---------------------------------------------------------------------------
# Descriptive statistics (hand-rolled; no statistics module needed)
# ---------------------------------------------------------------------------

def _clean(values: Iterable[float], what: str = "values") -> List[float]:
    out = []
    for v in values:
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            raise ValueError(f"{what} must be finite numbers, got {v!r}")
        out.append(fv)
    return out


def mean(values: Sequence[float]) -> float:
    vals = _clean(values)
    if not vals:
        raise ValueError("mean of empty sequence")
    return sum(vals) / len(vals)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already-sorted sequence."""
    if not sorted_values:
        raise ValueError("quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_values[int(pos)])
    frac = pos - lo
    return float(sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac)


def median(values: Sequence[float]) -> float:
    return quantile(sorted(_clean(values)), 0.5)


def stdev(values: Sequence[float], sample: bool = True) -> float:
    vals = _clean(values)
    n = len(vals)
    if n == 0 or (sample and n < 2):
        raise ValueError("not enough values for standard deviation")
    m = sum(vals) / n
    denom = (n - 1) if sample else n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / denom)


def five_number_summary(values: Sequence[float]) -> Dict[str, Any]:
    """Min/Q1/median/Q3/max plus Tukey fences, whiskers and outliers."""
    vals = sorted(_clean(values))
    if not vals:
        raise ValueError("five_number_summary of empty sequence")
    q1, med, q3 = (quantile(vals, q) for q in (0.25, 0.5, 0.75))
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = [v for v in vals if lo_fence <= v <= hi_fence]
    outliers = [v for v in vals if v < lo_fence or v > hi_fence]
    return {
        "min": vals[0], "q1": q1, "median": med, "q3": q3, "max": vals[-1],
        "iqr": iqr, "mean": sum(vals) / len(vals), "n": len(vals),
        "lower_fence": lo_fence, "upper_fence": hi_fence,
        "whisker_low": inside[0] if inside else med,
        "whisker_high": inside[-1] if inside else med,
        "outliers": outliers,
    }


def linear_regression(xs: Sequence[float],
                      ys: Sequence[float]) -> Tuple[float, float, float]:
    """Least-squares fit; returns (slope, intercept, r_squared)."""
    x, y = _clean(xs, "xs"), _clean(ys, "ys")
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("regression needs >= 2 paired points")
    mx, my = mean(x), mean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx == 0:
        raise ValueError("regression undefined when all x are equal")
    slope = sum((x[i] - mx) * (y[i] - my) for i in range(len(x))) / sxx
    intercept = my - slope * mx
    ss_tot = sum((v - my) ** 2 for v in y)
    ss_res = sum((y[i] - (slope * x[i] + intercept)) ** 2 for i in range(len(x)))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return slope, intercept, r2


def histogram_bins(values: Sequence[float],
                   rule: Any = "auto") -> List[Tuple[float, float, int]]:
    """Bin ``values``; return [(lo, hi, count), ...].

    ``rule`` may be an int bin count or one of ``auto`` (Freedman-Diaconis
    with Sturges fallback), ``sturges``, ``sqrt``, ``scott``, ``fd``.
    The last bin is closed on both ends so the maximum is counted.
    """
    vals = _clean(values)
    if not vals:
        raise ValueError("histogram of empty sequence")
    lo, hi = min(vals), max(vals)
    if lo == hi:
        return [(lo - 0.5, hi + 0.5, len(vals))]
    n = len(vals)
    if isinstance(rule, int):
        if rule < 1:
            raise ValueError("bin count must be >= 1")
        k = rule
    elif rule == "sturges":
        k = math.ceil(math.log2(n)) + 1
    elif rule == "sqrt":
        k = math.ceil(math.sqrt(n))
    elif rule in ("scott", "fd", "auto"):
        if rule == "scott":
            sd = stdev(vals, sample=False)
            width = 3.5 * sd / n ** (1 / 3) if sd else 0
        else:
            s = sorted(vals)
            iqr = quantile(s, 0.75) - quantile(s, 0.25)
            width = 2 * iqr / n ** (1 / 3) if iqr else 0
            if not width and rule == "auto":
                k = math.ceil(math.log2(n)) + 1
                width = (hi - lo) / k
        k = max(1, math.ceil((hi - lo) / width)) if width else 1
    else:
        raise ValueError(f"unknown binning rule {rule!r}")
    k = max(1, min(k, 200))
    width = (hi - lo) / k
    counts = [0] * k
    for v in vals:
        idx = int((v - lo) / width)
        counts[min(idx, k - 1)] += 1
    return [(lo + i * width, lo + (i + 1) * width, counts[i]) for i in range(k)]


# ---------------------------------------------------------------------------
# Scales and ticks
# ---------------------------------------------------------------------------

def nice_number(span: float, round_: bool = True) -> float:
    """Heckbert's nice-number: 1/2/5 x 10^k near ``span``."""
    if span <= 0:
        raise ValueError("span must be positive")
    exponent = math.floor(math.log10(span))
    fraction = span / 10 ** exponent
    if round_:
        nice = 1 if fraction < 1.5 else 2 if fraction < 3 else 5 if fraction < 7 else 10
    else:
        nice = 1 if fraction <= 1 else 2 if fraction <= 2 else 5 if fraction <= 5 else 10
    return nice * 10 ** exponent


def nice_ticks(lo: float, hi: float, count: int = 6) -> List[float]:
    """Return ~``count`` round tick values covering [lo, hi]."""
    lo, hi = float(lo), float(hi)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    if lo > hi:
        lo, hi = hi, lo
    if count < 2:
        count = 2
    span = nice_number(hi - lo, round_=False)
    step = nice_number(span / (count - 1), round_=True)
    start = math.floor(lo / step) * step
    end = math.ceil(hi / step) * step
    ticks, v = [], start
    # guard against float drift / pathological loops
    while v <= end + step * 1e-9 and len(ticks) < 1000:
        ticks.append(round(v, 10))
        v += step
    return ticks


class LinearScale:
    """Map a numeric domain onto a pixel range (either may be inverted)."""

    def __init__(self, domain: Tuple[float, float],
                 range_: Tuple[float, float], clamp: bool = False):
        self.d0, self.d1 = float(domain[0]), float(domain[1])
        self.r0, self.r1 = float(range_[0]), float(range_[1])
        self.clamp = clamp
        if self.d0 == self.d1:
            self.d0 -= 0.5
            self.d1 += 0.5

    def __call__(self, value: float) -> float:
        t = (float(value) - self.d0) / (self.d1 - self.d0)
        if self.clamp:
            t = max(0.0, min(1.0, t))
        return self.r0 + t * (self.r1 - self.r0)

    def invert(self, pixel: float) -> float:
        if self.r1 == self.r0:
            raise ValueError("cannot invert a zero-length range")
        t = (float(pixel) - self.r0) / (self.r1 - self.r0)
        return self.d0 + t * (self.d1 - self.d0)

    def ticks(self, count: int = 6) -> List[float]:
        return nice_ticks(self.d0, self.d1, count)


class LogScale:
    """Base-10 log scale; domain values must be positive."""

    def __init__(self, domain: Tuple[float, float],
                 range_: Tuple[float, float], clamp: bool = False):
        if domain[0] <= 0 or domain[1] <= 0:
            raise ValueError("log scale domain must be positive")
        self.d0, self.d1 = math.log10(domain[0]), math.log10(domain[1])
        if self.d0 == self.d1:
            self.d0 -= 0.5
            self.d1 += 0.5
        self.r0, self.r1 = float(range_[0]), float(range_[1])
        self.clamp = clamp

    def __call__(self, value: float) -> float:
        if value <= 0:
            raise ValueError("log scale cannot map non-positive values")
        t = (math.log10(value) - self.d0) / (self.d1 - self.d0)
        if self.clamp:
            t = max(0.0, min(1.0, t))
        return self.r0 + t * (self.r1 - self.r0)

    def invert(self, pixel: float) -> float:
        t = (float(pixel) - self.r0) / (self.r1 - self.r0)
        return 10 ** (self.d0 + t * (self.d1 - self.d0))

    def ticks(self, count: int = 6) -> List[float]:
        lo, hi = math.floor(self.d0), math.ceil(self.d1)
        return [10.0 ** e for e in range(int(lo), int(hi) + 1)]


class BandScale:
    """Categorical scale: equal bands with padding (for bars/boxplots)."""

    def __init__(self, categories: Sequence[Any],
                 range_: Tuple[float, float], padding: float = 0.25):
        if not categories:
            raise ValueError("BandScale needs at least one category")
        if not 0 <= padding < 1:
            raise ValueError("padding must be in [0, 1)")
        self.categories = list(categories)
        self.r0, self.r1 = float(range_[0]), float(range_[1])
        self.padding = padding
        self.step = (self.r1 - self.r0) / len(self.categories)
        self.bandwidth = self.step * (1 - padding)

    def __call__(self, category: Any) -> float:
        """Left edge of the category's band."""
        try:
            i = self.categories.index(category)
        except ValueError:
            raise ValueError(f"unknown category {category!r}") from None
        return self.r0 + i * self.step + (self.step - self.bandwidth) / 2

    def center(self, category: Any) -> float:
        return self(category) + self.bandwidth / 2

    def center_at(self, index: int) -> float:
        return self.r0 + index * self.step + self.step / 2


def _domain(values: Sequence[float], include_zero: bool = False,
            pad_frac: float = 0.06) -> Tuple[float, float]:
    """Padded [lo, hi] domain; optionally anchored at zero (bars/areas)."""
    vals = _clean(values)
    if not vals:
        return (0.0, 1.0)
    lo, hi = min(vals), max(vals)
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if lo == hi:
        pad = abs(lo) * 0.1 if lo else 1.0
        return (lo - (0 if include_zero and lo == 0 else pad), hi + pad)
    span = hi - lo
    lo -= span * pad_frac if not (include_zero and lo == 0) else 0
    hi += span * pad_frac if not (include_zero and hi == 0) else 0
    return (lo, hi)


# ---------------------------------------------------------------------------
# SVG document scaffolding: layout, titles, axes, grid, legend, tooltips
# ---------------------------------------------------------------------------

@dataclass
class _Layout:
    width: int
    height: int
    left: float
    right: float
    top: float
    bottom: float

    @property
    def plot_w(self) -> float:
        return self.right - self.left

    @property
    def plot_h(self) -> float:
        return self.bottom - self.top


def _check_size(width: int, height: int) -> None:
    if width < 120 or height < 100:
        raise ValueError("chart must be at least 120x100 px")


def _layout(width: int, height: int, title: str, subtitle: str,
            x_label: str, y_label: str, legend: str, n_legend: int,
            right_axis: bool = False, left_pad: float = 62,
            bottom_pad: Optional[float] = None) -> _Layout:
    _check_size(width, height)
    top = 14.0
    if title:
        top += 26
    if subtitle:
        top += 18
    if legend == "top" and n_legend:
        top += 22
    bottom = height - (bottom_pad if bottom_pad is not None
                       else (42 if x_label else 30))
    if legend == "bottom" and n_legend:
        bottom -= 24
    left = left_pad + (16 if y_label else 0)
    right = width - 18
    if legend == "right" and n_legend:
        right -= 138
    if right_axis:
        right -= 56
    if right - left < 40 or bottom - top < 40:
        raise ValueError("chart too small for its labels/legend; enlarge it")
    return _Layout(width, height, left, right, top, bottom)


def _open_svg(width: int, height: int, theme: Theme, title: str,
              desc: str = "") -> List[str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'font-family={_attr(theme.font_family)} role="img">',
    ]
    if title:
        parts.append(f"<title>{esc(title)}</title>")
    if desc:
        parts.append(f"<desc>{esc(desc)}</desc>")
    parts.append(
        f'<rect x="0" y="0" width="{width}" height="{height}" '
        f'fill="{theme.background}"/>')
    return parts


def _title_block(parts: List[str], lay: _Layout, theme: Theme,
                 title: str, subtitle: str) -> None:
    cx = lay.width / 2
    y = 26.0
    if title:
        parts.append(
            f'<text x="{_f(cx)}" y="{_f(y)}" text-anchor="middle" '
            f'font-size="{theme.title_size}" font-weight="bold" '
            f'fill="{theme.text}">{esc(title)}</text>')
        y += 20
    if subtitle:
        parts.append(
            f'<text x="{_f(cx)}" y="{_f(y)}" text-anchor="middle" '
            f'font-size="{theme.subtitle_size}" '
            f'fill="{theme.muted_text}">{esc(subtitle)}</text>')


def _axis_labels(parts: List[str], lay: _Layout, theme: Theme,
                 x_label: str, y_label: str,
                 y2_label: str = "") -> None:
    if x_label:
        parts.append(
            f'<text x="{_f((lay.left + lay.right) / 2)}" '
            f'y="{_f(lay.height - 8)}" text-anchor="middle" '
            f'font-size="{theme.label_size}" fill="{theme.text}">'
            f'{esc(x_label)}</text>')
    if y_label:
        cy = (lay.top + lay.bottom) / 2
        parts.append(
            f'<text x="16" y="{_f(cy)}" text-anchor="middle" '
            f'font-size="{theme.label_size}" fill="{theme.text}" '
            f'transform="rotate(-90 16 {_f(cy)})">{esc(y_label)}</text>')
    if y2_label:
        cy = (lay.top + lay.bottom) / 2
        x = lay.width - 14
        parts.append(
            f'<text x="{_f(x)}" y="{_f(cy)}" text-anchor="middle" '
            f'font-size="{theme.label_size}" fill="{theme.text}" '
            f'transform="rotate(90 {_f(x)} {_f(cy)})">{esc(y2_label)}</text>')


def _plot_bg(parts: List[str], lay: _Layout, theme: Theme) -> None:
    parts.append(
        f'<rect x="{_f(lay.left)}" y="{_f(lay.top)}" '
        f'width="{_f(lay.plot_w)}" height="{_f(lay.plot_h)}" '
        f'fill="{theme.plot_background}"/>')
    # clip marks to the plot area so lines/areas never spill over axes
    parts.append(
        f'<defs><clipPath id="plot-clip"><rect x="{_f(lay.left)}" '
        f'y="{_f(lay.top)}" width="{_f(lay.plot_w)}" '
        f'height="{_f(lay.plot_h)}"/></clipPath></defs>')


def _y_axis(parts: List[str], lay: _Layout, theme: Theme,
            scale: Any, ticks: Sequence[float], grid: bool = True,
            side: str = "left", color: Optional[str] = None,
            fmt: Any = fmt_num) -> None:
    axis_color = color or theme.axis
    x = lay.left if side == "left" else lay.right
    anchor = "end" if side == "left" else "start"
    tx = x - 7 if side == "left" else x + 7
    for t in ticks:
        y = scale(t)
        if y < lay.top - 1 or y > lay.bottom + 1:
            continue
        if grid and side == "left":
            dash = f' stroke-dasharray="{theme.grid_dash}"' if theme.grid_dash else ""
            parts.append(
                f'<line x1="{_f(lay.left)}" y1="{_f(y)}" x2="{_f(lay.right)}" '
                f'y2="{_f(y)}" stroke="{theme.grid}" stroke-width="1"{dash}/>')
        parts.append(
            f'<line x1="{_f(x)}" y1="{_f(y)}" '
            f'x2="{_f(x - 4 if side == "left" else x + 4)}" y2="{_f(y)}" '
            f'stroke="{axis_color}" stroke-width="1"/>')
        parts.append(
            f'<text x="{_f(tx)}" y="{_f(y + 4)}" text-anchor="{anchor}" '
            f'font-size="{theme.tick_size}" fill="{theme.muted_text}">'
            f'{esc(fmt(t))}</text>')
    parts.append(
        f'<line x1="{_f(x)}" y1="{_f(lay.top)}" x2="{_f(x)}" '
        f'y2="{_f(lay.bottom)}" stroke="{axis_color}" stroke-width="1.2"/>')


def _x_axis_numeric(parts: List[str], lay: _Layout, theme: Theme,
                    scale: Any, ticks: Sequence[float], grid: bool = False,
                    fmt: Any = fmt_num) -> None:
    for t in ticks:
        x = scale(t)
        if x < lay.left - 1 or x > lay.right + 1:
            continue
        if grid:
            parts.append(
                f'<line x1="{_f(x)}" y1="{_f(lay.top)}" x2="{_f(x)}" '
                f'y2="{_f(lay.bottom)}" stroke="{theme.grid}" stroke-width="1"/>')
        parts.append(
            f'<line x1="{_f(x)}" y1="{_f(lay.bottom)}" x2="{_f(x)}" '
            f'y2="{_f(lay.bottom + 4)}" stroke="{theme.axis}" stroke-width="1"/>')
        parts.append(
            f'<text x="{_f(x)}" y="{_f(lay.bottom + 17)}" '
            f'text-anchor="middle" font-size="{theme.tick_size}" '
            f'fill="{theme.muted_text}">{esc(fmt(t))}</text>')
    parts.append(
        f'<line x1="{_f(lay.left)}" y1="{_f(lay.bottom)}" '
        f'x2="{_f(lay.right)}" y2="{_f(lay.bottom)}" '
        f'stroke="{theme.axis}" stroke-width="1.2"/>')


def _x_axis_categorical(parts: List[str], lay: _Layout, theme: Theme,
                        labels: Sequence[Any], centers: Sequence[float],
                        rotate: bool = False) -> None:
    for label, x in zip(labels, centers):
        if rotate:
            parts.append(
                f'<text x="{_f(x)}" y="{_f(lay.bottom + 14)}" '
                f'text-anchor="end" font-size="{theme.tick_size}" '
                f'fill="{theme.muted_text}" '
                f'transform="rotate(-35 {_f(x)} {_f(lay.bottom + 14)})">'
                f'{esc(label)}</text>')
        else:
            parts.append(
                f'<text x="{_f(x)}" y="{_f(lay.bottom + 17)}" '
                f'text-anchor="middle" font-size="{theme.tick_size}" '
                f'fill="{theme.muted_text}">{esc(label)}</text>')
    parts.append(
        f'<line x1="{_f(lay.left)}" y1="{_f(lay.bottom)}" '
        f'x2="{_f(lay.right)}" y2="{_f(lay.bottom)}" '
        f'stroke="{theme.axis}" stroke-width="1.2"/>')


def _legend(parts: List[str], lay: _Layout, theme: Theme,
            items: Sequence[Tuple[str, str]], position: str = "right",
            marker: str = "rect") -> None:
    """items: [(label, colour)]; position right/bottom/top/none."""
    if not items or position == "none":
        return
    if position not in ("right", "bottom", "top"):
        raise ValueError(f"unknown legend position {position!r}")

    def swatch(x: float, y: float, color: str) -> str:
        if marker == "line":
            return (f'<line x1="{_f(x)}" y1="{_f(y + 5)}" x2="{_f(x + 18)}" '
                    f'y2="{_f(y + 5)}" stroke="{color}" stroke-width="3"/>')
        if marker == "circle":
            return (f'<circle cx="{_f(x + 6)}" cy="{_f(y + 5)}" r="5" '
                    f'fill="{color}"/>')
        return (f'<rect x="{_f(x)}" y="{_f(y)}" width="12" height="12" '
                f'fill="{color}" rx="2"/>')

    parts.append('<g class="legend">')
    if position == "right":
        x, y = lay.right + 14, lay.top + 4
        for label, color in items:
            parts.append(swatch(x, y, color))
            parts.append(
                f'<text x="{_f(x + 20)}" y="{_f(y + 11)}" '
                f'font-size="{theme.legend_size}" fill="{theme.text}">'
                f'{esc(label)}</text>')
            y += 22
    else:  # top / bottom: centred horizontal row(s), wrapping by estimate
        widths = [26 + 7.2 * len(str(label)) for label, _ in items]
        total = sum(widths)
        y = (lay.top - 20) if position == "top" else (lay.height - 30)
        x = max(lay.left, (lay.width - total) / 2)
        for (label, color), w in zip(items, widths):
            if x + w > lay.width - 8 and x > lay.left:
                x = lay.left
                y += 20
            parts.append(swatch(x, y, color))
            parts.append(
                f'<text x="{_f(x + 18)}" y="{_f(y + 11)}" '
                f'font-size="{theme.legend_size}" fill="{theme.text}">'
                f'{esc(label)}</text>')
            x += w
    parts.append("</g>")


def _tooltip(title_text: str, data: Optional[Dict[str, Any]] = None) -> str:
    """Inner <title> + data-* attributes fragment for a mark."""
    attrs = ""
    if data:
        for k, v in data.items():
            key = "".join(ch if ch.isalnum() or ch == "-" else "-"
                          for ch in str(k).lower())
            attrs += f" data-{key}={_attr(v)}"
    return attrs, f"<title>{esc(title_text)}</title>"


def _finish(parts: List[str]) -> str:
    parts.append("</svg>")
    return "\n".join(parts)


def save_svg(svg: str, path: str) -> str:
    """Validate then write ``svg`` to ``path`` (creating parents)."""
    validate_svg(svg)
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(svg)
    return path


def validate_svg(svg: str) -> bool:
    """Parse ``svg`` as XML and check the root element; raise if invalid."""
    if not isinstance(svg, str) or "<svg" not in svg:
        raise ValueError("not an SVG document")
    try:
        root = _ET.fromstring(svg)
    except _ET.ParseError as exc:
        raise ValueError(f"invalid SVG/XML: {exc}") from None
    if not root.tag.endswith("svg"):
        raise ValueError(f"root element is {root.tag!r}, expected svg")
    return True


def _series_list(series: Any, what: str = "series") -> List[Dict[str, Any]]:
    """Normalise series input to [{'name':..., 'values'/'points':...}].

    Accepts: a flat list of numbers (one series), a list of lists, a dict
    name->values, or a list of dicts with name/values (or name/x/y).
    """
    if series is None:
        raise ValueError(f"{what} is required")
    if isinstance(series, dict):
        if not series:
            raise ValueError(f"{what} dict is empty")
        return [{"name": str(k), "values": _clean(v, str(k))}
                for k, v in series.items()]
    seq = list(series)
    if not seq:
        raise ValueError(f"{what} is empty")
    if all(isinstance(v, (int, float)) for v in seq):
        return [{"name": "Series 1", "values": _clean(seq)}]
    out = []
    for i, item in enumerate(seq):
        if isinstance(item, dict):
            entry = dict(item)
            entry.setdefault("name", f"Series {i + 1}")
            if "values" in entry:
                entry["values"] = _clean(entry["values"], entry["name"])
            out.append(entry)
        else:
            out.append({"name": f"Series {i + 1}",
                        "values": _clean(item, f"series {i + 1}")})
    return out


# ---------------------------------------------------------------------------
# Bar chart (grouped / stacked / horizontal, value labels, negatives)
# ---------------------------------------------------------------------------

def bar_chart(data: Any, labels: Optional[Sequence[Any]] = None, *,
              title: str = "", subtitle: str = "", x_label: str = "",
              y_label: str = "", width: int = 720, height: int = 440,
              theme: Any = "light", palette: Any = None,
              stacked: bool = False, horizontal: bool = False,
              show_values: bool = False, show_grid: bool = True,
              legend: str = "right", bar_padding: float = 0.25) -> str:
    """Bar chart. ``data``: numbers, list-of-lists, dict, or series dicts."""
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    series = _series_list(data)
    n_cat = max(len(s["values"]) for s in series)
    if n_cat == 0:
        raise ValueError("bar chart needs at least one value")
    for s in series:
        if len(s["values"]) != n_cat:
            raise ValueError("all bar series must have the same length")
    cats = list(labels) if labels is not None else list(range(1, n_cat + 1))
    if len(cats) != n_cat:
        raise ValueError("labels length must match number of categories")
    show_legend = legend if len(series) > 1 else "none"
    lay = _layout(width, height, title, subtitle, x_label, y_label,
                  show_legend, len(series),
                  left_pad=86 if horizontal else 62,
                  bottom_pad=58 if (not horizontal and
                                    max(len(str(c)) for c in cats) > 9) else None)
    # value domain
    if stacked:
        totals_pos, totals_neg = [], []
        for i in range(n_cat):
            totals_pos.append(sum(max(0.0, s["values"][i]) for s in series))
            totals_neg.append(sum(min(0.0, s["values"][i]) for s in series))
        dom = _domain(totals_pos + totals_neg, include_zero=True)
    else:
        dom = _domain([v for s in series for v in s["values"]],
                       include_zero=True)
    ticks = nice_ticks(dom[0], dom[1], 7)
    dom = (min(dom[0], ticks[0]), max(dom[1], ticks[-1]))
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)
    rotate = (not horizontal
              and max(len(str(c)) for c in cats) * 7 > lay.plot_w / n_cat)

    if horizontal:
        xscale = LinearScale(dom, (lay.left, lay.right))
        band = BandScale(cats, (lay.top, lay.bottom), bar_padding)
        _x_axis_numeric(parts, lay, th, xscale, ticks, grid=show_grid)
        # category labels on the left
        for i, c in enumerate(cats):
            parts.append(
                f'<text x="{_f(lay.left - 8)}" '
                f'y="{_f(band.center_at(i) + 4)}" text-anchor="end" '
                f'font-size="{th.tick_size}" fill="{th.muted_text}">'
                f'{esc(c)}</text>')
        zero_x = xscale(0)
        parts.append('<g clip-path="url(#plot-clip)">')
        for si, s in enumerate(series):
            color = s.get("color", colors[si % len(colors)])
            for i, v in enumerate(s["values"]):
                if stacked:
                    base = sum(series[k]["values"][i] for k in range(si)
                               if (series[k]["values"][i] >= 0) == (v >= 0))
                    x0, x1 = xscale(base), xscale(base + v)
                    bh, y = band.bandwidth, band(cats[i])
                else:
                    sub = band.bandwidth / len(series)
                    bh, y = sub * 0.92, band(cats[i]) + si * sub
                    x0, x1 = zero_x, xscale(v)
                attrs, tip = _tooltip(
                    f"{s['name']} · {cats[i]}: {fmt_num(v)}",
                    {"series": s["name"], "category": cats[i], "value": v})
                parts.append(
                    f'<rect x="{_f(min(x0, x1))}" y="{_f(y)}" '
                    f'width="{_f(abs(x1 - x0))}" height="{_f(bh)}" '
                    f'fill="{color}" opacity="{th.opacity}" rx="2"{attrs}>'
                    f'{tip}</rect>')
                if show_values and abs(x1 - x0) > 26:
                    parts.append(
                        f'<text x="{_f((x0 + x1) / 2)}" '
                        f'y="{_f(y + bh / 2 + 4)}" text-anchor="middle" '
                        f'font-size="{th.tick_size}" '
                        f'fill="{contrast_text_color(color)}">'
                        f'{esc(fmt_num(v))}</text>')
        parts.append("</g>")
        parts.append(
            f'<line x1="{_f(zero_x)}" y1="{_f(lay.top)}" x2="{_f(zero_x)}" '
            f'y2="{_f(lay.bottom)}" stroke="{th.axis}" stroke-width="1.2"/>')
    else:
        yscale = LinearScale(dom, (lay.bottom, lay.top))
        band = BandScale(cats, (lay.left, lay.right), bar_padding)
        _y_axis(parts, lay, th, yscale, ticks, grid=show_grid)
        zero_y = yscale(0)
        parts.append('<g clip-path="url(#plot-clip)">')
        for si, s in enumerate(series):
            color = s.get("color", colors[si % len(colors)])
            for i, v in enumerate(s["values"]):
                if stacked:
                    base = sum(series[k]["values"][i] for k in range(si)
                               if (series[k]["values"][i] >= 0) == (v >= 0))
                    y0, y1 = yscale(base), yscale(base + v)
                    bw, x = band.bandwidth, band(cats[i])
                else:
                    sub = band.bandwidth / len(series)
                    bw, x = sub * 0.92, band(cats[i]) + si * sub
                    y0, y1 = zero_y, yscale(v)
                attrs, tip = _tooltip(
                    f"{s['name']} · {cats[i]}: {fmt_num(v)}",
                    {"series": s["name"], "category": cats[i], "value": v})
                parts.append(
                    f'<rect x="{_f(x)}" y="{_f(min(y0, y1))}" '
                    f'width="{_f(bw)}" height="{_f(abs(y1 - y0))}" '
                    f'fill="{color}" opacity="{th.opacity}" rx="2"{attrs}>'
                    f'{tip}</rect>')
                if show_values:
                    ly = min(y0, y1) - 5 if v >= 0 else max(y0, y1) + 14
                    parts.append(
                        f'<text x="{_f(x + bw / 2)}" y="{_f(ly)}" '
                        f'text-anchor="middle" font-size="{th.tick_size}" '
                        f'fill="{th.text}">{esc(fmt_num(v))}</text>')
        parts.append("</g>")
        _x_axis_categorical(parts, lay, th, cats,
                            [band.center_at(i) for i in range(n_cat)], rotate)
    _legend(parts, lay, th,
            [(s["name"], s.get("color", colors[i % len(colors)]))
             for i, s in enumerate(series)], show_legend)
    _axis_labels(parts, lay, th, x_label, y_label)
    return _finish(parts)


# ---------------------------------------------------------------------------
# Line / area charts
# ---------------------------------------------------------------------------

def _smooth_path(pts: List[Tuple[float, float]]) -> str:
    """Catmull-Rom -> cubic Bezier path through ``pts``."""
    if len(pts) < 3:
        return "M" + " L".join(f"{_f(x)},{_f(y)}" for x, y in pts)
    d = f"M{_f(pts[0][0])},{_f(pts[0][1])}"
    for i in range(len(pts) - 1):
        p0 = pts[max(0, i - 1)]
        p1, p2 = pts[i], pts[i + 1]
        p3 = pts[min(len(pts) - 1, i + 2)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += (f" C{_f(c1[0])},{_f(c1[1])} {_f(c2[0])},{_f(c2[1])} "
              f"{_f(p2[0])},{_f(p2[1])}")
    return d


def _line_points(s: Dict[str, Any], x_default: Sequence[float]
                 ) -> Tuple[List[float], List[float]]:
    ys = s["values"]
    xs = _clean(s["x"], "x") if "x" in s else list(x_default[:len(ys)])
    if len(xs) != len(ys):
        raise ValueError(f"series {s['name']!r}: x and values differ in length")
    if not ys:
        raise ValueError(f"series {s['name']!r} is empty")
    return xs, ys


def line_chart(series: Any, x: Optional[Sequence[float]] = None, *,
               title: str = "", subtitle: str = "", x_label: str = "",
               y_label: str = "", width: int = 720, height: int = 440,
               theme: Any = "light", palette: Any = None,
               markers: bool = True, smooth: bool = False,
               log_y: bool = False, show_grid: bool = True,
               legend: str = "right", fill: bool = False) -> str:
    """Multi-series line chart; ``fill=True`` shades under each line."""
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    data = _series_list(series)
    maxlen = max(len(s["values"]) for s in data)
    x_default = _clean(x, "x") if x is not None else list(range(maxlen))
    prepared = [(s, *_line_points(s, x_default)) for s in data]
    all_x = [v for _, xs, _ in prepared for v in xs]
    all_y = [v for _, _, ys in prepared for v in ys]
    if log_y and min(all_y) <= 0:
        raise ValueError("log_y requires all values > 0")
    show_legend = legend if len(data) > 1 else "none"
    lay = _layout(width, height, title, subtitle, x_label, y_label,
                  show_legend, len(data))
    xdom = _domain(all_x, pad_frac=0.02)
    xscale = LinearScale(xdom, (lay.left, lay.right))
    if log_y:
        yscale = LogScale((min(all_y) / 1.4, max(all_y) * 1.4),
                          (lay.bottom, lay.top))
        yticks = yscale.ticks()
    else:
        ydom = _domain(all_y, include_zero=fill)
        yticks = nice_ticks(ydom[0], ydom[1], 7)
        yscale = LinearScale((min(ydom[0], yticks[0]),
                              max(ydom[1], yticks[-1])),
                             (lay.bottom, lay.top))
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)
    _y_axis(parts, lay, th, yscale, yticks, grid=show_grid)
    _x_axis_numeric(parts, lay, th, xscale, nice_ticks(xdom[0], xdom[1], 8),
                    grid=show_grid)
    parts.append('<g clip-path="url(#plot-clip)">')
    for si, (s, xs, ys) in enumerate(prepared):
        color = s.get("color", colors[si % len(colors)])
        pts = [(xscale(a), yscale(b)) for a, b in zip(xs, ys)]
        path = _smooth_path(pts) if smooth else (
            "M" + " L".join(f"{_f(a)},{_f(b)}" for a, b in pts))
        if fill:
            base = yscale(0) if not log_y else lay.bottom
            area = (path + f" L{_f(pts[-1][0])},{_f(base)} "
                    f"L{_f(pts[0][0])},{_f(base)} Z")
            parts.append(f'<path d="{area}" fill="{color}" opacity="0.25"/>')
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" '
            f'stroke-width="{th.stroke_width}" stroke-linejoin="round" '
            f'stroke-linecap="round"{dash}>'
            f'<title>{esc(s["name"])}</title></path>')
        if markers:
            for (px, py), xv, yv in zip(pts, xs, ys):
                attrs, tip = _tooltip(
                    f"{s['name']} · ({fmt_num(xv)}, {fmt_num(yv)})",
                    {"series": s["name"], "x": xv, "y": yv})
                parts.append(
                    f'<circle cx="{_f(px)}" cy="{_f(py)}" r="3.5" '
                    f'fill="{color}" stroke="{th.background}" '
                    f'stroke-width="1"{attrs}>{tip}</circle>')
    parts.append("</g>")
    _legend(parts, lay, th,
            [(s["name"], s.get("color", colors[i % len(colors)]))
             for i, s in enumerate(data)], show_legend, marker="line")
    _axis_labels(parts, lay, th, x_label, y_label)
    return _finish(parts)


def area_chart(series: Any, x: Optional[Sequence[float]] = None, *,
               stacked: bool = False, **kwargs: Any) -> str:
    """Area chart; ``stacked=True`` stacks series cumulatively."""
    if not stacked:
        kwargs.setdefault("fill", True)
        return line_chart(series, x, **kwargs)
    data = _series_list(series)
    maxlen = max(len(s["values"]) for s in data)
    for s in data:
        if len(s["values"]) != maxlen:
            raise ValueError("stacked area series must have equal length")
        if min(s["values"]) < 0:
            raise ValueError("stacked area requires non-negative values")
    # rewrite each series as its cumulative total, top series first so
    # lower bands paint over the upper ones' fill
    cumulative, running = [], [0.0] * maxlen
    for s in data:
        running = [running[i] + s["values"][i] for i in range(maxlen)]
        cumulative.append({"name": s["name"], "values": list(running),
                           **({"color": s["color"]} if "color" in s else {})})
    kwargs["fill"] = True
    kwargs.setdefault("markers", False)
    return line_chart(list(reversed(cumulative)), x, **kwargs)


def sparkline(values: Sequence[float], *, width: int = 160, height: int = 44,
              color: str = "#4e79a7", fill: bool = True,
              show_extrema: bool = True) -> str:
    """Tiny axis-free line chart for inline use."""
    vals = _clean(values)
    if len(vals) < 2:
        raise ValueError("sparkline needs at least 2 values")
    hex_to_rgb(color)
    pad = 4
    xs = LinearScale((0, len(vals) - 1), (pad, width - pad))
    ys = LinearScale(_domain(vals, pad_frac=0.12), (height - pad, pad))
    pts = [(xs(i), ys(v)) for i, v in enumerate(vals)]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}" role="img">',
             f"<title>sparkline: {fmt_num(vals[0])} to {fmt_num(vals[-1])}</title>"]
    if fill:
        d = ("M" + " L".join(f"{_f(a)},{_f(b)}" for a, b in pts)
             + f" L{_f(pts[-1][0])},{height} L{_f(pts[0][0])},{height} Z")
        parts.append(f'<path d="{d}" fill="{color}" opacity="0.2"/>')
    d = "M" + " L".join(f"{_f(a)},{_f(b)}" for a, b in pts)
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" '
                 f'stroke-width="2" stroke-linejoin="round"/>')
    if show_extrema:
        for idx in (vals.index(min(vals)), vals.index(max(vals)),
                    len(vals) - 1):
            px, py = pts[idx]
            parts.append(f'<circle cx="{_f(px)}" cy="{_f(py)}" r="2.6" '
                         f'fill="{color}"><title>{fmt_num(vals[idx])}'
                         f'</title></circle>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Scatter chart (size / colour encoding, trend line)
# ---------------------------------------------------------------------------

def scatter_chart(points: Any, *, title: str = "", subtitle: str = "",
                  x_label: str = "", y_label: str = "", width: int = 720,
                  height: int = 480, theme: Any = "light",
                  palette: Any = None, trend_line: bool = False,
                  show_grid: bool = True, legend: str = "right",
                  point_radius: float = 5.0) -> str:
    """Scatter plot.

    ``points``: list of (x, y) / (x, y, size) / dicts with x, y and
    optional size, color_value, label; or dict name -> points for groups.
    """
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    if isinstance(points, dict):
        raw_groups = [(str(k), list(v)) for k, v in points.items()]
    else:
        raw_groups = [("Points", list(points))]
    if not raw_groups or all(not g for _, g in raw_groups):
        raise ValueError("scatter chart needs at least one point")
    for name, raw in raw_groups:
        norm = []
        for p in raw:
            if isinstance(p, dict):
                if "x" not in p or "y" not in p:
                    raise ValueError("point dicts need x and y keys")
                entry = {"x": float(p["x"]), "y": float(p["y"]),
                         "size": p.get("size"),
                         "color_value": p.get("color_value"),
                         "label": p.get("label", "")}
            else:
                seq = list(p)
                if len(seq) not in (2, 3):
                    raise ValueError("points must be (x, y) or (x, y, size)")
                entry = {"x": float(seq[0]), "y": float(seq[1]),
                         "size": seq[2] if len(seq) == 3 else None,
                         "color_value": None, "label": ""}
            if math.isnan(entry["x"]) or math.isnan(entry["y"]):
                raise ValueError("point coordinates must be finite")
            norm.append(entry)
        groups.append((name, norm))
    all_pts = [p for _, g in groups for p in g]
    sizes = [float(p["size"]) for p in all_pts if p["size"] is not None]
    cvals = [float(p["color_value"]) for p in all_pts
             if p["color_value"] is not None]
    show_legend = legend if len(groups) > 1 else "none"
    lay = _layout(width, height, title, subtitle, x_label, y_label,
                  show_legend, len(groups))
    xdom = _domain([p["x"] for p in all_pts], pad_frac=0.07)
    ydom = _domain([p["y"] for p in all_pts], pad_frac=0.07)
    xscale = LinearScale(xdom, (lay.left, lay.right))
    yscale = LinearScale(ydom, (lay.bottom, lay.top))
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)
    _y_axis(parts, lay, th, yscale, nice_ticks(ydom[0], ydom[1], 7),
            grid=show_grid)
    _x_axis_numeric(parts, lay, th, xscale, nice_ticks(xdom[0], xdom[1], 8),
                    grid=show_grid)
    parts.append('<g clip-path="url(#plot-clip)">')
    if trend_line and len(all_pts) >= 2:
        slope, intercept, r2 = linear_regression(
            [p["x"] for p in all_pts], [p["y"] for p in all_pts])
        x0, x1 = xdom
        parts.append(
            f'<line x1="{_f(xscale(x0))}" y1="{_f(yscale(slope * x0 + intercept))}" '
            f'x2="{_f(xscale(x1))}" y2="{_f(yscale(slope * x1 + intercept))}" '
            f'stroke="{th.muted_text}" stroke-width="1.6" '
            f'stroke-dasharray="6,4"><title>trend: y = {fmt_num(slope)}x '
            f'+ {fmt_num(intercept)} (R² = {r2:.3f})</title></line>')
    for gi, (name, group) in enumerate(groups):
        base = colors[gi % len(colors)]
        for p in group:
            if p["color_value"] is not None and cvals:
                color = color_scale(float(p["color_value"]),
                                    min(cvals), max(cvals),
                                    "#deebf7", base)
            else:
                color = base
            if p["size"] is not None and sizes and max(sizes) > min(sizes):
                t = ((float(p["size"]) - min(sizes))
                     / (max(sizes) - min(sizes)))
                r = 3 + 9 * math.sqrt(max(0.0, t))
            elif p["size"] is not None:
                r = point_radius + 2
            else:
                r = point_radius
            label = f"{p['label']} " if p["label"] else ""
            attrs, tip = _tooltip(
                f"{label}{name} · ({fmt_num(p['x'])}, {fmt_num(p['y'])})",
                {"series": name, "x": p["x"], "y": p["y"],
                 **({"size": p["size"]} if p["size"] is not None else {}),
                 **({"label": p["label"]} if p["label"] else {})})
            parts.append(
                f'<circle cx="{_f(xscale(p["x"]))}" cy="{_f(yscale(p["y"]))}" '
                f'r="{_f(r)}" fill="{color}" opacity="0.78" '
                f'stroke="{th.background}" stroke-width="0.8"{attrs}>'
                f'{tip}</circle>')
    parts.append("</g>")
    _legend(parts, lay, th,
            [(name, colors[i % len(colors)])
             for i, (name, _) in enumerate(groups)],
            show_legend, marker="circle")
    _axis_labels(parts, lay, th, x_label, y_label)
    return _finish(parts)


# ---------------------------------------------------------------------------
# Histogram (density, cumulative, mean/median lines)
# ---------------------------------------------------------------------------

def histogram(values: Sequence[float], *, bins: Any = "auto",
              density: bool = False, cumulative: bool = False,
              show_mean: bool = True, show_median: bool = False,
              title: str = "", subtitle: str = "", x_label: str = "",
              y_label: str = "", width: int = 720, height: int = 440,
              theme: Any = "light", palette: Any = None,
              show_grid: bool = True) -> str:
    """Histogram with Freedman-Diaconis/Sturges/Scott/sqrt/explicit bins."""
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    vals = _clean(values)
    if not vals:
        raise ValueError("histogram needs at least one value")
    binned = histogram_bins(vals, bins)
    n = len(vals)
    heights: List[float] = []
    running = 0
    for lo, hi, count in binned:
        running += count
        if cumulative:
            heights.append(running / n if density else float(running))
        elif density:
            heights.append(count / (n * (hi - lo)) if hi > lo else 0.0)
        else:
            heights.append(float(count))
    ylab = y_label or ("Density" if density else
                       "Cumulative count" if cumulative else "Count")
    lay = _layout(width, height, title, subtitle, x_label, ylab, "none", 0)
    xdom = (binned[0][0], binned[-1][1])
    ydom = _domain(heights, include_zero=True)
    yticks = nice_ticks(ydom[0], ydom[1], 7)
    xscale = LinearScale(xdom, (lay.left, lay.right))
    yscale = LinearScale((0, max(ydom[1], yticks[-1])), (lay.bottom, lay.top))
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)
    _y_axis(parts, lay, th, yscale, yticks, grid=show_grid)
    _x_axis_numeric(parts, lay, th, xscale, nice_ticks(xdom[0], xdom[1], 8))
    color = colors[0]
    parts.append('<g clip-path="url(#plot-clip)">')
    for (lo, hi, count), h in zip(binned, heights):
        x0, x1 = xscale(lo), xscale(hi)
        attrs, tip = _tooltip(
            f"[{fmt_num(lo)}, {fmt_num(hi)}): {count} "
            f"({fmt_pct(count / n)})",
            {"bin-lo": lo, "bin-hi": hi, "count": count})
        parts.append(
            f'<rect x="{_f(x0 + 0.5)}" y="{_f(yscale(h))}" '
            f'width="{_f(max(1.0, x1 - x0 - 1))}" '
            f'height="{_f(lay.bottom - yscale(h))}" fill="{color}" '
            f'opacity="{th.opacity}" stroke="{darken(color, 0.25)}" '
            f'stroke-width="0.7"{attrs}>{tip}</rect>')
    for flag, stat, label, dash, col in (
            (show_mean, mean(vals), "mean", "6,4", colors[2 % len(colors)]),
            (show_median, median(vals), "median", "2,3",
             colors[4 % len(colors)])):
        if flag:
            x = xscale(stat)
            parts.append(
                f'<line x1="{_f(x)}" y1="{_f(lay.top)}" x2="{_f(x)}" '
                f'y2="{_f(lay.bottom)}" stroke="{col}" stroke-width="2" '
                f'stroke-dasharray="{dash}"><title>{label} = '
                f'{fmt_num(stat)}</title></line>')
            parts.append(
                f'<text x="{_f(x + 5)}" y="{_f(lay.top + 14)}" '
                f'font-size="{th.tick_size}" fill="{col}">'
                f'{label} {esc(fmt_num(stat))}</text>')
    parts.append("</g>")
    _axis_labels(parts, lay, th, x_label, ylab)
    return _finish(parts)


# ---------------------------------------------------------------------------
# Boxplot (Tukey whiskers, outliers, mean marker, jittered points)
# ---------------------------------------------------------------------------

def boxplot(groups: Any, *, title: str = "", subtitle: str = "",
            x_label: str = "", y_label: str = "", width: int = 720,
            height: int = 460, theme: Any = "light", palette: Any = None,
            show_points: bool = False, show_mean: bool = True,
            horizontal: bool = False, show_grid: bool = True) -> str:
    """Box-and-whisker plot. ``groups``: dict name->values or list of lists."""
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    if isinstance(groups, dict):
        items = [(str(k), _clean(v, str(k))) for k, v in groups.items()]
    else:
        seq = list(groups)
        if seq and all(isinstance(v, (int, float)) for v in seq):
            items = [("Values", _clean(seq))]
        else:
            items = [(f"Group {i + 1}", _clean(g)) for i, g in enumerate(seq)]
    if not items or any(not v for _, v in items):
        raise ValueError("boxplot groups must be non-empty")
    summaries = [five_number_summary(v) for _, v in items]
    all_vals = [v for _, vals in items for v in vals]
    dom = _domain(all_vals, pad_frac=0.08)
    ticks = nice_ticks(dom[0], dom[1], 7)
    dom = (min(dom[0], ticks[0]), max(dom[1], ticks[-1]))
    names = [name for name, _ in items]
    lay = _layout(width, height, title, subtitle, x_label, y_label,
                  "none", 0, left_pad=96 if horizontal else 62)
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)

    def draw_box(i: int, name: str, s: Dict[str, Any], vals: List[float],
                 vscale: Any, centre: float, bw: float) -> None:
        color = colors[i % len(colors)]
        fill = lighten(color, 0.55)
        # positions along the value axis
        q1, med, q3 = vscale(s["q1"]), vscale(s["median"]), vscale(s["q3"])
        wl, wh = vscale(s["whisker_low"]), vscale(s["whisker_high"])
        half = bw / 2
        cap = bw * 0.28
        attrs, tip = _tooltip(
            f"{name}: n={s['n']} median={fmt_num(s['median'])} "
            f"Q1={fmt_num(s['q1'])} Q3={fmt_num(s['q3'])} "
            f"range=[{fmt_num(s['min'])}, {fmt_num(s['max'])}]",
            {"group": name, "median": s["median"], "q1": s["q1"],
             "q3": s["q3"], "n": s["n"]})
        if horizontal:
            parts.append(
                f'<rect x="{_f(min(q1, q3))}" y="{_f(centre - half)}" '
                f'width="{_f(abs(q3 - q1))}" height="{_f(bw)}" '
                f'fill="{fill}" stroke="{color}" stroke-width="1.6"{attrs}>'
                f'{tip}</rect>')
            for a, b in ((wl, q1), (q3, wh)):
                parts.append(
                    f'<line x1="{_f(a)}" y1="{_f(centre)}" x2="{_f(b)}" '
                    f'y2="{_f(centre)}" stroke="{color}" stroke-width="1.4"/>')
            for wx in (wl, wh):
                parts.append(
                    f'<line x1="{_f(wx)}" y1="{_f(centre - cap)}" '
                    f'x2="{_f(wx)}" y2="{_f(centre + cap)}" '
                    f'stroke="{color}" stroke-width="1.4"/>')
            parts.append(
                f'<line x1="{_f(med)}" y1="{_f(centre - half)}" '
                f'x2="{_f(med)}" y2="{_f(centre + half)}" '
                f'stroke="{darken(color, 0.3)}" stroke-width="2.4"/>')
            if show_mean:
                mx = vscale(s["mean"])
                parts.append(
                    f'<path d="M{_f(mx)},{_f(centre - 6)} L{_f(mx + 6)},'
                    f'{_f(centre)} L{_f(mx)},{_f(centre + 6)} '
                    f'L{_f(mx - 6)},{_f(centre)} Z" fill="{color}">'
                    f'<title>mean = {fmt_num(s["mean"])}</title></path>')
            for o in s["outliers"]:
                parts.append(
                    f'<circle cx="{_f(vscale(o))}" cy="{_f(centre)}" r="3.4" '
                    f'fill="none" stroke="{color}" stroke-width="1.4">'
                    f'<title>outlier {fmt_num(o)}</title></circle>')
            if show_points:
                for j, v in enumerate(vals):
                    jitter = ((j * 37) % 11 - 5) / 5 * half * 0.8
                    parts.append(
                        f'<circle cx="{_f(vscale(v))}" '
                        f'cy="{_f(centre + jitter)}" r="2.4" fill="{color}" '
                        f'opacity="0.55"><title>{fmt_num(v)}</title></circle>')
        else:
            parts.append(
                f'<rect x="{_f(centre - half)}" y="{_f(min(q1, q3))}" '
                f'width="{_f(bw)}" height="{_f(abs(q3 - q1))}" '
                f'fill="{fill}" stroke="{color}" stroke-width="1.6"{attrs}>'
                f'{tip}</rect>')
            for a, b in ((wl, q1), (q3, wh)):
                parts.append(
                    f'<line x1="{_f(centre)}" y1="{_f(a)}" x2="{_f(centre)}" '
                    f'y2="{_f(b)}" stroke="{color}" stroke-width="1.4"/>')
            for wy in (wl, wh):
                parts.append(
                    f'<line x1="{_f(centre - cap)}" y1="{_f(wy)}" '
                    f'x2="{_f(centre + cap)}" y2="{_f(wy)}" '
                    f'stroke="{color}" stroke-width="1.4"/>')
            parts.append(
                f'<line x1="{_f(centre - half)}" y1="{_f(med)}" '
                f'x2="{_f(centre + half)}" y2="{_f(med)}" '
                f'stroke="{darken(color, 0.3)}" stroke-width="2.4"/>')
            if show_mean:
                my = vscale(s["mean"])
                parts.append(
                    f'<path d="M{_f(centre)},{_f(my - 6)} L{_f(centre + 6)},'
                    f'{_f(my)} L{_f(centre)},{_f(my + 6)} '
                    f'L{_f(centre - 6)},{_f(my)} Z" fill="{color}">'
                    f'<title>mean = {fmt_num(s["mean"])}</title></path>')
            for o in s["outliers"]:
                parts.append(
                    f'<circle cx="{_f(centre)}" cy="{_f(vscale(o))}" r="3.4" '
                    f'fill="none" stroke="{color}" stroke-width="1.4">'
                    f'<title>outlier {fmt_num(o)}</title></circle>')
            if show_points:
                for j, v in enumerate(vals):
                    jitter = ((j * 37) % 11 - 5) / 5 * half * 0.8
                    parts.append(
                        f'<circle cx="{_f(centre + jitter)}" '
                        f'cy="{_f(vscale(v))}" r="2.4" fill="{color}" '
                        f'opacity="0.55"><title>{fmt_num(v)}</title></circle>')

    if horizontal:
        vscale = LinearScale(dom, (lay.left, lay.right))
        band = BandScale(names, (lay.top, lay.bottom), 0.35)
        _x_axis_numeric(parts, lay, th, vscale, ticks, grid=show_grid)
        for i, name in enumerate(names):
            parts.append(
                f'<text x="{_f(lay.left - 8)}" '
                f'y="{_f(band.center_at(i) + 4)}" text-anchor="end" '
                f'font-size="{th.tick_size}" fill="{th.muted_text}">'
                f'{esc(name)}</text>')
        parts.append('<g clip-path="url(#plot-clip)">')
        for i, ((name, vals), s) in enumerate(zip(items, summaries)):
            draw_box(i, name, s, vals, vscale, band.center_at(i),
                     min(band.bandwidth, 54))
        parts.append("</g>")
    else:
        vscale = LinearScale(dom, (lay.bottom, lay.top))
        band = BandScale(names, (lay.left, lay.right), 0.35)
        _y_axis(parts, lay, th, vscale, ticks, grid=show_grid)
        parts.append('<g clip-path="url(#plot-clip)">')
        for i, ((name, vals), s) in enumerate(zip(items, summaries)):
            draw_box(i, name, s, vals, vscale, band.center_at(i),
                     min(band.bandwidth, 64))
        parts.append("</g>")
        _x_axis_categorical(parts, lay, th, names,
                            [band.center_at(i) for i in range(len(names))])
    _axis_labels(parts, lay, th, x_label, y_label)
    return _finish(parts)


# ---------------------------------------------------------------------------
# Heatmap (sequential / diverging, annotations, colour-bar)
# ---------------------------------------------------------------------------

def heatmap(matrix: Sequence[Sequence[float]], *,
            row_labels: Optional[Sequence[Any]] = None,
            col_labels: Optional[Sequence[Any]] = None,
            title: str = "", subtitle: str = "", width: int = 720,
            height: int = 520, theme: Any = "light",
            low_color: str = "#f7fbff", high_color: str = "#08306b",
            mid_color: Optional[str] = None, annotate: bool = True,
            vmin: Optional[float] = None, vmax: Optional[float] = None,
            show_colorbar: bool = True, cell_gap: float = 1.5) -> str:
    """Matrix heatmap. Rows top-to-bottom as given."""
    th = get_theme(theme)
    rows = [_clean(r, f"row {i}") for i, r in enumerate(matrix)]
    if not rows or not rows[0]:
        raise ValueError("heatmap matrix must be non-empty")
    n_cols = len(rows[0])
    if any(len(r) != n_cols for r in rows):
        raise ValueError("heatmap matrix rows must all have the same length")
    n_rows = len(rows)
    rlabels = list(row_labels) if row_labels is not None else list(range(n_rows))
    clabels = list(col_labels) if col_labels is not None else list(range(n_cols))
    if len(rlabels) != n_rows or len(clabels) != n_cols:
        raise ValueError("row/col label lengths must match matrix shape")
    flat = [v for r in rows for v in r]
    lo = min(flat) if vmin is None else float(vmin)
    hi = max(flat) if vmax is None else float(vmax)
    if hi < lo:
        raise ValueError("vmax must be >= vmin")
    hex_to_rgb(low_color); hex_to_rgb(high_color)
    if mid_color:
        hex_to_rgb(mid_color)
    _check_size(width, height)
    top = 14 + (26 if title else 0) + (18 if subtitle else 0)
    left = 18 + max(len(str(r)) for r in rlabels) * 7.5
    right = width - (86 if show_colorbar else 18)
    bottom = height - 44
    if right - left < 40 or bottom - top < 40:
        raise ValueError("heatmap too small for its labels")
    lay = _Layout(width, height, left, right, top, bottom)
    cell_w, cell_h = lay.plot_w / n_cols, lay.plot_h / n_rows
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    for i, row in enumerate(rows):
        y = lay.top + i * cell_h
        parts.append(
            f'<text x="{_f(lay.left - 8)}" y="{_f(y + cell_h / 2 + 4)}" '
            f'text-anchor="end" font-size="{th.tick_size}" '
            f'fill="{th.muted_text}">{esc(rlabels[i])}</text>')
        for j, v in enumerate(row):
            x = lay.left + j * cell_w
            color = color_scale(v, lo, hi, low_color, high_color, mid_color)
            attrs, tip = _tooltip(
                f"{rlabels[i]} × {clabels[j]}: {fmt_num(v)}",
                {"row": rlabels[i], "col": clabels[j], "value": v})
            parts.append(
                f'<rect x="{_f(x + cell_gap / 2)}" y="{_f(y + cell_gap / 2)}" '
                f'width="{_f(max(1.0, cell_w - cell_gap))}" '
                f'height="{_f(max(1.0, cell_h - cell_gap))}" fill="{color}" '
                f'rx="2"{attrs}>{tip}</rect>')
            if annotate and cell_w > 34 and cell_h > 18:
                parts.append(
                    f'<text x="{_f(x + cell_w / 2)}" '
                    f'y="{_f(y + cell_h / 2 + 4)}" text-anchor="middle" '
                    f'font-size="{th.tick_size}" '
                    f'fill="{contrast_text_color(color)}">'
                    f'{esc(fmt_num(v))}</text>')
    rotate = max(len(str(c)) for c in clabels) * 7 > cell_w
    for j, c in enumerate(clabels):
        x = lay.left + j * cell_w + cell_w / 2
        if rotate:
            parts.append(
                f'<text x="{_f(x)}" y="{_f(lay.bottom + 14)}" '
                f'text-anchor="end" font-size="{th.tick_size}" '
                f'fill="{th.muted_text}" '
                f'transform="rotate(-35 {_f(x)} {_f(lay.bottom + 14)})">'
                f'{esc(c)}</text>')
        else:
            parts.append(
                f'<text x="{_f(x)}" y="{_f(lay.bottom + 17)}" '
                f'text-anchor="middle" font-size="{th.tick_size}" '
                f'fill="{th.muted_text}">{esc(c)}</text>')
    if show_colorbar:
        bx, bw, steps = right + 18, 16, 24
        for k in range(steps):
            t = k / (steps - 1)
            v = lo + t * (hi - lo)
            color = color_scale(v, lo, hi, low_color, high_color, mid_color)
            seg_h = lay.plot_h / steps
            y = lay.bottom - (k + 1) * seg_h
            parts.append(
                f'<rect x="{_f(bx)}" y="{_f(y)}" width="{bw}" '
                f'height="{_f(seg_h + 0.6)}" fill="{color}"/>')
        for v, y in ((hi, lay.top + 4), ((lo + hi) / 2,
                                        (lay.top + lay.bottom) / 2 + 4),
                     (lo, lay.bottom)):
            parts.append(
                f'<text x="{_f(bx + bw + 5)}" y="{_f(y)}" '
                f'font-size="{th.tick_size}" fill="{th.muted_text}">'
                f'{esc(fmt_num(v))}</text>')
    return _finish(parts)


# ---------------------------------------------------------------------------
# Pie / donut
# ---------------------------------------------------------------------------

def _polar(cx: float, cy: float, r: float,
           angle_deg: float) -> Tuple[float, float]:
    a = math.radians(angle_deg - 90)
    return cx + r * math.cos(a), cy + r * math.sin(a)


def pie_chart(values: Sequence[float], labels: Optional[Sequence[Any]] = None,
              *, title: str = "", subtitle: str = "", width: int = 640,
              height: int = 460, theme: Any = "light", palette: Any = None,
              donut: float = 0.0, show_labels: bool = True,
              show_percent: bool = True, legend: str = "right",
              start_angle: float = 0.0) -> str:
    """Pie chart; ``donut`` in [0, 0.9] is the inner-radius fraction."""
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    vals = _clean(values)
    if not vals:
        raise ValueError("pie chart needs at least one value")
    if any(v < 0 for v in vals):
        raise ValueError("pie chart values must be non-negative")
    total = sum(vals)
    if total <= 0:
        raise ValueError("pie chart values must sum to more than zero")
    if not 0 <= donut <= 0.9:
        raise ValueError("donut fraction must be in [0, 0.9]")
    names = (list(labels) if labels is not None
             else [f"Slice {i + 1}" for i in range(len(vals))])
    if len(names) != len(vals):
        raise ValueError("labels length must match values length")
    _check_size(width, height)
    top = 14 + (26 if title else 0) + (18 if subtitle else 0)
    legend_w = 150 if legend == "right" else 0
    cx = (width - legend_w) / 2
    cy = top + (height - top - 16) / 2
    r = min(cx, (height - top) / 2) - 42
    if r < 30:
        raise ValueError("pie chart too small; enlarge it")
    r_in = r * donut
    lay = _Layout(width, height, 0, width - legend_w, top, height)
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    angle = float(start_angle)
    for i, (v, name) in enumerate(zip(vals, names)):
        sweep = 360.0 * v / total
        color = colors[i % len(colors)]
        attrs, tip = _tooltip(
            f"{name}: {fmt_num(v)} ({fmt_pct(v / total)})",
            {"label": name, "value": v, "percent": round(v / total * 100, 2)})
        if v == 0:
            continue
        if sweep >= 359.999:  # single slice: full circle / ring
            if r_in:
                parts.append(
                    f'<path d="M{_f(cx - r)},{_f(cy)} a{_f(r)},{_f(r)} 0 1,0 '
                    f'{_f(2 * r)},0 a{_f(r)},{_f(r)} 0 1,0 {_f(-2 * r)},0 '
                    f'M{_f(cx - r_in)},{_f(cy)} a{_f(r_in)},{_f(r_in)} 0 '
                    f'1,1 {_f(2 * r_in)},0 a{_f(r_in)},{_f(r_in)} 0 1,1 '
                    f'{_f(-2 * r_in)},0" fill="{color}" fill-rule="evenodd"'
                    f'{attrs}>{tip}</path>')
            else:
                parts.append(
                    f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}" '
                    f'fill="{color}"{attrs}>{tip}</circle>')
        else:
            a0, a1 = angle, angle + sweep
            x0, y0 = _polar(cx, cy, r, a0)
            x1, y1 = _polar(cx, cy, r, a1)
            large = 1 if sweep > 180 else 0
            if r_in:
                ix1, iy1 = _polar(cx, cy, r_in, a1)
                ix0, iy0 = _polar(cx, cy, r_in, a0)
                d = (f"M{_f(x0)},{_f(y0)} A{_f(r)},{_f(r)} 0 {large} 1 "
                     f"{_f(x1)},{_f(y1)} L{_f(ix1)},{_f(iy1)} "
                     f"A{_f(r_in)},{_f(r_in)} 0 {large} 0 "
                     f"{_f(ix0)},{_f(iy0)} Z")
            else:
                d = (f"M{_f(cx)},{_f(cy)} L{_f(x0)},{_f(y0)} "
                     f"A{_f(r)},{_f(r)} 0 {large} 1 {_f(x1)},{_f(y1)} Z")
            parts.append(
                f'<path d="{d}" fill="{color}" stroke="{th.background}" '
                f'stroke-width="2" opacity="{th.opacity}"{attrs}>{tip}</path>')
        if show_labels and sweep > 7:
            mid = angle + sweep / 2
            lx, ly = _polar(cx, cy, r + 18, mid)
            anchor = ("start" if lx > cx + 8 else
                      "end" if lx < cx - 8 else "middle")
            text = str(name)
            if show_percent:
                text += f" {fmt_pct(v / total)}"
            parts.append(
                f'<text x="{_f(lx)}" y="{_f(ly + 4)}" '
                f'text-anchor="{anchor}" font-size="{th.tick_size}" '
                f'fill="{th.text}">{esc(text)}</text>')
        angle += sweep
    if donut:
        parts.append(
            f'<text x="{_f(cx)}" y="{_f(cy + 2)}" text-anchor="middle" '
            f'font-size="{th.title_size}" font-weight="bold" '
            f'fill="{th.text}">{esc(fmt_num(total))}</text>')
        parts.append(
            f'<text x="{_f(cx)}" y="{_f(cy + 20)}" text-anchor="middle" '
            f'font-size="{th.tick_size}" fill="{th.muted_text}">total</text>')
    if legend == "right":
        _legend(parts, _Layout(width, height, 0, width - legend_w + 6,
                               top + 10, height), th,
                [(f"{n} ({fmt_pct(v / total)})", colors[i % len(colors)])
                 for i, (n, v) in enumerate(zip(names, vals))], "right")
    elif legend in ("bottom", "top"):
        _legend(parts, lay, th,
                [(str(n), colors[i % len(colors)])
                 for i, n in enumerate(names)], legend)
    elif legend != "none":
        raise ValueError(f"unknown legend position {legend!r}")
    return _finish(parts)


def donut_chart(values: Sequence[float],
                labels: Optional[Sequence[Any]] = None,
                **kwargs: Any) -> str:
    """Donut chart (pie with a hole); ``donut`` kwarg overrides 0.55."""
    kwargs.setdefault("donut", 0.55)
    return pie_chart(values, labels, **kwargs)


# ---------------------------------------------------------------------------
# Dual-axis chart (bars + line, or line + line, independent y scales)
# ---------------------------------------------------------------------------

def dual_axis_chart(left: Any, right: Any,
                    labels: Optional[Sequence[Any]] = None, *,
                    left_type: str = "bar", right_type: str = "line",
                    title: str = "", subtitle: str = "", x_label: str = "",
                    y_label: str = "", y2_label: str = "",
                    width: int = 760, height: int = 460,
                    theme: Any = "light", palette: Any = None,
                    show_grid: bool = True, legend: str = "right") -> str:
    """Two series on independent left/right y axes sharing categories.

    ``left``/``right``: numbers or {'name':..., 'values':[...]}.
    Types: ``bar`` or ``line`` for each side.
    """
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    if left_type not in ("bar", "line") or right_type not in ("bar", "line"):
        raise ValueError("axis types must be 'bar' or 'line'")
    def _one(obj, default):
        if isinstance(obj, dict) and "values" in obj:
            entry = {"name": obj.get("name", default),
                     "values": _clean(obj["values"])}
            if "color" in obj:
                entry["color"] = obj["color"]
            return entry
        return _series_list(obj)[0]
    lser = _one(left, "Left")
    rser = _one(right, "Right")
    if lser["name"] == "Series 1":
        lser["name"] = y_label or "Left"
    if rser["name"] == "Series 1":
        rser["name"] = y2_label or "Right"
    n = len(lser["values"])
    if n == 0 or len(rser["values"]) != n:
        raise ValueError("left and right series must have equal non-zero length")
    cats = list(labels) if labels is not None else list(range(1, n + 1))
    if len(cats) != n:
        raise ValueError("labels length must match series length")
    lcolor = lser.get("color", colors[0])
    rcolor = rser.get("color", colors[2 % len(colors)])
    lay = _layout(width, height, title, subtitle, x_label, y_label,
                  legend, 2, right_axis=True)
    ldom = _domain(lser["values"], include_zero=(left_type == "bar"))
    rdom = _domain(rser["values"], include_zero=(right_type == "bar"))
    lticks = nice_ticks(ldom[0], ldom[1], 7)
    rticks = nice_ticks(rdom[0], rdom[1], 7)
    lscale = LinearScale((min(ldom[0], lticks[0]), max(ldom[1], lticks[-1])),
                         (lay.bottom, lay.top))
    rscale = LinearScale((min(rdom[0], rticks[0]), max(rdom[1], rticks[-1])),
                         (lay.bottom, lay.top))
    band = BandScale(cats, (lay.left, lay.right), 0.3)
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, lay, th, title, subtitle)
    _plot_bg(parts, lay, th)
    _y_axis(parts, lay, th, lscale, lticks, grid=show_grid,
            side="left", color=lcolor)
    _y_axis(parts, lay, th, rscale, rticks, grid=False,
            side="right", color=rcolor)
    parts.append('<g clip-path="url(#plot-clip)">')

    def draw_bars(s: Dict[str, Any], scale: Any, color: str,
                  shrink: float) -> None:
        zero = scale(0)
        bw = band.bandwidth * shrink
        for i, v in enumerate(s["values"]):
            x = band.center_at(i) - bw / 2
            y = scale(v)
            attrs, tip = _tooltip(
                f"{s['name']} · {cats[i]}: {fmt_num(v)}",
                {"series": s["name"], "category": cats[i], "value": v})
            parts.append(
                f'<rect x="{_f(x)}" y="{_f(min(zero, y))}" '
                f'width="{_f(bw)}" height="{_f(abs(y - zero))}" '
                f'fill="{color}" opacity="0.82" rx="2"{attrs}>{tip}</rect>')

    def draw_line(s: Dict[str, Any], scale: Any, color: str) -> None:
        pts = [(band.center_at(i), scale(v))
               for i, v in enumerate(s["values"])]
        d = "M" + " L".join(f"{_f(a)},{_f(b)}" for a, b in pts)
        parts.append(
            f'<path d="{d}" fill="none" stroke="{color}" '
            f'stroke-width="{th.stroke_width + 0.4}" '
            f'stroke-linejoin="round"><title>{esc(s["name"])}</title></path>')
        for (px, py), v, c in zip(pts, s["values"], cats):
            attrs, tip = _tooltip(
                f"{s['name']} · {c}: {fmt_num(v)}",
                {"series": s["name"], "category": c, "value": v})
            parts.append(
                f'<circle cx="{_f(px)}" cy="{_f(py)}" r="4" fill="{color}" '
                f'stroke="{th.background}" stroke-width="1.2"{attrs}>'
                f'{tip}</circle>')

    # bars first so lines sit on top
    for s, scale, color, typ in ((lser, lscale, lcolor, left_type),
                                 (rser, rscale, rcolor, right_type)):
        if typ == "bar":
            draw_bars(s, scale, color, 0.95 if left_type != right_type else 0.55)
    for s, scale, color, typ in ((lser, lscale, lcolor, left_type),
                                 (rser, rscale, rcolor, right_type)):
        if typ == "line":
            draw_line(s, scale, color)
    parts.append("</g>")
    _x_axis_categorical(parts, lay, th, cats,
                        [band.center_at(i) for i in range(n)])
    _legend(parts, lay, th, [(lser["name"], lcolor), (rser["name"], rcolor)],
            legend)
    _axis_labels(parts, lay, th, x_label, y_label or lser["name"],
                 y2_label or rser["name"])
    return _finish(parts)


# ---------------------------------------------------------------------------
# Faceting / small multiples
# ---------------------------------------------------------------------------

def facet_chart(data: Dict[str, Any], *, chart_type: str = "bar",
                cols: Optional[int] = None, title: str = "",
                subtitle: str = "", width: int = 900, height: int = 620,
                theme: Any = "light", palette: Any = None,
                share_y: bool = True, labels: Optional[Sequence[Any]] = None,
                x_label: str = "", y_label: str = "") -> str:
    """Small multiples: one mini panel per key of ``data``.

    ``chart_type``: ``bar``, ``line`` or ``scatter`` (values are number
    lists, or (x, y) pairs for scatter).  ``share_y`` uses one common
    y domain so panels are honestly comparable.
    """
    th = get_theme(theme)
    colors = _palette_or(palette, th)
    if chart_type not in ("bar", "line", "scatter"):
        raise ValueError("facet chart_type must be bar, line or scatter")
    if not isinstance(data, dict) or not data:
        raise ValueError("facet data must be a non-empty dict name -> values")
    names = list(data.keys())
    panels: List[Tuple[str, List[float], List[float]]] = []
    for name in names:
        raw = data[name]
        if chart_type == "scatter":
            pairs = [(float(p[0]), float(p[1])) for p in raw]
            if not pairs:
                raise ValueError(f"facet {name!r} is empty")
            panels.append((str(name), [p[0] for p in pairs],
                           [p[1] for p in pairs]))
        else:
            ys = _clean(raw, str(name))
            if not ys:
                raise ValueError(f"facet {name!r} is empty")
            panels.append((str(name), list(range(len(ys))), ys))
    n = len(panels)
    ncols = cols or math.ceil(math.sqrt(n))
    if ncols < 1:
        raise ValueError("cols must be >= 1")
    nrows = math.ceil(n / ncols)
    _check_size(width, height)
    top = 14 + (26 if title else 0) + (18 if subtitle else 0)
    left0, right0, bottom0 = 54.0, width - 16.0, height - (40 if x_label else 26)
    cell_w = (right0 - left0) / ncols
    cell_h = (bottom0 - top) / nrows
    if cell_w < 90 or cell_h < 80:
        raise ValueError("facets too small; enlarge chart or reduce cols")
    all_y = [v for _, _, ys in panels for v in ys]
    all_x = [v for _, xs, _ in panels for v in xs]
    shared_ydom = _domain(all_y, include_zero=(chart_type == "bar"))
    shared_xdom = _domain(all_x, pad_frac=0.04)
    parts = _open_svg(width, height, th, title, subtitle)
    _title_block(parts, _Layout(width, height, left0, right0, top, bottom0),
                 th, title, subtitle)
    for idx, (name, xs, ys) in enumerate(panels):
        row, col = divmod(idx, ncols)
        px0 = left0 + col * cell_w + 34
        px1 = left0 + (col + 1) * cell_w - 10
        py0 = top + row * cell_h + 24
        py1 = top + (row + 1) * cell_h - 22
        color = colors[idx % len(colors)]
        ydom = shared_ydom if share_y else _domain(
            ys, include_zero=(chart_type == "bar"))
        xdom = shared_xdom if chart_type == "scatter" else (
            min(xs) - 0.5, max(xs) + 0.5)
        yscale = LinearScale(ydom, (py1, py0))
        xscale = LinearScale(xdom, (px0, px1))
        # panel frame + heading
        parts.append(
            f'<rect x="{_f(px0)}" y="{_f(py0)}" width="{_f(px1 - px0)}" '
            f'height="{_f(py1 - py0)}" fill="{th.plot_background}" '
            f'stroke="{th.grid}"/>')
        parts.append(
            f'<text x="{_f((px0 + px1) / 2)}" y="{_f(py0 - 8)}" '
            f'text-anchor="middle" font-size="{th.label_size}" '
            f'font-weight="bold" fill="{th.text}">{esc(name)}</text>')
        # y ticks (min/mid/max keeps small panels readable)
        for t in nice_ticks(ydom[0], ydom[1], 4):
            y = yscale(t)
            if py0 - 1 <= y <= py1 + 1:
                parts.append(
                    f'<line x1="{_f(px0)}" y1="{_f(y)}" x2="{_f(px1)}" '
                    f'y2="{_f(y)}" stroke="{th.grid}"/>')
                parts.append(
                    f'<text x="{_f(px0 - 5)}" y="{_f(y + 4)}" '
                    f'text-anchor="end" font-size="{th.tick_size - 1}" '
                    f'fill="{th.muted_text}">{esc(fmt_num(t))}</text>')
        if chart_type == "bar":
            band = BandScale(list(range(len(ys))), (px0, px1), 0.25)
            zero = yscale(0)
            for i, v in enumerate(ys):
                cat = labels[i] if labels and i < len(labels) else i + 1
                attrs, tip = _tooltip(
                    f"{name} · {cat}: {fmt_num(v)}",
                    {"facet": name, "category": cat, "value": v})
                parts.append(
                    f'<rect x="{_f(band(i))}" y="{_f(min(zero, yscale(v)))}" '
                    f'width="{_f(band.bandwidth)}" '
                    f'height="{_f(abs(yscale(v) - zero))}" fill="{color}" '
                    f'opacity="{th.opacity}"{attrs}>{tip}</rect>')
        elif chart_type == "line":
            pts = [(xscale(a), yscale(b)) for a, b in zip(xs, ys)]
            d = "M" + " L".join(f"{_f(a)},{_f(b)}" for a, b in pts)
            parts.append(
                f'<path d="{d}" fill="none" stroke="{color}" '
                f'stroke-width="{th.stroke_width}"><title>{esc(name)}'
                f'</title></path>')
            for (px, py), xv, yv in zip(pts, xs, ys):
                attrs, tip = _tooltip(
                    f"{name} · ({fmt_num(xv)}, {fmt_num(yv)})",
                    {"facet": name, "x": xv, "y": yv})
                parts.append(
                    f'<circle cx="{_f(px)}" cy="{_f(py)}" r="3" '
                    f'fill="{color}"{attrs}>{tip}</circle>')
        else:  # scatter
            for xv, yv in zip(xs, ys):
                attrs, tip = _tooltip(
                    f"{name} · ({fmt_num(xv)}, {fmt_num(yv)})",
                    {"facet": name, "x": xv, "y": yv})
                parts.append(
                    f'<circle cx="{_f(xscale(xv))}" cy="{_f(yscale(yv))}" '
                    f'r="3.6" fill="{color}" opacity="0.78"{attrs}>'
                    f'{tip}</circle>')
        # x category labels for bar/line when supplied and they fit
        if labels and chart_type != "scatter" and len(labels) == len(ys):
            step = max(1, math.ceil(len(labels) / 6))
            for i in range(0, len(labels), step):
                cx = (BandScale(list(range(len(ys))), (px0, px1), 0.25)
                      .center_at(i) if chart_type == "bar"
                      else xscale(xs[i]))
                parts.append(
                    f'<text x="{_f(cx)}" y="{_f(py1 + 14)}" '
                    f'text-anchor="middle" font-size="{th.tick_size - 1}" '
                    f'fill="{th.muted_text}">{esc(labels[i])}</text>')
    if x_label:
        parts.append(
            f'<text x="{_f(width / 2)}" y="{_f(height - 8)}" '
            f'text-anchor="middle" font-size="{th.label_size}" '
            f'fill="{th.text}">{esc(x_label)}</text>')
    if y_label:
        cy = (top + bottom0) / 2
        parts.append(
            f'<text x="16" y="{_f(cy)}" text-anchor="middle" '
            f'font-size="{th.label_size}" fill="{th.text}" '
            f'transform="rotate(-90 16 {_f(cy)})">{esc(y_label)}</text>')
    return _finish(parts)


# Conventional alias.
small_multiples = facet_chart


# ---------------------------------------------------------------------------
# Fluent builder + dispatch table
# ---------------------------------------------------------------------------

CHART_TYPES: Dict[str, Any] = {
    "bar": bar_chart, "line": line_chart, "scatter": scatter_chart,
    "histogram": histogram, "boxplot": boxplot, "heatmap": heatmap,
    "pie": pie_chart, "donut": donut_chart, "area": area_chart,
    "dual_axis": dual_axis_chart, "facet": facet_chart,
    "sparkline": sparkline,
}


@dataclass
class Chart:
    """Fluent builder: ``Chart('bar', data, labels=...).title('x').render()``.

    Keyword arguments are stored and forwarded to the chart function;
    unknown chart types raise immediately, unknown options raise at
    render time via the underlying function's signature.
    """
    chart_type: str
    data: Any = None
    args: Tuple[Any, ...] = ()
    options: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.chart_type not in CHART_TYPES:
            raise ValueError(
                f"unknown chart type {self.chart_type!r}; "
                f"choose from {sorted(CHART_TYPES)}")

    def set(self, **options: Any) -> "Chart":
        self.options.update(options)
        return self

    def title(self, title: str, subtitle: str = "") -> "Chart":
        self.options["title"] = title
        if subtitle:
            self.options["subtitle"] = subtitle
        return self

    def size(self, width: int, height: int) -> "Chart":
        self.options.update(width=width, height=height)
        return self

    def theme(self, theme: Any) -> "Chart":
        self.options["theme"] = theme
        return self

    def palette(self, palette: Any) -> "Chart":
        self.options["palette"] = palette
        return self

    def labels(self, x_label: str = "", y_label: str = "") -> "Chart":
        if x_label:
            self.options["x_label"] = x_label
        if y_label:
            self.options["y_label"] = y_label
        return self

    def render(self) -> str:
        fn = CHART_TYPES[self.chart_type]
        if self.data is None and not self.args:
            raise ValueError("Chart has no data to render")
        return fn(self.data, *self.args, **self.options)

    def save(self, path: str) -> str:
        return save_svg(self.render(), path)

    __str__ = render
