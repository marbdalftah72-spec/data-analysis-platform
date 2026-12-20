"""
stats_engine.py -- Mega Data Analysis Platform, Module 2/8.

A pure-standard-library statistics engine implemented from scratch.

Capabilities
------------
* Descriptive statistics (central tendency, dispersion, shape, quantiles).
* Probability distributions: normal, Student-t, chi-square, F, binomial,
  Poisson, exponential, uniform, beta and gamma -- pdf / pmf, cdf and,
  where practical, the quantile (ppf) function.
* Hypothesis tests: z-tests, one-sample / paired / independent t-tests
  (pooled and Welch), chi-square goodness-of-fit and independence,
  one-way ANOVA, Kruskal-Wallis, Mann-Whitney U, Wilcoxon signed-rank,
  sign test, proportion tests and a one-sample Kolmogorov-Smirnov test.
* Correlation: Pearson, Spearman, Kendall tau-b, point-biserial,
  partial correlation, covariance / correlation matrices.
* Linear and multiple regression (ordinary least squares solved through
  the normal equations with Gauss-Jordan inversion) together with full
  diagnostics: R^2, adjusted R^2, residuals, standardised residuals,
  leverage, Cook's distance, variance inflation factors (VIF),
  Durbin-Watson, Breusch-Pagan, Jarque-Bera, coefficient standard
  errors / t-values / p-values / confidence intervals, prediction
  intervals and the overall F test.
* Confidence intervals for means, proportions (Wald and Wilson),
  differences of means / proportions and variances.
* Effect sizes: Cohen's d, Hedges' g, Glass's delta, eta-squared,
  omega-squared, Cramer's V, phi, odds ratio, risk ratio, Cohen's h
  and conversions between r and d.
* Resampling helpers: bootstrap confidence intervals and a two-sample
  permutation test (both seedable for reproducibility).

Only ``math``, ``random`` and ``collections`` from the standard library
are used.  No third-party numerical code is involved: the regularised
incomplete beta and gamma functions -- on which the t, F and chi-square
distributions rest -- are evaluated with the classical series /
continued-fraction expansions (Numerical Recipes, ch. 6).

Conventions
-----------
* Sequences may be any iterable of real numbers; they are materialised
  to ``list[float]`` internally.
* ``alternative`` is one of ``"two-sided"``, ``"less"`` or ``"greater"``.
* Test functions return plain ``dict`` objects with self-describing keys
  so callers (CLI, web layer, notebooks) need no extra types.
* Invalid input raises ``ValueError`` with an explanatory message.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    # descriptive
    "mean", "median", "mode", "modes", "variance", "pvariance", "stdev",
    "pstdev", "data_range", "quantile", "percentile", "quartiles", "iqr",
    "skewness", "kurtosis", "moment", "trimmed_mean", "winsorized_mean",
    "geometric_mean", "harmonic_mean", "mad", "midrange", "sum_of_squares",
    "describe", "frequency_table", "zscores", "standardize", "min_max_scale",
    "covariance", "covariance_matrix", "correlation_matrix",
    # special functions / distributions
    "regularized_incomplete_beta", "regularized_gamma_p",
    "regularized_gamma_q",
    "normal_pdf", "normal_cdf", "normal_ppf",
    "t_pdf", "t_cdf", "t_ppf",
    "chi2_pdf", "chi2_cdf", "chi2_sf", "chi2_ppf",
    "f_pdf", "f_cdf", "f_sf", "f_ppf",
    "binomial_pmf", "binomial_cdf", "binomial_sf",
    "poisson_pmf", "poisson_cdf", "poisson_sf",
    "exponential_pdf", "exponential_cdf", "exponential_ppf",
    "uniform_pdf", "uniform_cdf", "uniform_ppf",
    "beta_pdf", "beta_cdf", "gamma_pdf", "gamma_cdf",
    # hypothesis tests
    "z_test_one_sample", "t_test_one_sample", "t_test_paired",
    "t_test_independent", "chi_square_goodness_of_fit",
    "chi_square_independence", "anova_one_way", "kruskal_wallis",
    "mann_whitney_u", "wilcoxon_signed_rank", "sign_test",
    "proportion_z_test_one", "proportion_z_test_two",
    "kolmogorov_smirnov_normal", "levene_test", "jarque_bera",
    # correlation
    "pearson_r", "spearman_rho", "kendall_tau", "point_biserial_r",
    "partial_correlation", "correlation_test",
    # regression
    "linear_regression", "multiple_regression", "regression_diagnostics",
    "variance_inflation_factors", "durbin_watson", "breusch_pagan",
    "cooks_distance", "leverage_values", "predict", "prediction_interval",
    # confidence intervals
    "mean_confidence_interval", "proportion_confidence_interval",
    "wilson_interval", "difference_of_means_ci",
    "difference_of_proportions_ci", "variance_confidence_interval",
    # effect sizes
    "cohens_d", "hedges_g", "glass_delta", "eta_squared", "omega_squared",
    "cramers_v", "phi_coefficient", "odds_ratio", "risk_ratio",
    "cohens_h", "r_to_d", "d_to_r",
    # resampling / power
    "bootstrap_ci", "permutation_test", "sample_size_for_mean",
    "sample_size_for_proportion", "power_one_sample_t",
]

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_ALTERNATIVES = ("two-sided", "less", "greater")


def _as_floats(data: Iterable[float], name: str = "data") -> List[float]:
    """Materialise *data* as a non-empty list of finite floats."""
    values = [float(v) for v in data]
    if not values:
        raise ValueError(f"{name} must contain at least one value")
    for v in values:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{name} must contain only finite values")
    return values


def _check_alternative(alternative: str) -> str:
    if alternative not in _ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}"
        )
    return alternative


def _check_confidence(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return confidence


def _p_from_statistic(statistic: float, cdf, alternative: str) -> float:
    """Convert a test statistic to a p-value given its null cdf."""
    _check_alternative(alternative)
    if alternative == "less":
        return _clamp01(cdf(statistic))
    if alternative == "greater":
        return _clamp01(1.0 - cdf(statistic))
    # two-sided: double the smaller tail (valid for symmetric nulls and
    # the conventional choice for the asymmetric cases used here).
    tail = min(cdf(statistic), 1.0 - cdf(statistic))
    return _clamp01(2.0 * tail)


def _clamp01(x: float) -> float:
    """Clamp a probability into [0, 1], absorbing round-off."""
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _ranks(values: Sequence[float]) -> List[float]:
    """
    1-based ranks of *values* with ties replaced by their average rank.

    This is the ranking convention required by Spearman, Mann-Whitney,
    Wilcoxon and Kruskal-Wallis.
    """
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0  # mean of ranks i+1 .. j+1
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _tie_correction(values: Sequence[float]) -> float:
    """Sum of t^3 - t over tie groups (used by rank-test variances)."""
    counts = Counter(values)
    return float(sum(t ** 3 - t for t in counts.values() if t > 1))


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------


def mean(data: Iterable[float]) -> float:
    """Arithmetic mean of *data*."""
    values = _as_floats(data)
    return math.fsum(values) / len(values)


def median(data: Iterable[float]) -> float:
    """Median (50th percentile) of *data*."""
    values = sorted(_as_floats(data))
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def modes(data: Iterable[float]) -> List[float]:
    """All modal values of *data*, sorted ascending."""
    values = _as_floats(data)
    counts = Counter(values)
    top = max(counts.values())
    return sorted(v for v, c in counts.items() if c == top)


def mode(data: Iterable[float]) -> float:
    """Smallest modal value of *data* (see :func:`modes` for all)."""
    return modes(data)[0]


def sum_of_squares(data: Iterable[float], center: Optional[float] = None) -> float:
    """Sum of squared deviations from *center* (default: the mean)."""
    values = _as_floats(data)
    c = mean(values) if center is None else float(center)
    return math.fsum((v - c) ** 2 for v in values)


def variance(data: Iterable[float]) -> float:
    """Sample variance (Bessel-corrected, denominator n - 1)."""
    values = _as_floats(data)
    if len(values) < 2:
        raise ValueError("sample variance needs at least two values")
    return sum_of_squares(values) / (len(values) - 1)


def pvariance(data: Iterable[float]) -> float:
    """Population variance (denominator n)."""
    values = _as_floats(data)
    return sum_of_squares(values) / len(values)


def stdev(data: Iterable[float]) -> float:
    """Sample standard deviation."""
    return math.sqrt(variance(data))


def pstdev(data: Iterable[float]) -> float:
    """Population standard deviation."""
    return math.sqrt(pvariance(data))


def data_range(data: Iterable[float]) -> float:
    """Range: maximum minus minimum."""
    values = _as_floats(data)
    return max(values) - min(values)


def midrange(data: Iterable[float]) -> float:
    """Midrange: (minimum + maximum) / 2."""
    values = _as_floats(data)
    return (min(values) + max(values)) / 2.0


def quantile(data: Iterable[float], q: float) -> float:
    """
    The *q*-quantile of *data* for q in [0, 1].

    Uses linear interpolation between closest ranks (the common
    "type 7" definition, as in NumPy's default).
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie between 0 and 1")
    values = sorted(_as_floats(data))
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1.0 - frac) + values[hi] * frac


def percentile(data: Iterable[float], p: float) -> float:
    """The *p*-th percentile of *data* for p in [0, 100]."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("p must lie between 0 and 100")
    return quantile(data, p / 100.0)


def quartiles(data: Iterable[float]) -> Tuple[float, float, float]:
    """Return (Q1, median, Q3)."""
    values = _as_floats(data)
    return (quantile(values, 0.25), quantile(values, 0.5),
            quantile(values, 0.75))


def iqr(data: Iterable[float]) -> float:
    """Interquartile range Q3 - Q1."""
    q1, _, q3 = quartiles(data)
    return q3 - q1


def moment(data: Iterable[float], k: int, central: bool = True) -> float:
    """k-th (central by default) moment, denominator n."""
    if k < 0:
        raise ValueError("moment order must be non-negative")
    values = _as_floats(data)
    c = mean(values) if central else 0.0
    return math.fsum((v - c) ** k for v in values) / len(values)


def skewness(data: Iterable[float], bias_corrected: bool = True) -> float:
    """
    Fisher-Pearson skewness.

    With ``bias_corrected=True`` (default) the adjusted estimator
    G1 = sqrt(n(n-1)) / (n-2) * m3 / m2^1.5 is returned, matching
    common statistical packages.
    """
    values = _as_floats(data)
    n = len(values)
    m2 = moment(values, 2)
    if m2 == 0.0:
        return 0.0
    g1 = moment(values, 3) / m2 ** 1.5
    if bias_corrected:
        if n < 3:
            raise ValueError("bias-corrected skewness needs n >= 3")
        g1 *= math.sqrt(n * (n - 1)) / (n - 2)
    return g1


def kurtosis(data: Iterable[float], excess: bool = True,
             bias_corrected: bool = True) -> float:
    """
    Kurtosis of *data*; excess kurtosis (normal == 0) by default.

    The bias-corrected estimator G2 matches common packages.
    """
    values = _as_floats(data)
    n = len(values)
    m2 = moment(values, 2)
    if m2 == 0.0:
        return 0.0
    g2 = moment(values, 4) / m2 ** 2 - 3.0
    if bias_corrected:
        if n < 4:
            raise ValueError("bias-corrected kurtosis needs n >= 4")
        g2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * g2 + 6.0)
    return g2 if excess else g2 + 3.0


def trimmed_mean(data: Iterable[float], proportion: float = 0.1) -> float:
    """Mean after discarding *proportion* of each tail."""
    if not 0.0 <= proportion < 0.5:
        raise ValueError("proportion must lie in [0, 0.5)")
    values = sorted(_as_floats(data))
    k = int(math.floor(proportion * len(values)))
    core = values[k:len(values) - k] if k else values
    if not core:
        raise ValueError("trimming removed every value")
    return mean(core)


def winsorized_mean(data: Iterable[float], proportion: float = 0.1) -> float:
    """Mean after winsorising *proportion* of each tail to the cutoffs."""
    if not 0.0 <= proportion < 0.5:
        raise ValueError("proportion must lie in [0, 0.5)")
    values = sorted(_as_floats(data))
    k = int(math.floor(proportion * len(values)))
    if k:
        lo, hi = values[k], values[-k - 1]
        values = [min(max(v, lo), hi) for v in values]
    return mean(values)


def geometric_mean(data: Iterable[float]) -> float:
    """Geometric mean; all values must be positive."""
    values = _as_floats(data)
    if any(v <= 0 for v in values):
        raise ValueError("geometric mean needs positive values")
    return math.exp(math.fsum(math.log(v) for v in values) / len(values))


def harmonic_mean(data: Iterable[float]) -> float:
    """Harmonic mean; all values must be non-zero and same-signed."""
    values = _as_floats(data)
    if any(v == 0 for v in values):
        raise ValueError("harmonic mean is undefined for zero values")
    return len(values) / math.fsum(1.0 / v for v in values)


def mad(data: Iterable[float], scaled: bool = False) -> float:
    """
    Median absolute deviation from the median.

    With ``scaled=True`` the result is multiplied by 1.4826 so it
    consistently estimates the standard deviation for normal data.
    """
    values = _as_floats(data)
    med = median(values)
    result = median([abs(v - med) for v in values])
    return result * 1.4826 if scaled else result


def describe(data: Iterable[float]) -> Dict[str, float]:
    """A one-call descriptive summary of *data* as a dict."""
    values = _as_floats(data)
    n = len(values)
    q1, med, q3 = quartiles(values)
    summary: Dict[str, float] = {
        "count": float(n),
        "mean": mean(values),
        "median": med,
        "mode": mode(values),
        "min": min(values),
        "max": max(values),
        "range": max(values) - min(values),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "pvariance": pvariance(values),
        "pstdev": pstdev(values),
        "sum": math.fsum(values),
        "mad": mad(values),
    }
    if n >= 2:
        summary["variance"] = variance(values)
        summary["stdev"] = stdev(values)
        summary["sem"] = stdev(values) / math.sqrt(n)
    if n >= 3:
        summary["skewness"] = skewness(values)
    if n >= 4:
        summary["kurtosis"] = kurtosis(values)
    return summary


def frequency_table(data: Iterable[float], bins: int = 10) -> List[Dict[str, float]]:
    """
    Equal-width histogram of *data* with *bins* bins.

    Returns a list of dicts with ``lower``, ``upper``, ``count``,
    ``relative`` and ``cumulative`` entries.  The final bin is closed
    on both ends so the maximum is counted.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")
    values = _as_floats(data)
    lo, hi = min(values), max(values)
    if lo == hi:
        return [{"lower": lo, "upper": hi, "count": float(len(values)),
                 "relative": 1.0, "cumulative": 1.0}]
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = int((v - lo) / width)
        if idx >= bins:  # the maximum itself
            idx = bins - 1
        counts[idx] += 1
    table: List[Dict[str, float]] = []
    cumulative = 0
    for i, count in enumerate(counts):
        cumulative += count
        table.append({
            "lower": lo + i * width,
            "upper": lo + (i + 1) * width,
            "count": float(count),
            "relative": count / len(values),
            "cumulative": cumulative / len(values),
        })
    return table


def zscores(data: Iterable[float]) -> List[float]:
    """Z-scores using the population standard deviation."""
    values = _as_floats(data)
    mu, sigma = mean(values), pstdev(values)
    if sigma == 0.0:
        raise ValueError("z-scores are undefined for constant data")
    return [(v - mu) / sigma for v in values]


def standardize(data: Iterable[float]) -> List[float]:
    """Standardise to zero mean / unit sample variance (alias of zscores
    but with the sample standard deviation)."""
    values = _as_floats(data)
    if len(values) < 2:
        raise ValueError("standardize needs at least two values")
    mu, sigma = mean(values), stdev(values)
    if sigma == 0.0:
        raise ValueError("standardize is undefined for constant data")
    return [(v - mu) / sigma for v in values]


def min_max_scale(data: Iterable[float], low: float = 0.0,
                  high: float = 1.0) -> List[float]:
    """Rescale *data* linearly into [low, high]."""
    values = _as_floats(data)
    lo, hi = min(values), max(values)
    if hi == lo:
        raise ValueError("min-max scaling is undefined for constant data")
    return [low + (v - lo) * (high - low) / (hi - lo) for v in values]


def covariance(x: Iterable[float], y: Iterable[float],
               sample: bool = True) -> float:
    """Covariance between paired samples *x* and *y*."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    if sample and len(xs) < 2:
        raise ValueError("sample covariance needs at least two pairs")
    mx, my = mean(xs), mean(ys)
    denom = len(xs) - 1 if sample else len(xs)
    return math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys)) / denom


def covariance_matrix(columns: Sequence[Iterable[float]],
                      sample: bool = True) -> List[List[float]]:
    """Covariance matrix of a list of equal-length columns."""
    cols = [_as_floats(c, f"column {i}") for i, c in enumerate(columns)]
    if not cols:
        raise ValueError("at least one column is required")
    if len({len(c) for c in cols}) != 1:
        raise ValueError("all columns must have the same length")
    return [[covariance(a, b, sample=sample) for b in cols] for a in cols]


def correlation_matrix(columns: Sequence[Iterable[float]]) -> List[List[float]]:
    """Pearson correlation matrix of a list of equal-length columns."""
    cols = [_as_floats(c, f"column {i}") for i, c in enumerate(columns)]
    if not cols:
        raise ValueError("at least one column is required")
    if len({len(c) for c in cols}) != 1:
        raise ValueError("all columns must have the same length")
    return [[pearson_r(a, b) for b in cols] for a in cols]


# ---------------------------------------------------------------------------
# Special functions: incomplete beta and gamma
# ---------------------------------------------------------------------------


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz)."""
    max_iter, eps, tiny = 300, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        # odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """
    Regularised incomplete beta I_x(a, b).

    This is the cdf kernel for the t, F and beta distributions.
    """
    if a <= 0 or b <= 0:
        raise ValueError("beta shape parameters must be positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
              + a * math.log(x) + b * math.log1p(-x))
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return _clamp01(bt * _beta_continued_fraction(a, b, x) / a)
    return _clamp01(1.0 - bt * _beta_continued_fraction(b, a, 1.0 - x) / b)


def regularized_gamma_p(a: float, x: float) -> float:
    """
    Regularised lower incomplete gamma P(a, x) = gamma(a)^-1 *
    integral_0^x t^(a-1) e^-t dt.  Kernel of the chi-square cdf.
    """
    if a <= 0:
        raise ValueError("a must be positive")
    if x < 0:
        raise ValueError("x must be non-negative")
    if x == 0.0:
        return 0.0
    if x < a + 1.0:
        # series representation
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1.0e-15:
                break
        return _clamp01(total * math.exp(-x + a * math.log(x)
                                          - math.lgamma(a)))
    return _clamp01(1.0 - regularized_gamma_q(a, x))


def regularized_gamma_q(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) = 1 - P(a, x)."""
    if a <= 0:
        raise ValueError("a must be positive")
    if x < 0:
        raise ValueError("x must be non-negative")
    if x == 0.0:
        return 1.0
    if x < a + 1.0:
        return _clamp01(1.0 - regularized_gamma_p(a, x))
    # continued-fraction representation
    tiny = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if b != 0 else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1.0e-15:
            break
    return _clamp01(math.exp(-x + a * math.log(x) - math.lgamma(a)) * h)


def _ppf_bisect(cdf, p: float, lo: float, hi: float) -> float:
    """Invert a monotone cdf on [lo, hi] by bisection (robust, simple)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1.0e-12 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def _check_sigma(sigma: float) -> None:
    if sigma <= 0:
        raise ValueError("sigma must be positive")


def normal_pdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Normal probability density at *x*."""
    _check_sigma(sigma)
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def normal_cdf(x: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """Normal cumulative probability P(X <= x), via math.erf."""
    _check_sigma(sigma)
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))


def normal_ppf(p: float, mu: float = 0.0, sigma: float = 1.0) -> float:
    """
    Normal quantile (inverse cdf).

    Acklam's rational approximation followed by one Halley refinement
    step, giving full double precision over the practical range.
    """
    _check_sigma(sigma)
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285984469534e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        z = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
             + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        z = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r
             + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r
                              + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q
              + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    # Halley refinement
    err = normal_cdf(z) - p
    u = err * math.sqrt(2.0 * math.pi) * math.exp(0.5 * z * z)
    z -= u / (1.0 + 0.5 * z * u)
    return mu + sigma * z


def _check_df(df: float, name: str = "df") -> None:
    if df <= 0:
        raise ValueError(f"{name} must be positive")


def t_pdf(x: float, df: float) -> float:
    """Student-t density with *df* degrees of freedom."""
    _check_df(df)
    log_c = (math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0)
             - 0.5 * math.log(df * math.pi))
    return math.exp(log_c - ((df + 1.0) / 2.0) * math.log1p(x * x / df))


def t_cdf(x: float, df: float) -> float:
    """Student-t cumulative probability P(T <= x)."""
    _check_df(df)
    xb = df / (df + x * x)
    ib = regularized_incomplete_beta(xb, df / 2.0, 0.5)
    if x >= 0:
        return _clamp01(1.0 - 0.5 * ib)
    return _clamp01(0.5 * ib)


def t_ppf(p: float, df: float) -> float:
    """Student-t quantile, by bisection on :func:`t_cdf`."""
    _check_df(df)
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    if p == 0.5:
        return 0.0
    return _ppf_bisect(lambda v: t_cdf(v, df), p, -1.0e4, 1.0e4)


def chi2_pdf(x: float, df: float) -> float:
    """Chi-square density with *df* degrees of freedom."""
    _check_df(df)
    if x < 0:
        return 0.0
    if x == 0:
        return 0.0 if df > 2 else (0.5 if df == 2 else math.inf)
    k = df / 2.0
    return math.exp((k - 1.0) * math.log(x) - x / 2.0
                    - k * math.log(2.0) - math.lgamma(k))


def chi2_cdf(x: float, df: float) -> float:
    """Chi-square cumulative probability P(X <= x)."""
    _check_df(df)
    if x <= 0:
        return 0.0
    return regularized_gamma_p(df / 2.0, x / 2.0)


def chi2_sf(x: float, df: float) -> float:
    """Chi-square survival function P(X > x)."""
    _check_df(df)
    if x <= 0:
        return 1.0
    return regularized_gamma_q(df / 2.0, x / 2.0)


def chi2_ppf(p: float, df: float) -> float:
    """Chi-square quantile, by bisection on :func:`chi2_cdf`."""
    _check_df(df)
    hi = max(10.0, df * 4.0 + 40.0)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
    return _ppf_bisect(lambda v: chi2_cdf(v, df), p, 0.0, hi)


def f_pdf(x: float, dfn: float, dfd: float) -> float:
    """F-distribution density with (dfn, dfd) degrees of freedom."""
    _check_df(dfn, "dfn")
    _check_df(dfd, "dfd")
    if x < 0:
        return 0.0
    if x == 0:
        return 0.0 if dfn > 2 else (1.0 if dfn == 2 else math.inf)
    log_pdf = (0.5 * dfn * math.log(dfn) + 0.5 * dfd * math.log(dfd)
               - math.lgamma(dfn / 2.0) - math.lgamma(dfd / 2.0)
               + math.lgamma((dfn + dfd) / 2.0)
               + (dfn / 2.0 - 1.0) * math.log(x)
               - ((dfn + dfd) / 2.0) * math.log(dfn * x + dfd))
    return math.exp(log_pdf)


def f_cdf(x: float, dfn: float, dfd: float) -> float:
    """F cumulative probability P(F <= x)."""
    _check_df(dfn, "dfn")
    _check_df(dfd, "dfd")
    if x <= 0:
        return 0.0
    xb = (dfn * x) / (dfn * x + dfd)
    return regularized_incomplete_beta(xb, dfn / 2.0, dfd / 2.0)


def f_sf(x: float, dfn: float, dfd: float) -> float:
    """F survival function P(F > x)."""
    _check_df(dfn, "dfn")
    _check_df(dfd, "dfd")
    if x <= 0:
        return 1.0
    xb = dfd / (dfn * x + dfd)
    return regularized_incomplete_beta(xb, dfd / 2.0, dfn / 2.0)


def f_ppf(p: float, dfn: float, dfd: float) -> float:
    """F quantile, by bisection on :func:`f_cdf`."""
    _check_df(dfn, "dfn")
    _check_df(dfd, "dfd")
    hi = 10.0
    while f_cdf(hi, dfn, dfd) < p:
        hi *= 2.0
        if hi > 1.0e12:
            break
    return _ppf_bisect(lambda v: f_cdf(v, dfn, dfd), p, 0.0, hi)


def _check_binomial(n: int, p: float) -> None:
    if n < 0 or int(n) != n:
        raise ValueError("n must be a non-negative integer")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie between 0 and 1")


def binomial_pmf(k: int, n: int, p: float) -> float:
    """Binomial probability P(X = k) for n trials, success prob. p."""
    _check_binomial(n, p)
    if k < 0 or k > n:
        return 0.0
    if p == 0.0:
        return 1.0 if k == 0 else 0.0
    if p == 1.0:
        return 1.0 if k == n else 0.0
    log_pmf = (math.lgamma(n + 1) - math.lgamma(k + 1)
               - math.lgamma(n - k + 1)
               + k * math.log(p) + (n - k) * math.log1p(-p))
    return math.exp(log_pmf)


def binomial_cdf(k: int, n: int, p: float) -> float:
    """Binomial cumulative probability P(X <= k)."""
    _check_binomial(n, p)
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    # I_{1-p}(n-k, k+1) identity -- stable for large n.
    return regularized_incomplete_beta(1.0 - p, n - k, k + 1)


def binomial_sf(k: int, n: int, p: float) -> float:
    """Binomial survival probability P(X > k)."""
    return _clamp01(1.0 - binomial_cdf(k, n, p))


def _check_lambda(lam: float) -> None:
    if lam <= 0:
        raise ValueError("lambda must be positive")


def poisson_pmf(k: int, lam: float) -> float:
    """Poisson probability P(X = k) with mean *lam*."""
    _check_lambda(lam)
    if k < 0:
        return 0.0
    return math.exp(k * math.log(lam) - lam - math.lgamma(k + 1))


def poisson_cdf(k: int, lam: float) -> float:
    """Poisson cumulative probability P(X <= k)."""
    _check_lambda(lam)
    if k < 0:
        return 0.0
    return regularized_gamma_q(k + 1, lam)


def poisson_sf(k: int, lam: float) -> float:
    """Poisson survival probability P(X > k)."""
    _check_lambda(lam)
    if k < 0:
        return 1.0
    return regularized_gamma_p(k + 1, lam)


def exponential_pdf(x: float, rate: float = 1.0) -> float:
    """Exponential density with the given *rate* (1 / mean)."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    return rate * math.exp(-rate * x) if x >= 0 else 0.0


def exponential_cdf(x: float, rate: float = 1.0) -> float:
    """Exponential cumulative probability P(X <= x)."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    return 1.0 - math.exp(-rate * x) if x >= 0 else 0.0


def exponential_ppf(p: float, rate: float = 1.0) -> float:
    """Exponential quantile."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    return -math.log1p(-p) / rate


def uniform_pdf(x: float, low: float = 0.0, high: float = 1.0) -> float:
    """Uniform density on [low, high]."""
    if high <= low:
        raise ValueError("high must exceed low")
    return 1.0 / (high - low) if low <= x <= high else 0.0


def uniform_cdf(x: float, low: float = 0.0, high: float = 1.0) -> float:
    """Uniform cumulative probability P(X <= x)."""
    if high <= low:
        raise ValueError("high must exceed low")
    if x <= low:
        return 0.0
    if x >= high:
        return 1.0
    return (x - low) / (high - low)


def uniform_ppf(p: float, low: float = 0.0, high: float = 1.0) -> float:
    """Uniform quantile."""
    if high <= low:
        raise ValueError("high must exceed low")
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie between 0 and 1")
    return low + p * (high - low)


def beta_pdf(x: float, a: float, b: float) -> float:
    """Beta density with shape parameters a, b > 0."""
    if a <= 0 or b <= 0:
        raise ValueError("beta shape parameters must be positive")
    if x < 0.0 or x > 1.0:
        return 0.0
    if x == 0.0:
        return 0.0 if a > 1 else (float(b) if a == 1 else math.inf)
    if x == 1.0:
        return 0.0 if b > 1 else (float(a) if b == 1 else math.inf)
    log_pdf = ((a - 1.0) * math.log(x) + (b - 1.0) * math.log1p(-x)
               - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
    return math.exp(log_pdf)


def beta_cdf(x: float, a: float, b: float) -> float:
    """Beta cumulative probability P(X <= x)."""
    return regularized_incomplete_beta(x, a, b)


def gamma_pdf(x: float, shape: float, scale: float = 1.0) -> float:
    """Gamma density with the given *shape* and *scale*."""
    if shape <= 0 or scale <= 0:
        raise ValueError("shape and scale must be positive")
    if x < 0:
        return 0.0
    if x == 0:
        return 0.0 if shape > 1 else (1.0 / scale if shape == 1 else math.inf)
    log_pdf = ((shape - 1.0) * math.log(x) - x / scale
               - math.lgamma(shape) - shape * math.log(scale))
    return math.exp(log_pdf)


def gamma_cdf(x: float, shape: float, scale: float = 1.0) -> float:
    """Gamma cumulative probability P(X <= x)."""
    if shape <= 0 or scale <= 0:
        raise ValueError("shape and scale must be positive")
    if x <= 0:
        return 0.0
    return regularized_gamma_p(shape, x / scale)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


def pearson_r(x: Iterable[float], y: Iterable[float]) -> float:
    """Pearson product-moment correlation coefficient."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    if len(xs) < 2:
        raise ValueError("correlation needs at least two pairs")
    mx, my = mean(xs), mean(ys)
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    if sxx == 0.0 or syy == 0.0:
        raise ValueError("correlation is undefined for constant data")
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def spearman_rho(x: Iterable[float], y: Iterable[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks)."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    return pearson_r(_ranks(xs), _ranks(ys))


def kendall_tau(x: Iterable[float], y: Iterable[float]) -> float:
    """
    Kendall's tau-b rank correlation (tie-adjusted).

    O(n^2) pair counting -- exact and adequate for the sample sizes a
    data-analysis UI handles interactively.
    """
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    n = len(xs)
    if n < 2:
        raise ValueError("correlation needs at least two pairs")
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x)
                      * (concordant + discordant + ties_y))
    if denom == 0.0:
        raise ValueError("tau is undefined when all pairs are tied")
    return (concordant - discordant) / denom


def point_biserial_r(binary: Iterable[float],
                     continuous: Iterable[float]) -> float:
    """Point-biserial correlation between a 0/1 and a continuous variable."""
    bs = _as_floats(binary, "binary")
    if any(v not in (0.0, 1.0) for v in bs):
        raise ValueError("binary variable must contain only 0 and 1")
    return pearson_r(bs, continuous)


def partial_correlation(x: Iterable[float], y: Iterable[float],
                        z: Iterable[float]) -> float:
    """Correlation of x and y controlling for a single covariate z."""
    r_xy = pearson_r(x, y)
    r_xz = pearson_r(x, z)
    r_yz = pearson_r(y, z)
    denom = math.sqrt((1.0 - r_xz ** 2) * (1.0 - r_yz ** 2))
    if denom == 0.0:
        raise ValueError("partial correlation undefined: z is collinear")
    return max(-1.0, min(1.0, (r_xy - r_xz * r_yz) / denom))


def correlation_test(x: Iterable[float], y: Iterable[float],
                     method: str = "pearson",
                     alternative: str = "two-sided") -> Dict[str, float]:
    """
    Test H0: no correlation, for pearson / spearman / kendall.

    Pearson and Spearman use the t approximation with n-2 df; Kendall
    uses the normal approximation for tau under H0 (no-tie variance).
    """
    _check_alternative(alternative)
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    n = len(xs)
    if n < 3:
        raise ValueError("correlation test needs at least three pairs")
    if method == "pearson":
        r = pearson_r(xs, ys)
    elif method == "spearman":
        r = spearman_rho(xs, ys)
    elif method == "kendall":
        r = kendall_tau(xs, ys)
        var_tau = 2.0 * (2.0 * n + 5.0) / (9.0 * n * (n - 1.0))
        z = r / math.sqrt(var_tau)
        p = _p_from_statistic(z, normal_cdf, alternative)
        return {"coefficient": r, "statistic": z, "p_value": p,
                "n": float(n), "df": float(n - 2)}
    else:
        raise ValueError("method must be 'pearson', 'spearman' or 'kendall'")
    if abs(r) >= 1.0:
        return {"coefficient": r, "statistic": math.copysign(math.inf, r),
                "p_value": 0.0, "n": float(n), "df": float(n - 2)}
    t_stat = r * math.sqrt((n - 2) / (1.0 - r * r))
    p = _p_from_statistic(t_stat, lambda v: t_cdf(v, n - 2), alternative)
    return {"coefficient": r, "statistic": t_stat, "p_value": p,
            "n": float(n), "df": float(n - 2)}


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------


def z_test_one_sample(data: Iterable[float], mu0: float, sigma: float,
                      alternative: str = "two-sided") -> Dict[str, float]:
    """One-sample z-test with known population standard deviation."""
    _check_alternative(alternative)
    _check_sigma(sigma)
    values = _as_floats(data)
    n = len(values)
    z = (mean(values) - mu0) / (sigma / math.sqrt(n))
    return {"statistic": z,
            "p_value": _p_from_statistic(z, normal_cdf, alternative),
            "mean": mean(values), "mu0": float(mu0), "n": float(n),
            "standard_error": sigma / math.sqrt(n)}


def t_test_one_sample(data: Iterable[float], mu0: float = 0.0,
                      alternative: str = "two-sided") -> Dict[str, float]:
    """One-sample Student t-test of H0: mean == mu0."""
    _check_alternative(alternative)
    values = _as_floats(data)
    n = len(values)
    if n < 2:
        raise ValueError("t-test needs at least two values")
    se = stdev(values) / math.sqrt(n)
    if se == 0.0:
        raise ValueError("t-test is undefined for constant data")
    t_stat = (mean(values) - mu0) / se
    df = n - 1
    return {"statistic": t_stat,
            "p_value": _p_from_statistic(t_stat, lambda v: t_cdf(v, df),
                                         alternative),
            "df": float(df), "mean": mean(values), "mu0": float(mu0),
            "n": float(n), "standard_error": se,
            "cohens_d": (mean(values) - mu0) / stdev(values)}


def t_test_paired(x: Iterable[float], y: Iterable[float],
                  alternative: str = "two-sided") -> Dict[str, float]:
    """Paired-samples t-test on the within-pair differences x - y."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("paired samples must have the same length")
    diffs = [a - b for a, b in zip(xs, ys)]
    result = t_test_one_sample(diffs, 0.0, alternative)
    result["mean_difference"] = mean(diffs)
    return result


def t_test_independent(x: Iterable[float], y: Iterable[float],
                       equal_var: bool = False,
                       alternative: str = "two-sided") -> Dict[str, float]:
    """
    Independent two-sample t-test.

    ``equal_var=False`` (default) is Welch's test with the
    Welch-Satterthwaite degrees of freedom; ``True`` pools variances.
    """
    _check_alternative(alternative)
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("each sample needs at least two values")
    n1, n2 = len(xs), len(ys)
    m1, m2 = mean(xs), mean(ys)
    v1, v2 = variance(xs), variance(ys)
    if equal_var:
        pooled = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        se = math.sqrt(pooled * (1.0 / n1 + 1.0 / n2))
        df = float(n1 + n2 - 2)
    else:
        se = math.sqrt(v1 / n1 + v2 / n2)
        num = (v1 / n1 + v2 / n2) ** 2
        den = ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        df = num / den if den else float(n1 + n2 - 2)
    if se == 0.0:
        raise ValueError("t-test is undefined when both samples are constant")
    t_stat = (m1 - m2) / se
    return {"statistic": t_stat,
            "p_value": _p_from_statistic(t_stat, lambda v: t_cdf(v, df),
                                         alternative),
            "df": df, "mean_x": m1, "mean_y": m2,
            "mean_difference": m1 - m2, "standard_error": se,
            "n_x": float(n1), "n_y": float(n2),
            "cohens_d": cohens_d(xs, ys)}


def chi_square_goodness_of_fit(observed: Iterable[float],
                               expected: Optional[Iterable[float]] = None,
                               ) -> Dict[str, float]:
    """
    Chi-square goodness-of-fit test.

    Without *expected*, a uniform expectation is assumed.
    """
    obs = _as_floats(observed, "observed")
    if any(v < 0 for v in obs):
        raise ValueError("observed counts must be non-negative")
    if expected is None:
        exp = [math.fsum(obs) / len(obs)] * len(obs)
    else:
        exp = _as_floats(expected, "expected")
        if len(exp) != len(obs):
            raise ValueError("observed and expected must align")
    if any(e <= 0 for e in exp):
        raise ValueError("expected counts must be positive")
    if len(obs) < 2:
        raise ValueError("goodness-of-fit needs at least two categories")
    stat = math.fsum((o - e) ** 2 / e for o, e in zip(obs, exp))
    df = len(obs) - 1
    return {"statistic": stat, "p_value": chi2_sf(stat, df),
            "df": float(df), "n": math.fsum(obs)}


def chi_square_independence(table: Sequence[Sequence[float]],
                            ) -> Dict[str, object]:
    """
    Chi-square test of independence for a contingency table.

    Returns the statistic, p-value, df, the expected-count table and
    Cramer's V effect size.
    """
    rows = [[float(v) for v in row] for row in table]
    if len(rows) < 2 or any(len(r) < 2 for r in rows):
        raise ValueError("table must be at least 2x2")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("all rows must have the same length")
    if any(v < 0 for r in rows for v in r):
        raise ValueError("counts must be non-negative")
    r_totals = [math.fsum(r) for r in rows]
    c_totals = [math.fsum(rows[i][j] for i in range(len(rows)))
                for j in range(len(rows[0]))]
    total = math.fsum(r_totals)
    if total == 0 or any(t == 0 for t in r_totals + c_totals):
        raise ValueError("row and column totals must be positive")
    expected = [[r_totals[i] * c_totals[j] / total
                 for j in range(len(rows[0]))] for i in range(len(rows))]
    stat = math.fsum((rows[i][j] - expected[i][j]) ** 2 / expected[i][j]
                     for i in range(len(rows))
                     for j in range(len(rows[0])))
    df = (len(rows) - 1) * (len(rows[0]) - 1)
    return {"statistic": stat, "p_value": chi2_sf(stat, df),
            "df": float(df), "expected": expected, "n": total,
            "cramers_v": cramers_v(rows)}


def anova_one_way(groups: Sequence[Iterable[float]]) -> Dict[str, float]:
    """
    One-way ANOVA across two or more groups.

    Reports sums of squares, mean squares, F, p, eta-squared and
    omega-squared.
    """
    samples = [_as_floats(g, f"group {i}") for i, g in enumerate(groups)]
    if len(samples) < 2:
        raise ValueError("ANOVA needs at least two groups")
    if any(len(s) < 2 for s in samples):
        raise ValueError("each group needs at least two values")
    k = len(samples)
    n_total = sum(len(s) for s in samples)
    grand = math.fsum(math.fsum(s) for s in samples) / n_total
    ss_between = math.fsum(len(s) * (mean(s) - grand) ** 2 for s in samples)
    ss_within = math.fsum(sum_of_squares(s) for s in samples)
    ss_total = ss_between + ss_within
    df_between, df_within = k - 1, n_total - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    if ms_within == 0.0:
        raise ValueError("ANOVA is undefined with zero within-group variance")
    f_stat = ms_between / ms_within
    return {"statistic": f_stat, "f_statistic": f_stat,
            "p_value": f_sf(f_stat, df_between, df_within),
            "df_between": float(df_between), "df_within": float(df_within),
            "ss_between": ss_between, "ss_within": ss_within,
            "ss_total": ss_total, "ms_between": ms_between,
            "ms_within": ms_within,
            "eta_squared": ss_between / ss_total if ss_total else 0.0,
            "omega_squared": ((ss_between - df_between * ms_within)
                              / (ss_total + ms_within)),
            "grand_mean": grand, "n": float(n_total),
            "group_means": [mean(s) for s in samples]}


def kruskal_wallis(groups: Sequence[Iterable[float]]) -> Dict[str, float]:
    """Kruskal-Wallis H test (rank-based alternative to one-way ANOVA)."""
    samples = [_as_floats(g, f"group {i}") for i, g in enumerate(groups)]
    if len(samples) < 2:
        raise ValueError("Kruskal-Wallis needs at least two groups")
    pooled: List[float] = []
    for s in samples:
        pooled.extend(s)
    ranks = _ranks(pooled)
    n_total = len(pooled)
    offset = 0
    rank_term = 0.0
    for s in samples:
        r_sum = math.fsum(ranks[offset:offset + len(s)])
        rank_term += r_sum * r_sum / len(s)
        offset += len(s)
    h = (12.0 / (n_total * (n_total + 1.0))) * rank_term - 3.0 * (n_total + 1)
    tie = _tie_correction(pooled)
    correction = 1.0 - tie / (n_total ** 3 - n_total)
    if correction > 0:
        h /= correction
    df = len(samples) - 1
    return {"statistic": h, "p_value": chi2_sf(max(h, 0.0), df),
            "df": float(df), "n": float(n_total)}


def mann_whitney_u(x: Iterable[float], y: Iterable[float],
                   alternative: str = "two-sided") -> Dict[str, float]:
    """
    Mann-Whitney U test (normal approximation with tie and continuity
    corrections).  Reports U for x, the complementary U, z and p.
    """
    _check_alternative(alternative)
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    n1, n2 = len(xs), len(ys)
    pooled = xs + ys
    ranks = _ranks(pooled)
    r1 = math.fsum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    mu_u = n1 * n2 / 2.0
    n = n1 + n2
    tie = _tie_correction(pooled)
    var_u = (n1 * n2 / 12.0) * ((n + 1) - tie / (n * (n - 1.0)))
    if var_u <= 0:
        raise ValueError("Mann-Whitney is undefined when all values tie")
    diff = u1 - mu_u
    # continuity correction toward the mean
    diff -= 0.5 if diff > 0 else (-0.5 if diff < 0 else 0.0)
    z = diff / math.sqrt(var_u)
    return {"statistic": u1, "u_x": u1, "u_y": u2, "z": z,
            "p_value": _p_from_statistic(z, normal_cdf, alternative),
            "rank_sum_x": r1, "n_x": float(n1), "n_y": float(n2),
            "rank_biserial": 1.0 - 2.0 * u2 / (n1 * n2)}


def wilcoxon_signed_rank(x: Iterable[float],
                         y: Optional[Iterable[float]] = None,
                         alternative: str = "two-sided",
                         ) -> Dict[str, float]:
    """
    Wilcoxon signed-rank test.

    With *y* given, tests paired differences x - y; otherwise tests
    whether the median of *x* differs from zero.  Zero differences are
    dropped.  Normal approximation with tie correction.
    """
    _check_alternative(alternative)
    xs = _as_floats(x, "x")
    if y is not None:
        ys = _as_floats(y, "y")
        if len(xs) != len(ys):
            raise ValueError("paired samples must have the same length")
        diffs = [a - b for a, b in zip(xs, ys)]
    else:
        diffs = xs
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    if n == 0:
        raise ValueError("all differences are zero")
    ranks = _ranks([abs(d) for d in diffs])
    w_plus = math.fsum(r for r, d in zip(ranks, diffs) if d > 0)
    w_minus = math.fsum(r for r, d in zip(ranks, diffs) if d < 0)
    mu_w = n * (n + 1) / 4.0
    tie = _tie_correction([abs(d) for d in diffs])
    var_w = n * (n + 1) * (2 * n + 1) / 24.0 - tie / 48.0
    if var_w <= 0:
        raise ValueError("Wilcoxon variance is zero")
    diff = w_plus - mu_w
    diff -= 0.5 if diff > 0 else (-0.5 if diff < 0 else 0.0)
    z = diff / math.sqrt(var_w)
    return {"statistic": min(w_plus, w_minus), "w_plus": w_plus,
            "w_minus": w_minus, "z": z,
            "p_value": _p_from_statistic(z, normal_cdf, alternative),
            "n": float(n)}


def sign_test(x: Iterable[float], y: Optional[Iterable[float]] = None,
              alternative: str = "two-sided") -> Dict[str, float]:
    """Exact sign test (binomial) on paired differences or vs zero."""
    _check_alternative(alternative)
    xs = _as_floats(x, "x")
    if y is not None:
        ys = _as_floats(y, "y")
        if len(xs) != len(ys):
            raise ValueError("paired samples must have the same length")
        diffs = [a - b for a, b in zip(xs, ys)]
    else:
        diffs = xs
    positives = sum(1 for d in diffs if d > 0)
    negatives = sum(1 for d in diffs if d < 0)
    n = positives + negatives
    if n == 0:
        raise ValueError("all differences are zero")
    if alternative == "greater":
        p = binomial_sf(positives - 1, n, 0.5)
    elif alternative == "less":
        p = binomial_cdf(positives, n, 0.5)
    else:
        p = _clamp01(2.0 * min(binomial_cdf(positives, n, 0.5),
                               binomial_sf(positives - 1, n, 0.5)))
    return {"statistic": float(positives), "positives": float(positives),
            "negatives": float(negatives), "p_value": p, "n": float(n)}


def proportion_z_test_one(successes: int, n: int, p0: float = 0.5,
                          alternative: str = "two-sided",
                          ) -> Dict[str, float]:
    """One-sample z-test for a proportion against p0."""
    _check_alternative(alternative)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n with n > 0")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must lie strictly between 0 and 1")
    p_hat = successes / n
    se = math.sqrt(p0 * (1.0 - p0) / n)
    z = (p_hat - p0) / se
    return {"statistic": z,
            "p_value": _p_from_statistic(z, normal_cdf, alternative),
            "proportion": p_hat, "p0": float(p0), "n": float(n),
            "standard_error": se}


def proportion_z_test_two(successes1: int, n1: int, successes2: int,
                          n2: int, alternative: str = "two-sided",
                          ) -> Dict[str, float]:
    """Two-sample z-test for equality of proportions (pooled SE)."""
    _check_alternative(alternative)
    for s, n in ((successes1, n1), (successes2, n2)):
        if n <= 0 or not 0 <= s <= n:
            raise ValueError("need 0 <= successes <= n with n > 0")
    p1, p2 = successes1 / n1, successes2 / n2
    pooled = (successes1 + successes2) / (n1 + n2)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        raise ValueError("test undefined when pooled proportion is 0 or 1")
    z = (p1 - p2) / se
    return {"statistic": z,
            "p_value": _p_from_statistic(z, normal_cdf, alternative),
            "proportion_1": p1, "proportion_2": p2,
            "difference": p1 - p2, "standard_error": se,
            "chi_square": z * z}


def kolmogorov_smirnov_normal(data: Iterable[float],
                              mu: Optional[float] = None,
                              sigma: Optional[float] = None,
                              ) -> Dict[str, float]:
    """
    One-sample Kolmogorov-Smirnov test against a normal distribution.

    Parameters default to the sample mean / standard deviation (in
    which case the p-value is approximate -- the Lilliefors caveat).
    The p-value uses the Kolmogorov distribution series with the
    Stephens finite-sample adjustment.
    """
    values = sorted(_as_floats(data))
    n = len(values)
    mu = mean(values) if mu is None else float(mu)
    sigma = stdev(values) if sigma is None else float(sigma)
    _check_sigma(sigma)
    d_stat = 0.0
    for i, v in enumerate(values):
        cdf_v = normal_cdf(v, mu, sigma)
        d_stat = max(d_stat, abs((i + 1) / n - cdf_v),
                     abs(cdf_v - i / n))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d_stat
    # Kolmogorov survival series: 2 * sum (-1)^(k-1) exp(-2 k^2 lam^2)
    total = 0.0
    for k in range(1, 101):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1.0e-12:
            break
    return {"statistic": d_stat, "p_value": _clamp01(total),
            "n": float(n), "mu": mu, "sigma": sigma}


def levene_test(groups: Sequence[Iterable[float]],
                center: str = "mean") -> Dict[str, float]:
    """
    Levene's test for equal variances (``center='median'`` gives the
    Brown-Forsythe variant): one-way ANOVA on absolute deviations.
    """
    samples = [_as_floats(g, f"group {i}") for i, g in enumerate(groups)]
    if len(samples) < 2:
        raise ValueError("Levene's test needs at least two groups")
    if center not in ("mean", "median"):
        raise ValueError("center must be 'mean' or 'median'")
    deviations = []
    for s in samples:
        c = mean(s) if center == "mean" else median(s)
        deviations.append([abs(v - c) for v in s])
    result = anova_one_way(deviations)
    return {"statistic": result["statistic"],
            "p_value": result["p_value"],
            "df_between": result["df_between"],
            "df_within": result["df_within"]}


def jarque_bera(data: Iterable[float]) -> Dict[str, float]:
    """Jarque-Bera normality test from skewness and excess kurtosis."""
    values = _as_floats(data)
    n = len(values)
    if n < 4:
        raise ValueError("Jarque-Bera needs at least four values")
    s = skewness(values, bias_corrected=False)
    k = kurtosis(values, excess=True, bias_corrected=False)
    stat = n / 6.0 * (s * s + k * k / 4.0)
    return {"statistic": stat, "p_value": chi2_sf(stat, 2),
            "skewness": s, "kurtosis": k, "n": float(n)}


# ---------------------------------------------------------------------------
# Small dense linear algebra (for OLS)
# ---------------------------------------------------------------------------


def _transpose(matrix: List[List[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*matrix)]


def _mat_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    rows, inner, cols = len(a), len(b), len(b[0])
    return [[math.fsum(a[i][k] * b[k][j] for k in range(inner))
             for j in range(cols)] for i in range(rows)]


def _mat_vec_mul(a: List[List[float]], v: List[float]) -> List[float]:
    return [math.fsum(row[k] * v[k] for k in range(len(v))) for row in a]


def _invert(matrix: List[List[float]]) -> List[List[float]]:
    """
    Invert a square matrix by Gauss-Jordan elimination with partial
    pivoting.  Raises ValueError for (near-)singular matrices, which
    in regression terms means perfect multicollinearity.
    """
    n = len(matrix)
    aug = [list(matrix[i]) + [1.0 if i == j else 0.0 for j in range(n)]
           for i in range(n)]
    scale = max((abs(v) for row in matrix for v in row), default=0.0)
    tol = 1.0e-12 * scale if scale else 1.0e-12
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < tol:
            raise ValueError(
                "design matrix is singular (perfect multicollinearity)")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col] != 0.0:
                factor = aug[row][col]
                aug[row] = [v - factor * w
                            for v, w in zip(aug[row], aug[col])]
    return [row[n:] for row in aug]


def _design_matrix(predictors: List[List[float]],
                   add_intercept: bool) -> List[List[float]]:
    """Rows = observations; predictors are columns."""
    n = len(predictors[0])
    rows = []
    for i in range(n):
        row = [1.0] if add_intercept else []
        row.extend(col[i] for col in predictors)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def multiple_regression(y: Iterable[float],
                        predictors: Sequence[Iterable[float]],
                        add_intercept: bool = True,
                        confidence: float = 0.95) -> Dict[str, object]:
    """
    Ordinary-least-squares multiple regression.

    ``predictors`` is a sequence of predictor columns, each the same
    length as *y*.  Returns coefficients with standard errors,
    t-values, p-values and confidence intervals, fitted values,
    residuals, R^2 / adjusted R^2, the overall F test, error metrics
    (MSE, RMSE, MAE) and everything :func:`regression_diagnostics`
    needs.
    """
    _check_confidence(confidence)
    ys = _as_floats(y, "y")
    cols = [_as_floats(c, f"predictor {i}")
            for i, c in enumerate(predictors)]
    if not cols:
        raise ValueError("at least one predictor column is required")
    if any(len(c) != len(ys) for c in cols):
        raise ValueError("every predictor must match the length of y")
    n = len(ys)
    design = _design_matrix(cols, add_intercept)
    p = len(design[0])  # number of estimated parameters
    if n <= p:
        raise ValueError("need more observations than parameters")
    xt = _transpose(design)
    xtx_inv = _invert(_mat_mul(xt, design))
    beta = _mat_vec_mul(xtx_inv, _mat_vec_mul(xt, ys))
    fitted = _mat_vec_mul(design, beta)
    residuals = [a - b for a, b in zip(ys, fitted)]
    ss_res = math.fsum(r * r for r in residuals)
    ss_tot = sum_of_squares(ys)
    if ss_tot == 0.0:
        raise ValueError("y is constant; regression is meaningless")
    r2 = 1.0 - ss_res / ss_tot
    df_res = n - p
    df_model = p - 1 if add_intercept else p
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_res
    mse = ss_res / df_res
    sigma = math.sqrt(mse)
    std_errors = [math.sqrt(max(mse * xtx_inv[i][i], 0.0))
                  for i in range(p)]
    t_values = [beta[i] / std_errors[i] if std_errors[i] else math.inf
                for i in range(p)]
    p_values = [_p_from_statistic(t, lambda v: t_cdf(v, df_res),
                                  "two-sided") for t in t_values]
    t_crit = t_ppf(0.5 + confidence / 2.0, df_res)
    ci = [(beta[i] - t_crit * std_errors[i],
           beta[i] + t_crit * std_errors[i]) for i in range(p)]
    if df_model > 0 and ss_res > 0:
        f_stat = ((ss_tot - ss_res) / df_model) / mse
        f_p = f_sf(f_stat, df_model, df_res)
    elif ss_res == 0.0:
        f_stat, f_p = math.inf, 0.0
    else:
        f_stat, f_p = 0.0, 1.0
    return {
        "coefficients": beta,
        "std_errors": std_errors,
        "t_values": t_values,
        "p_values": p_values,
        "confidence_intervals": ci,
        "confidence": confidence,
        "fitted": fitted,
        "residuals": residuals,
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "f_statistic": f_stat,
        "f_p_value": f_p,
        "df_model": float(df_model),
        "df_residual": float(df_res),
        "mse": mse,
        "rmse": sigma,
        "residual_std_error": sigma,
        "mae": mean([abs(r) for r in residuals]),
        "ss_residual": ss_res,
        "ss_total": ss_tot,
        "n": float(n),
        "add_intercept": add_intercept,
        "_design": design,
        "_xtx_inv": xtx_inv,
        "_y": ys,
        "_predictors": cols,
    }


def linear_regression(x: Iterable[float], y: Iterable[float],
                      confidence: float = 0.95) -> Dict[str, object]:
    """
    Simple linear regression y ~ x with slope/intercept inference,
    Pearson r and the same diagnostics payload as
    :func:`multiple_regression`.
    """
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) != len(ys):
        raise ValueError("x and y must have the same length")
    result = multiple_regression(ys, [xs], add_intercept=True,
                                 confidence=confidence)
    result["intercept"] = result["coefficients"][0]
    result["slope"] = result["coefficients"][1]
    result["slope_std_error"] = result["std_errors"][1]
    result["intercept_std_error"] = result["std_errors"][0]
    result["slope_p_value"] = result["p_values"][1]
    result["r"] = pearson_r(xs, ys)
    return result


def predict(model: Dict[str, object],
            predictors: Sequence[Iterable[float]]) -> List[float]:
    """Predict responses for new predictor columns using a fitted model."""
    cols = [_as_floats(c, f"predictor {i}")
            for i, c in enumerate(predictors)]
    beta = model["coefficients"]  # type: ignore[assignment]
    expected = len(beta) - (1 if model["add_intercept"] else 0)
    if len(cols) != expected:
        raise ValueError(
            f"model expects {expected} predictor columns, got {len(cols)}")
    design = _design_matrix(cols, bool(model["add_intercept"]))
    return _mat_vec_mul(design, list(beta))  # type: ignore[arg-type]


def prediction_interval(model: Dict[str, object],
                        predictor_row: Sequence[float],
                        confidence: float = 0.95,
                        kind: str = "prediction",
                        ) -> Tuple[float, float, float]:
    """
    Interval for a single new predictor row.

    ``kind='prediction'`` covers a future observation;
    ``kind='confidence'`` covers the mean response.  Returns
    (point estimate, lower, upper).
    """
    _check_confidence(confidence)
    if kind not in ("prediction", "confidence"):
        raise ValueError("kind must be 'prediction' or 'confidence'")
    row = ([1.0] if model["add_intercept"] else []) + \
        [float(v) for v in predictor_row]
    beta = list(model["coefficients"])  # type: ignore[arg-type]
    if len(row) != len(beta):
        raise ValueError("predictor_row has the wrong length")
    point = math.fsum(a * b for a, b in zip(row, beta))
    xtx_inv = model["_xtx_inv"]  # type: ignore[assignment]
    leverage = math.fsum(row[i] * xtx_inv[i][j] * row[j]
                         for i in range(len(row))
                         for j in range(len(row)))
    mse = float(model["mse"])  # type: ignore[arg-type]
    df = float(model["df_residual"])  # type: ignore[arg-type]
    t_crit = t_ppf(0.5 + confidence / 2.0, df)
    var = mse * (leverage + (1.0 if kind == "prediction" else 0.0))
    half = t_crit * math.sqrt(var)
    return point, point - half, point + half


def leverage_values(model: Dict[str, object]) -> List[float]:
    """Hat-matrix diagonal (leverage) for each training observation."""
    design = model["_design"]  # type: ignore[assignment]
    xtx_inv = model["_xtx_inv"]  # type: ignore[assignment]
    p = len(design[0])
    return [math.fsum(row[i] * xtx_inv[i][j] * row[j]
                      for i in range(p) for j in range(p))
            for row in design]


def cooks_distance(model: Dict[str, object]) -> List[float]:
    """Cook's distance for each training observation."""
    residuals = list(model["residuals"])  # type: ignore[arg-type]
    p = len(model["coefficients"])  # type: ignore[arg-type]
    mse = float(model["mse"])  # type: ignore[arg-type]
    if mse == 0.0:
        return [0.0] * len(residuals)
    hats = leverage_values(model)
    result = []
    for r, h in zip(residuals, hats):
        if h >= 1.0:
            result.append(math.inf)
        else:
            result.append((r * r / (p * mse)) * (h / (1.0 - h) ** 2))
    return result


def variance_inflation_factors(predictors: Sequence[Iterable[float]],
                               ) -> List[float]:
    """
    Variance inflation factor per predictor column:
    VIF_j = 1 / (1 - R_j^2) from regressing column j on the rest.
    A single predictor has VIF 1 by definition.
    """
    cols = [_as_floats(c, f"predictor {i}")
            for i, c in enumerate(predictors)]
    if not cols:
        raise ValueError("at least one predictor column is required")
    if len(cols) == 1:
        return [1.0]
    vifs: List[float] = []
    for j, col in enumerate(cols):
        others = [c for i, c in enumerate(cols) if i != j]
        try:
            r2 = float(multiple_regression(col, others)["r_squared"])
        except ValueError:
            vifs.append(math.inf)
            continue
        vifs.append(math.inf if r2 >= 1.0 - 1.0e-12 else 1.0 / (1.0 - r2))
    return vifs


def durbin_watson(residuals: Iterable[float]) -> float:
    """
    Durbin-Watson statistic for first-order autocorrelation of
    residuals (in observation order).  ~2 means no autocorrelation,
    toward 0 positive, toward 4 negative.
    """
    res = _as_floats(residuals, "residuals")
    if len(res) < 2:
        raise ValueError("Durbin-Watson needs at least two residuals")
    denom = math.fsum(r * r for r in res)
    if denom == 0.0:
        raise ValueError("Durbin-Watson is undefined for zero residuals")
    numer = math.fsum((res[i] - res[i - 1]) ** 2
                      for i in range(1, len(res)))
    return numer / denom


def breusch_pagan(model: Dict[str, object]) -> Dict[str, float]:
    """
    Breusch-Pagan test for heteroscedasticity: LM = n * R^2 from
    regressing squared residuals on the predictors, chi-square with
    df = number of predictors under homoscedasticity.
    """
    residuals = list(model["residuals"])  # type: ignore[arg-type]
    predictors = model["_predictors"]  # type: ignore[assignment]
    squared = [r * r for r in residuals]
    if pvariance(squared) == 0.0:
        return {"statistic": 0.0, "p_value": 1.0,
                "df": float(len(predictors))}
    aux = multiple_regression(squared, predictors,
                              add_intercept=bool(model["add_intercept"]))
    lm = len(residuals) * float(aux["r_squared"])
    df = len(predictors)
    return {"statistic": lm, "p_value": chi2_sf(lm, df), "df": float(df)}


def regression_diagnostics(model: Dict[str, object]) -> Dict[str, object]:
    """
    Full diagnostic bundle for a fitted regression model:
    standardised residuals, leverage, Cook's distance, VIFs,
    Durbin-Watson, Breusch-Pagan, Jarque-Bera on residuals and the
    headline fit statistics.
    """
    residuals = list(model["residuals"])  # type: ignore[arg-type]
    sigma = float(model["residual_std_error"])  # type: ignore[arg-type]
    hats = leverage_values(model)
    std_residuals = []
    for r, h in zip(residuals, hats):
        denom = sigma * math.sqrt(max(1.0 - h, 1.0e-12))
        std_residuals.append(r / denom if denom else 0.0)
    cooks = cooks_distance(model)
    n = len(residuals)
    return {
        "r_squared": model["r_squared"],
        "adj_r_squared": model["adj_r_squared"],
        "rmse": model["rmse"],
        "mae": model["mae"],
        "residuals": residuals,
        "standardized_residuals": std_residuals,
        "leverage": hats,
        "cooks_distance": cooks,
        "max_cooks_distance": max(cooks) if cooks else 0.0,
        "influential_points": [i for i, d in enumerate(cooks)
                               if d > 4.0 / n],
        "vif": variance_inflation_factors(
            model["_predictors"]),  # type: ignore[arg-type]
        "durbin_watson": durbin_watson(residuals)
        if any(r != 0.0 for r in residuals) else 2.0,
        "breusch_pagan": breusch_pagan(model),
        "jarque_bera": jarque_bera(residuals) if n >= 4 else None,
        "residual_mean": mean(residuals),
        "residual_stdev": stdev(residuals) if n >= 2 else 0.0,
    }


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def mean_confidence_interval(data: Iterable[float],
                             confidence: float = 0.95,
                             sigma: Optional[float] = None,
                             ) -> Tuple[float, float, float]:
    """
    CI for a population mean.  Uses the t distribution unless the
    population *sigma* is supplied (then z).  Returns
    (estimate, lower, upper).
    """
    _check_confidence(confidence)
    values = _as_floats(data)
    n = len(values)
    if sigma is None and n < 2:
        raise ValueError("t interval needs at least two values")
    mu = mean(values)
    alpha = 1.0 - confidence
    if sigma is not None:
        _check_sigma(sigma)
        crit = normal_ppf(1.0 - alpha / 2.0)
        half = crit * sigma / math.sqrt(n)
    else:
        crit = t_ppf(1.0 - alpha / 2.0, n - 1)
        half = crit * stdev(values) / math.sqrt(n)
    return mu, mu - half, mu + half


def proportion_confidence_interval(successes: int, n: int,
                                   confidence: float = 0.95,
                                   ) -> Tuple[float, float, float]:
    """Wald (normal-approximation) CI for a proportion."""
    _check_confidence(confidence)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n with n > 0")
    p_hat = successes / n
    z = normal_ppf(0.5 + confidence / 2.0)
    half = z * math.sqrt(p_hat * (1.0 - p_hat) / n)
    return p_hat, max(0.0, p_hat - half), min(1.0, p_hat + half)


def wilson_interval(successes: int, n: int,
                    confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Wilson score interval for a proportion -- better coverage than
    Wald, especially near 0 or 1.  Returns (p_hat, lower, upper).
    """
    _check_confidence(confidence)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("need 0 <= successes <= n with n > 0")
    p_hat = successes / n
    z = normal_ppf(0.5 + confidence / 2.0)
    denom = 1.0 + z * z / n
    centre = (p_hat + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n
                                   + z * z / (4.0 * n * n))
    return p_hat, max(0.0, centre - half), min(1.0, centre + half)


def difference_of_means_ci(x: Iterable[float], y: Iterable[float],
                           confidence: float = 0.95,
                           equal_var: bool = False,
                           ) -> Tuple[float, float, float]:
    """CI for mean(x) - mean(y); Welch by default, pooled on request."""
    _check_confidence(confidence)
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    test = t_test_independent(xs, ys, equal_var=equal_var)
    diff = float(test["mean_difference"])
    crit = t_ppf(0.5 + confidence / 2.0, float(test["df"]))
    half = crit * float(test["standard_error"])
    return diff, diff - half, diff + half


def difference_of_proportions_ci(successes1: int, n1: int,
                                 successes2: int, n2: int,
                                 confidence: float = 0.95,
                                 ) -> Tuple[float, float, float]:
    """Wald CI for p1 - p2 using the unpooled standard error."""
    _check_confidence(confidence)
    for s, n in ((successes1, n1), (successes2, n2)):
        if n <= 0 or not 0 <= s <= n:
            raise ValueError("need 0 <= successes <= n with n > 0")
    p1, p2 = successes1 / n1, successes2 / n2
    se = math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
    z = normal_ppf(0.5 + confidence / 2.0)
    diff = p1 - p2
    return diff, diff - z * se, diff + z * se


def variance_confidence_interval(data: Iterable[float],
                                 confidence: float = 0.95,
                                 ) -> Tuple[float, float, float]:
    """Chi-square CI for a population variance (normality assumed)."""
    _check_confidence(confidence)
    values = _as_floats(data)
    n = len(values)
    if n < 2:
        raise ValueError("variance interval needs at least two values")
    alpha = 1.0 - confidence
    ss = sum_of_squares(values)
    lower = ss / chi2_ppf(1.0 - alpha / 2.0, n - 1)
    upper = ss / chi2_ppf(alpha / 2.0, n - 1)
    return variance(values), lower, upper


# ---------------------------------------------------------------------------
# Effect sizes
# ---------------------------------------------------------------------------


def cohens_d(x: Iterable[float], y: Iterable[float]) -> float:
    """Cohen's d: mean difference over the pooled standard deviation."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("each sample needs at least two values")
    pooled_var = (((len(xs) - 1) * variance(xs)
                   + (len(ys) - 1) * variance(ys))
                  / (len(xs) + len(ys) - 2))
    if pooled_var == 0.0:
        raise ValueError("Cohen's d is undefined for constant samples")
    return (mean(xs) - mean(ys)) / math.sqrt(pooled_var)


def hedges_g(x: Iterable[float], y: Iterable[float]) -> float:
    """Hedges' g: small-sample bias-corrected Cohen's d."""
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    df = len(xs) + len(ys) - 2
    if df < 1:
        raise ValueError("each sample needs at least two values")
    correction = 1.0 - 3.0 / (4.0 * df - 1.0)
    return correction * cohens_d(xs, ys)


def glass_delta(x: Iterable[float], control: Iterable[float]) -> float:
    """Glass's delta: mean difference over the control group's SD."""
    xs, cs = _as_floats(x, "x"), _as_floats(control, "control")
    sd = stdev(cs)
    if sd == 0.0:
        raise ValueError("Glass's delta is undefined for a constant control")
    return (mean(xs) - mean(cs)) / sd


def eta_squared(groups: Sequence[Iterable[float]]) -> float:
    """Eta-squared from a one-way layout: SS_between / SS_total."""
    return float(anova_one_way(groups)["eta_squared"])


def omega_squared(groups: Sequence[Iterable[float]]) -> float:
    """Omega-squared (less biased than eta-squared) for one-way ANOVA."""
    return float(anova_one_way(groups)["omega_squared"])


def cramers_v(table: Sequence[Sequence[float]]) -> float:
    """Cramer's V association strength for a contingency table."""
    rows = [[float(v) for v in row] for row in table]
    if len(rows) < 2 or any(len(r) < 2 for r in rows):
        raise ValueError("table must be at least 2x2")
    # Recompute the chi-square statistic without recursing into the
    # independence test (which itself reports Cramer's V).
    r_totals = [math.fsum(r) for r in rows]
    c_totals = [math.fsum(rows[i][j] for i in range(len(rows)))
                for j in range(len(rows[0]))]
    total = math.fsum(r_totals)
    if total == 0:
        raise ValueError("table total must be positive")
    stat = 0.0
    for i in range(len(rows)):
        for j in range(len(rows[0])):
            expected = r_totals[i] * c_totals[j] / total
            if expected <= 0:
                raise ValueError("row and column totals must be positive")
            stat += (rows[i][j] - expected) ** 2 / expected
    k = min(len(rows), len(rows[0])) - 1
    return math.sqrt(stat / (total * k))


def phi_coefficient(table: Sequence[Sequence[float]]) -> float:
    """Phi coefficient for a 2x2 table (signed)."""
    rows = [[float(v) for v in row] for row in table]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("phi requires a 2x2 table")
    (a, b), (c, d) = rows
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0.0:
        raise ValueError("phi is undefined with an empty margin")
    return (a * d - b * c) / denom


def odds_ratio(table: Sequence[Sequence[float]]) -> float:
    """Odds ratio (a*d)/(b*c) of a 2x2 table [[a, b], [c, d]]."""
    rows = [[float(v) for v in row] for row in table]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("odds ratio requires a 2x2 table")
    (a, b), (c, d) = rows
    if b * c == 0:
        return math.inf if a * d > 0 else float("nan")
    return (a * d) / (b * c)


def risk_ratio(table: Sequence[Sequence[float]]) -> float:
    """Risk (relative-risk) ratio of a 2x2 table [[a, b], [c, d]]."""
    rows = [[float(v) for v in row] for row in table]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("risk ratio requires a 2x2 table")
    (a, b), (c, d) = rows
    if a + b == 0 or c + d == 0:
        raise ValueError("row totals must be positive")
    risk2 = c / (c + d)
    if risk2 == 0:
        return math.inf if a > 0 else float("nan")
    return (a / (a + b)) / risk2


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size between two proportions."""
    for p in (p1, p2):
        if not 0.0 <= p <= 1.0:
            raise ValueError("proportions must lie between 0 and 1")
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def r_to_d(r: float) -> float:
    """Convert a correlation r to Cohen's d (equal group sizes)."""
    if not -1.0 < r < 1.0:
        raise ValueError("r must lie strictly between -1 and 1")
    return 2.0 * r / math.sqrt(1.0 - r * r)


def d_to_r(d: float) -> float:
    """Convert Cohen's d to a correlation r (equal group sizes)."""
    return d / math.sqrt(d * d + 4.0)


# ---------------------------------------------------------------------------
# Resampling, sample size and power
# ---------------------------------------------------------------------------


def bootstrap_ci(data: Iterable[float], statistic=mean,
                 confidence: float = 0.95, n_resamples: int = 2000,
                 seed: Optional[int] = None,
                 ) -> Tuple[float, float, float]:
    """
    Percentile bootstrap CI for an arbitrary statistic of the data.

    Seedable for reproducibility.  Returns (estimate, lower, upper).
    """
    _check_confidence(confidence)
    values = _as_floats(data)
    if n_resamples < 100:
        raise ValueError("n_resamples should be at least 100")
    rng = random.Random(seed)
    n = len(values)
    estimates = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        estimates.append(float(statistic(sample)))
    alpha = 1.0 - confidence
    lower = quantile(estimates, alpha / 2.0)
    upper = quantile(estimates, 1.0 - alpha / 2.0)
    return float(statistic(values)), lower, upper


def permutation_test(x: Iterable[float], y: Iterable[float],
                     n_permutations: int = 5000,
                     alternative: str = "two-sided",
                     seed: Optional[int] = None) -> Dict[str, float]:
    """
    Two-sample permutation test on the difference of means.

    The p-value uses the (count + 1) / (permutations + 1) correction
    so it is never reported as exactly zero.
    """
    _check_alternative(alternative)
    xs, ys = _as_floats(x, "x"), _as_floats(y, "y")
    if n_permutations < 100:
        raise ValueError("n_permutations should be at least 100")
    observed = mean(xs) - mean(ys)
    pooled = xs + ys
    n1 = len(xs)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        diff = mean(pooled[:n1]) - mean(pooled[n1:])
        if alternative == "two-sided" and abs(diff) >= abs(observed):
            extreme += 1
        elif alternative == "greater" and diff >= observed:
            extreme += 1
        elif alternative == "less" and diff <= observed:
            extreme += 1
    p = (extreme + 1) / (n_permutations + 1)
    return {"statistic": observed, "mean_difference": observed,
            "p_value": p, "n_permutations": float(n_permutations)}


def sample_size_for_mean(sigma: float, margin: float,
                         confidence: float = 0.95) -> int:
    """Sample size to estimate a mean within +/- margin (known sigma)."""
    _check_confidence(confidence)
    _check_sigma(sigma)
    if margin <= 0:
        raise ValueError("margin must be positive")
    z = normal_ppf(0.5 + confidence / 2.0)
    return int(math.ceil((z * sigma / margin) ** 2))


def sample_size_for_proportion(margin: float, confidence: float = 0.95,
                               p: float = 0.5) -> int:
    """Sample size to estimate a proportion within +/- margin."""
    _check_confidence(confidence)
    if margin <= 0:
        raise ValueError("margin must be positive")
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    z = normal_ppf(0.5 + confidence / 2.0)
    return int(math.ceil(z * z * p * (1.0 - p) / (margin * margin)))


def power_one_sample_t(effect_size: float, n: int,
                       alpha: float = 0.05) -> float:
    """
    Approximate power of a two-sided one-sample t-test.

    Normal approximation with the t critical value: adequate for
    planning; *effect_size* is Cohen's d.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie between 0 and 1")
    crit = t_ppf(1.0 - alpha / 2.0, n - 1)
    ncp = abs(effect_size) * math.sqrt(n)
    return _clamp01(normal_cdf(ncp - crit) + normal_cdf(-ncp - crit))
