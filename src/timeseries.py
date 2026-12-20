"""
timeseries.py - Pure-stdlib time series analysis module.

Module 3/8 of the Mega Data Analysis Platform.

Provides, with no third-party dependencies:

* Descriptive helpers (mean, variance, median, quantiles)
* Differencing (regular, seasonal, inverse)
* Moving averages (simple, weighted, exponential, centered, cumulative)
* Classical decomposition (additive / multiplicative)
* Exponential smoothing (SES, Holt, damped Holt, Holt-Winters)
* Autoregressive AR(p) fitting and forecasting via OLS
* Autocorrelation (ACF) and partial autocorrelation (PACF)
* Anomaly detection (z-score, IQR, MAD, residual, rolling)
* Changepoint detection (CUSUM, binary segmentation, variance)
* Forecast evaluation (MAE, RMSE, MAPE, sMAPE, MASE, ...)
* Backtesting (rolling-origin / expanding / sliding window)

All public functions accept plain ``list[float]`` (or tuples) and return
plain Python floats / lists / dicts / dataclasses, so the module composes
easily with CSV, JSON, or any other part of the platform.

Conventions
-----------
* ``None`` is used inside aligned output series where a value is not
  defined (e.g. the first ``window-1`` points of a moving average).
  Forecast / fitted-value lists that are meant to be compared directly
  with observations use the same convention.
* Functions raise ``ValueError`` on empty, too-short, or otherwise
  invalid input rather than silently returning nonsense.
* No randomness is used anywhere; every result is deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    # helpers
    "mean", "variance", "std_dev", "median", "quantile", "percentile",
    "linear_trend", "detrend",
    # differencing
    "difference", "seasonal_difference", "inverse_difference",
    "log_transform", "exp_transform",
    # moving averages
    "simple_moving_average", "weighted_moving_average",
    "exponential_moving_average", "centered_moving_average",
    "cumulative_moving_average", "double_moving_average",
    "triangular_moving_average",
    # decomposition
    "seasonal_indices", "classical_decomposition", "deseasonalize",
    "Decomposition",
    # exponential smoothing
    "simple_exponential_smoothing", "holt_linear_trend",
    "damped_holt", "holt_winters", "SESResult", "HoltResult",
    "HoltWintersResult",
    # AR
    "fit_ar", "forecast_ar", "ARModel", "select_ar_order",
    # autocorrelation
    "autocovariance", "acf", "pacf", "ljung_box",
    # anomalies
    "zscore_anomalies", "iqr_anomalies", "mad_anomalies",
    "residual_anomalies", "rolling_zscore_anomalies", "Anomaly",
    # changepoints
    "cusum", "detect_changepoints_mean", "detect_changepoints_variance",
    "binary_segmentation",
    # evaluation
    "mae", "mse", "rmse", "mape", "smape", "bias", "r_squared",
    "mase", "evaluate_forecast",
    # backtesting
    "train_test_split_ts", "rolling_origin_backtest",
    "expanding_window_splits", "sliding_window_splits", "BacktestResult",
    # naive forecasters (useful baselines for backtesting)
    "naive_forecast", "seasonal_naive_forecast", "mean_forecast",
    "drift_forecast",
]

Series = Sequence[float]
MaybeSeries = List[Optional[float]]


# ======================================================================
# Validation & descriptive helpers
# ======================================================================

def _validate_series(x: Series, min_len: int = 1, name: str = "series") -> List[float]:
    """Return ``x`` as a list of floats, raising on bad input."""
    if x is None:
        raise ValueError(f"{name} must not be None")
    vals = [float(v) for v in x]
    if len(vals) < min_len:
        raise ValueError(f"{name} needs at least {min_len} points, got {len(vals)}")
    for v in vals:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{name} contains NaN or infinite values")
    return vals


def _validate_pair(actual: Series, predicted: Series) -> Tuple[List[float], List[float]]:
    a = _validate_series(actual, 1, "actual")
    p = _validate_series(predicted, 1, "predicted")
    if len(a) != len(p):
        raise ValueError(f"actual ({len(a)}) and predicted ({len(p)}) lengths differ")
    return a, p


def mean(x: Series) -> float:
    """Arithmetic mean."""
    vals = _validate_series(x, 1)
    return sum(vals) / len(vals)


def variance(x: Series, ddof: int = 0) -> float:
    """Variance with ``ddof`` delta degrees of freedom (0=population)."""
    vals = _validate_series(x, 1)
    if ddof < 0 or ddof >= len(vals):
        raise ValueError("ddof must be >= 0 and < len(series)")
    m = sum(vals) / len(vals)
    return sum((v - m) ** 2 for v in vals) / (len(vals) - ddof)


def std_dev(x: Series, ddof: int = 0) -> float:
    """Standard deviation."""
    return math.sqrt(variance(x, ddof=ddof))


def median(x: Series) -> float:
    """Median (50th percentile)."""
    return quantile(x, 0.5)


def quantile(x: Series, q: float) -> float:
    """
    Quantile with linear interpolation (the common 'type 7' method,
    matching numpy's default).
    """
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    vals = sorted(_validate_series(x, 1))
    if len(vals) == 1:
        return vals[0]
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def percentile(x: Series, p: float) -> float:
    """Percentile, ``p`` in [0, 100]."""
    if not 0.0 <= p <= 100.0:
        raise ValueError("p must be in [0, 100]")
    return quantile(x, p / 100.0)


def linear_trend(x: Series) -> Tuple[float, float]:
    """
    Least-squares linear trend ``y = intercept + slope * t`` for
    ``t = 0..n-1``. Returns ``(intercept, slope)``.
    """
    vals = _validate_series(x, 2)
    n = len(vals)
    t_mean = (n - 1) / 2.0
    y_mean = sum(vals) / n
    num = sum((t - t_mean) * (y - y_mean) for t, y in enumerate(vals))
    den = sum((t - t_mean) ** 2 for t in range(n))
    slope = num / den if den else 0.0
    intercept = y_mean - slope * t_mean
    return intercept, slope


def detrend(x: Series) -> List[float]:
    """Remove the least-squares linear trend."""
    vals = _validate_series(x, 2)
    intercept, slope = linear_trend(vals)
    return [y - (intercept + slope * t) for t, y in enumerate(vals)]


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """
    Solve ``A x = b`` by Gaussian elimination with partial pivoting.
    Used for AR(p) OLS normal equations. Raises on a singular system.
    """
    n = len(b)
    # Augmented matrix copy.
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular matrix: cannot solve linear system")
        m[col], m[pivot] = m[pivot], m[col]
        piv = m[col][col]
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col] / piv
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def _ols(design: List[List[float]], y: List[float]) -> List[float]:
    """Ordinary least squares via normal equations."""
    if not design:
        raise ValueError("empty design matrix")
    k = len(design[0])
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for row, yi in zip(design, y):
        for i in range(k):
            xty[i] += row[i] * yi
            for j in range(k):
                xtx[i][j] += row[i] * row[j]
    return _solve_linear_system(xtx, xty)


# ======================================================================
# Differencing & transforms
# ======================================================================

def difference(x: Series, lag: int = 1, order: int = 1) -> List[float]:
    """
    ``order``-times differenced series with the given ``lag``.

    ``difference([1,3,6,10]) == [2,3,4]``; order=2 gives ``[1,1]``.
    """
    vals = _validate_series(x, 1)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    if order < 1:
        raise ValueError("order must be >= 1")
    result = vals
    for _ in range(order):
        if len(result) <= lag:
            raise ValueError("series too short for requested differencing")
        result = [result[i] - result[i - lag] for i in range(lag, len(result))]
    return result


def seasonal_difference(x: Series, period: int) -> List[float]:
    """Seasonal difference ``y[t] - y[t-period]``."""
    if period < 1:
        raise ValueError("period must be >= 1")
    return difference(x, lag=period, order=1)


def inverse_difference(
    diffed: Series,
    initial: Series,
    lag: int = 1,
) -> List[float]:
    """
    Invert a single differencing step.

    ``initial`` holds the first ``lag`` original values; the result is
    ``initial`` followed by the reconstructed remainder, so
    ``inverse_difference(difference(x), x[:1]) == x``.
    """
    d = _validate_series(diffed, 0, "diffed") if len(diffed) else []
    init = _validate_series(initial, lag, "initial")
    if lag < 1:
        raise ValueError("lag must be >= 1")
    out = list(init[:lag])
    for i, dv in enumerate(d):
        out.append(out[i] + dv)
    return out


def log_transform(x: Series) -> List[float]:
    """Natural log; all values must be strictly positive."""
    vals = _validate_series(x, 1)
    if any(v <= 0 for v in vals):
        raise ValueError("log_transform requires strictly positive values")
    return [math.log(v) for v in vals]


def exp_transform(x: Series) -> List[float]:
    """Exponential, the inverse of :func:`log_transform`."""
    vals = _validate_series(x, 1)
    return [math.exp(v) for v in vals]


# ======================================================================
# Moving averages
# ======================================================================

def _validate_window(window: int, n: int) -> None:
    if window < 1:
        raise ValueError("window must be >= 1")
    if window > n:
        raise ValueError(f"window ({window}) larger than series length ({n})")


def simple_moving_average(x: Series, window: int) -> MaybeSeries:
    """
    Trailing simple moving average, aligned with the input.

    The first ``window-1`` entries are ``None``.
    ``simple_moving_average([1,2,3,4], 2) == [None, 1.5, 2.5, 3.5]``
    """
    vals = _validate_series(x, 1)
    _validate_window(window, len(vals))
    out: MaybeSeries = [None] * (window - 1)
    running = sum(vals[:window])
    out.append(running / window)
    for i in range(window, len(vals)):
        running += vals[i] - vals[i - window]
        out.append(running / window)
    return out


def weighted_moving_average(x: Series, weights: Series) -> MaybeSeries:
    """
    Trailing weighted moving average. Weights are normalised to sum
    to 1; ``weights[-1]`` applies to the most recent observation.
    """
    vals = _validate_series(x, 1)
    w = _validate_series(weights, 1, "weights")
    _validate_window(len(w), len(vals))
    total = sum(w)
    if total == 0:
        raise ValueError("weights must not sum to zero")
    w = [wi / total for wi in w]
    out: MaybeSeries = [None] * (len(w) - 1)
    for i in range(len(w) - 1, len(vals)):
        window_vals = vals[i - len(w) + 1: i + 1]
        out.append(sum(wi * vi for wi, vi in zip(w, window_vals)))
    return out


def exponential_moving_average(
    x: Series,
    alpha: Optional[float] = None,
    span: Optional[int] = None,
    adjust: bool = False,
) -> List[float]:
    """
    Exponentially weighted moving average.

    Specify either ``alpha`` in (0, 1] directly or ``span`` >= 1
    (``alpha = 2 / (span + 1)``). With ``adjust=False`` (default) the
    recursion ``s[t] = alpha*y[t] + (1-alpha)*s[t-1]`` is used,
    seeded with ``s[0] = y[0]``. With ``adjust=True`` the
    bias-corrected weighted-average form is used.
    """
    vals = _validate_series(x, 1)
    if alpha is None and span is None:
        raise ValueError("provide alpha or span")
    if alpha is not None and span is not None:
        raise ValueError("provide only one of alpha and span")
    if span is not None:
        if span < 1:
            raise ValueError("span must be >= 1")
        alpha = 2.0 / (span + 1.0)
    assert alpha is not None
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    out: List[float] = []
    if adjust:
        num = 0.0
        den = 0.0
        decay = 1.0 - alpha
        for v in vals:
            num = v + decay * num
            den = 1.0 + decay * den
            out.append(num / den)
    else:
        s = vals[0]
        out.append(s)
        for v in vals[1:]:
            s = alpha * v + (1.0 - alpha) * s
            out.append(s)
    return out


def centered_moving_average(x: Series, window: int) -> MaybeSeries:
    """
    Centered moving average (used for trend estimation in classical
    decomposition). For even ``window`` a 2x-window MA is used so the
    result stays centred on an observation.
    """
    vals = _validate_series(x, 1)
    _validate_window(window, len(vals))
    n = len(vals)
    out: MaybeSeries = [None] * n
    if window % 2 == 1:
        half = window // 2
        for i in range(half, n - half):
            out[i] = sum(vals[i - half: i + half + 1]) / window
    else:
        half = window // 2
        # First pass: trailing MA of length window.
        trailing = simple_moving_average(vals, window)
        # Second pass: average adjacent trailing values to centre them.
        for i in range(half, n - half):
            a = trailing[i + half - 1]
            b = trailing[i + half]
            if a is not None and b is not None:
                out[i] = (a + b) / 2.0
    return out


def cumulative_moving_average(x: Series) -> List[float]:
    """Running mean: ``out[t] = mean(x[:t+1])``."""
    vals = _validate_series(x, 1)
    out: List[float] = []
    running = 0.0
    for i, v in enumerate(vals):
        running += v
        out.append(running / (i + 1))
    return out


def double_moving_average(x: Series, window: int) -> MaybeSeries:
    """Moving average of a moving average (extra smoothing)."""
    first = simple_moving_average(x, window)
    defined = [v for v in first if v is not None]
    if len(defined) < window:
        raise ValueError("series too short for double moving average")
    second = simple_moving_average(defined, window)
    return [None] * (len(first) - len(second)) + second


def triangular_moving_average(x: Series, window: int) -> MaybeSeries:
    """
    Triangular moving average: weights rise then fall linearly,
    peaking at the centre of the window. Implemented as a weighted
    MA; note the weights are applied trailing-style, so the peak
    weight sits ``window//2`` points behind the current index.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if window == 1:
        return list(_validate_series(x, 1))  # type: ignore[return-value]
    half = (window + 1) // 2
    weights = [float(min(i + 1, window - i)) for i in range(window)]
    _ = half  # weights already encode the triangle
    return weighted_moving_average(x, weights)


# ======================================================================
# Classical decomposition
# ======================================================================

@dataclass
class Decomposition:
    """Result of :func:`classical_decomposition`."""
    observed: List[float]
    trend: MaybeSeries
    seasonal: List[float]
    residual: MaybeSeries
    seasonal_indices: List[float]
    model: str  # "additive" or "multiplicative"
    period: int


def seasonal_indices(
    x: Series,
    period: int,
    model: str = "additive",
) -> List[float]:
    """
    Average seasonal component for each position in the period.

    Computed from detrended data (observed minus / divided by the
    centered moving-average trend), then normalised so additive
    indices sum to 0 and multiplicative indices average to 1.
    """
    vals = _validate_series(x, 1)
    if period < 2:
        raise ValueError("period must be >= 2")
    if len(vals) < 2 * period:
        raise ValueError("need at least two full periods")
    if model not in ("additive", "multiplicative"):
        raise ValueError("model must be 'additive' or 'multiplicative'")
    if model == "multiplicative" and any(v <= 0 for v in vals):
        raise ValueError("multiplicative model requires positive values")
    trend = centered_moving_average(vals, period)
    buckets: List[List[float]] = [[] for _ in range(period)]
    for i, (v, t) in enumerate(zip(vals, trend)):
        if t is None:
            continue
        detrended = v - t if model == "additive" else v / t
        buckets[i % period].append(detrended)
    indices: List[float] = []
    for bucket in buckets:
        if not bucket:
            raise ValueError("not enough data to estimate every seasonal index")
        indices.append(sum(bucket) / len(bucket))
    if model == "additive":
        adj = sum(indices) / period
        indices = [s - adj for s in indices]
    else:
        adj = sum(indices) / period
        indices = [s / adj for s in indices]
    return indices


def classical_decomposition(
    x: Series,
    period: int,
    model: str = "additive",
) -> Decomposition:
    """
    Classical (moving-average) decomposition.

    Additive:       ``y = trend + seasonal + residual``
    Multiplicative: ``y = trend * seasonal * residual``

    Trend is a centered moving average of length ``period`` (``None``
    at the edges); seasonal repeats the estimated indices; residual
    is whatever remains (``None`` where trend is undefined).
    """
    vals = _validate_series(x, 1)
    indices = seasonal_indices(vals, period, model=model)
    trend = centered_moving_average(vals, period)
    seasonal = [indices[i % period] for i in range(len(vals))]
    residual: MaybeSeries = []
    for v, t, s in zip(vals, trend, seasonal):
        if t is None:
            residual.append(None)
        elif model == "additive":
            residual.append(v - t - s)
        else:
            residual.append(v / (t * s))
    return Decomposition(
        observed=list(vals),
        trend=trend,
        seasonal=seasonal,
        residual=residual,
        seasonal_indices=indices,
        model=model,
        period=period,
    )


def deseasonalize(x: Series, period: int, model: str = "additive") -> List[float]:
    """Remove the estimated seasonal component from the series."""
    vals = _validate_series(x, 1)
    indices = seasonal_indices(vals, period, model=model)
    if model == "additive":
        return [v - indices[i % period] for i, v in enumerate(vals)]
    return [v / indices[i % period] for i, v in enumerate(vals)]


# ======================================================================
# Exponential smoothing: SES, Holt, damped Holt, Holt-Winters
# ======================================================================

@dataclass
class SESResult:
    alpha: float
    fitted: List[float]      # one-step-ahead fitted values, len == n
    level: float             # final level
    residuals: List[float]
    sse: float

    def forecast(self, horizon: int) -> List[float]:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        return [self.level] * horizon


@dataclass
class HoltResult:
    alpha: float
    beta: float
    phi: float               # damping parameter (1.0 = undamped)
    fitted: List[float]
    level: float
    trend: float
    residuals: List[float]
    sse: float

    def forecast(self, horizon: int) -> List[float]:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        out: List[float] = []
        damped_sum = 0.0
        phi_power = 1.0
        for _ in range(horizon):
            phi_power *= self.phi
            damped_sum += phi_power
            out.append(self.level + damped_sum * self.trend)
        return out


@dataclass
class HoltWintersResult:
    alpha: float
    beta: float
    gamma: float
    period: int
    seasonal_type: str       # "additive" or "multiplicative"
    fitted: List[float]
    level: float
    trend: float
    seasonal: List[float]    # last `period` seasonal components
    residuals: List[float]
    sse: float
    n: int = field(default=0)

    def forecast(self, horizon: int) -> List[float]:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        out: List[float] = []
        for h in range(1, horizon + 1):
            s = self.seasonal[(h - 1) % self.period]
            base = self.level + h * self.trend
            out.append(base + s if self.seasonal_type == "additive" else base * s)
        return out


def _validate_smoothing_param(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def simple_exponential_smoothing(
    x: Series,
    alpha: float = 0.3,
    initial_level: Optional[float] = None,
) -> SESResult:
    """
    Simple exponential smoothing (no trend / seasonality).

    ``fitted[t]`` is the one-step-ahead forecast for ``t`` made from
    data before ``t`` (``fitted[0]`` is the initial level).
    """
    vals = _validate_series(x, 1)
    _validate_smoothing_param(alpha, "alpha")
    level = vals[0] if initial_level is None else float(initial_level)
    fitted: List[float] = []
    residuals: List[float] = []
    for v in vals:
        fitted.append(level)
        residuals.append(v - level)
        level = alpha * v + (1.0 - alpha) * level
    sse = sum(r * r for r in residuals)
    return SESResult(alpha=alpha, fitted=fitted, level=level,
                     residuals=residuals, sse=sse)


def holt_linear_trend(
    x: Series,
    alpha: float = 0.3,
    beta: float = 0.1,
    initial_level: Optional[float] = None,
    initial_trend: Optional[float] = None,
) -> HoltResult:
    """Holt's linear-trend exponential smoothing."""
    return _holt_impl(x, alpha, beta, 1.0, initial_level, initial_trend)


def damped_holt(
    x: Series,
    alpha: float = 0.3,
    beta: float = 0.1,
    phi: float = 0.9,
    initial_level: Optional[float] = None,
    initial_trend: Optional[float] = None,
) -> HoltResult:
    """Holt's method with a damped trend (``phi`` in (0, 1])."""
    if not 0.0 < phi <= 1.0:
        raise ValueError("phi must be in (0, 1]")
    return _holt_impl(x, alpha, beta, phi, initial_level, initial_trend)


def _holt_impl(
    x: Series,
    alpha: float,
    beta: float,
    phi: float,
    initial_level: Optional[float],
    initial_trend: Optional[float],
) -> HoltResult:
    vals = _validate_series(x, 2)
    _validate_smoothing_param(alpha, "alpha")
    _validate_smoothing_param(beta, "beta")
    level = vals[0] if initial_level is None else float(initial_level)
    trend = (vals[1] - vals[0]) if initial_trend is None else float(initial_trend)
    fitted: List[float] = []
    residuals: List[float] = []
    for v in vals:
        forecast = level + phi * trend
        fitted.append(forecast)
        residuals.append(v - forecast)
        prev_level = level
        level = alpha * v + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
    sse = sum(r * r for r in residuals)
    return HoltResult(alpha=alpha, beta=beta, phi=phi, fitted=fitted,
                      level=level, trend=trend, residuals=residuals, sse=sse)


def holt_winters(
    x: Series,
    period: int,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.1,
    seasonal_type: str = "additive",
) -> HoltWintersResult:
    """
    Holt-Winters exponential smoothing with trend and seasonality.

    Initial level/trend/seasonal components are estimated from the
    first two periods (classical-decomposition style). Requires at
    least two full periods of data.
    """
    vals = _validate_series(x, 1)
    if period < 2:
        raise ValueError("period must be >= 2")
    if len(vals) < 2 * period:
        raise ValueError("need at least two full periods")
    if seasonal_type not in ("additive", "multiplicative"):
        raise ValueError("seasonal_type must be 'additive' or 'multiplicative'")
    if seasonal_type == "multiplicative" and any(v <= 0 for v in vals):
        raise ValueError("multiplicative seasonality requires positive values")
    for name, p in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        _validate_smoothing_param(p, name)

    # --- initialisation from the first two periods -------------------
    first = vals[:period]
    second = vals[period:2 * period]
    level = sum(first) / period
    trend = (sum(second) / period - level) / period
    if seasonal_type == "additive":
        seasonal = [v - level for v in first]
        adj = sum(seasonal) / period
        seasonal = [s - adj for s in seasonal]
    else:
        seasonal = [v / level for v in first]
        adj = sum(seasonal) / period
        seasonal = [s / adj for s in seasonal]

    fitted: List[float] = []
    residuals: List[float] = []
    # seasonal_history[t] is the seasonal component aligned with time t;
    # we keep a rolling list and index t-period for the previous cycle.
    seasonal_history: List[float] = []
    for t, v in enumerate(vals):
        s_prev = seasonal[t % period] if t < period else seasonal_history[t - period]
        base = level + trend
        forecast = base + s_prev if seasonal_type == "additive" else base * s_prev
        fitted.append(forecast)
        residuals.append(v - forecast)

        prev_level, prev_trend = level, trend
        if seasonal_type == "additive":
            level = alpha * (v - s_prev) + (1.0 - alpha) * (prev_level + prev_trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * prev_trend
            s_new = gamma * (v - prev_level - prev_trend) + (1.0 - gamma) * s_prev
        else:
            level = alpha * (v / s_prev) + (1.0 - alpha) * (prev_level + prev_trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * prev_trend
            s_new = gamma * (v / (prev_level + prev_trend)) + (1.0 - gamma) * s_prev
        seasonal_history.append(s_new)

    last_seasonal = seasonal_history[-period:]
    # Rotate so last_seasonal[0] aligns with the next time step.
    # seasonal_history[-period + k] corresponds to time n-period+k,
    # so the next step (time n) needs the component from time n-period,
    # which is last_seasonal[0]. The forecast() method indexes from 0,
    # which is therefore already correct.
    sse = sum(r * r for r in residuals)
    return HoltWintersResult(
        alpha=alpha, beta=beta, gamma=gamma, period=period,
        seasonal_type=seasonal_type, fitted=fitted, level=level,
        trend=trend, seasonal=last_seasonal, residuals=residuals,
        sse=sse, n=len(vals),
    )


def optimize_ses_alpha(x: Series, grid: Optional[Sequence[float]] = None) -> SESResult:
    """Grid-search the SES alpha minimising one-step SSE."""
    candidates = list(grid) if grid is not None else [i / 20 for i in range(1, 20)]
    if not candidates:
        raise ValueError("grid must not be empty")
    best: Optional[SESResult] = None
    for a in candidates:
        result = simple_exponential_smoothing(x, alpha=a)
        if best is None or result.sse < best.sse:
            best = result
    assert best is not None
    return best


def optimize_holt(
    x: Series,
    alphas: Optional[Sequence[float]] = None,
    betas: Optional[Sequence[float]] = None,
) -> HoltResult:
    """Grid-search Holt alpha/beta minimising one-step SSE."""
    alpha_grid = list(alphas) if alphas is not None else [0.1, 0.3, 0.5, 0.7, 0.9]
    beta_grid = list(betas) if betas is not None else [0.01, 0.1, 0.3, 0.5]
    best: Optional[HoltResult] = None
    for a in alpha_grid:
        for b in beta_grid:
            result = holt_linear_trend(x, alpha=a, beta=b)
            if best is None or result.sse < best.sse:
                best = result
    assert best is not None
    return best


# ======================================================================
# Autoregressive AR(p)
# ======================================================================

@dataclass
class ARModel:
    """Fitted AR(p) model: ``y[t] = c + phi1*y[t-1] + ... + phip*y[t-p]``."""
    order: int
    intercept: float
    coefficients: List[float]
    fitted: MaybeSeries          # aligned, first p entries None
    residuals: List[float]       # residuals for t >= p
    sigma2: float                # residual variance estimate
    history: List[float] = field(default_factory=list)

    def forecast(self, horizon: int) -> List[float]:
        """Iterative multi-step forecast from the end of the history."""
        return forecast_ar(self, horizon)

    @property
    def aic(self) -> float:
        n = len(self.residuals)
        if n == 0 or self.sigma2 <= 0:
            return float("inf")
        k = self.order + 1
        return n * math.log(self.sigma2) + 2 * k

    @property
    def bic(self) -> float:
        n = len(self.residuals)
        if n == 0 or self.sigma2 <= 0:
            return float("inf")
        k = self.order + 1
        return n * math.log(self.sigma2) + k * math.log(n)


def fit_ar(x: Series, order: int = 1, include_intercept: bool = True) -> ARModel:
    """
    Fit an AR(p) model by ordinary least squares.

    Raises ``ValueError`` if the series is too short or the design
    matrix is singular (e.g. a constant series with an intercept).
    """
    vals = _validate_series(x, 1)
    if order < 1:
        raise ValueError("order must be >= 1")
    if len(vals) <= order + 1:
        raise ValueError(
            f"need more than order+1={order + 1} points, got {len(vals)}"
        )
    design: List[List[float]] = []
    target: List[float] = []
    for t in range(order, len(vals)):
        row: List[float] = [1.0] if include_intercept else []
        row.extend(vals[t - lag] for lag in range(1, order + 1))
        design.append(row)
        target.append(vals[t])
    beta = _ols(design, target)
    if include_intercept:
        intercept, coefficients = beta[0], beta[1:]
    else:
        intercept, coefficients = 0.0, beta

    fitted: MaybeSeries = [None] * order
    residuals: List[float] = []
    for t in range(order, len(vals)):
        pred = intercept + sum(
            coefficients[lag - 1] * vals[t - lag] for lag in range(1, order + 1)
        )
        fitted.append(pred)
        residuals.append(vals[t] - pred)
    dof = max(len(residuals) - len(beta), 1)
    sigma2 = sum(r * r for r in residuals) / dof
    return ARModel(
        order=order,
        intercept=intercept,
        coefficients=list(coefficients),
        fitted=fitted,
        residuals=residuals,
        sigma2=sigma2,
        history=list(vals),
    )


def forecast_ar(model: ARModel, horizon: int) -> List[float]:
    """Forecast ``horizon`` steps ahead from an :class:`ARModel`."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if len(model.history) < model.order:
        raise ValueError("model history shorter than its order")
    buffer = list(model.history)
    out: List[float] = []
    for _ in range(horizon):
        pred = model.intercept + sum(
            model.coefficients[lag - 1] * buffer[-lag]
            for lag in range(1, model.order + 1)
        )
        out.append(pred)
        buffer.append(pred)
    return out


def select_ar_order(
    x: Series,
    max_order: int = 5,
    criterion: str = "aic",
) -> ARModel:
    """Fit AR(1)..AR(max_order) and return the best by AIC or BIC."""
    if criterion not in ("aic", "bic"):
        raise ValueError("criterion must be 'aic' or 'bic'")
    if max_order < 1:
        raise ValueError("max_order must be >= 1")
    best: Optional[ARModel] = None
    best_score = float("inf")
    for p in range(1, max_order + 1):
        try:
            model = fit_ar(x, order=p)
        except ValueError:
            continue
        score = model.aic if criterion == "aic" else model.bic
        if score < best_score:
            best, best_score = model, score
    if best is None:
        raise ValueError("could not fit any AR model (series too short?)")
    return best


# ======================================================================
# Autocorrelation / partial autocorrelation
# ======================================================================

def autocovariance(x: Series, max_lag: Optional[int] = None) -> List[float]:
    """
    Sample autocovariance for lags ``0..max_lag`` using the biased
    (divide-by-n) estimator, as in statsmodels' default ACF.
    """
    vals = _validate_series(x, 2)
    n = len(vals)
    if max_lag is None:
        max_lag = n - 1
    if max_lag < 0 or max_lag >= n:
        raise ValueError("max_lag must be in [0, len(series)-1]")
    m = sum(vals) / n
    centered = [v - m for v in vals]
    out: List[float] = []
    for lag in range(max_lag + 1):
        cov = sum(centered[t] * centered[t - lag] for t in range(lag, n)) / n
        out.append(cov)
    return out


def acf(x: Series, max_lag: Optional[int] = None) -> List[float]:
    """
    Autocorrelation function for lags ``0..max_lag``.
    ``acf(x)[0]`` is always 1.0.
    """
    cov = autocovariance(x, max_lag=max_lag)
    if cov[0] == 0:
        raise ValueError("autocorrelation undefined for a constant series")
    return [c / cov[0] for c in cov]


def pacf(x: Series, max_lag: Optional[int] = None) -> List[float]:
    """
    Partial autocorrelation via the Durbin-Levinson recursion on the
    sample ACF. ``pacf(x)[0]`` is 1.0; ``pacf(x)[k]`` is the
    coefficient on lag k in an AR(k) fit (Yule-Walker).
    """
    vals = _validate_series(x, 3)
    n = len(vals)
    if max_lag is None:
        max_lag = min(n - 1, 10)
    if max_lag < 1 or max_lag >= n:
        raise ValueError("max_lag must be in [1, len(series)-1]")
    r = acf(vals, max_lag=max_lag)
    out = [1.0]
    # phi holds the AR coefficients of the current order.
    phi: List[float] = []
    for k in range(1, max_lag + 1):
        if k == 1:
            phi_kk = r[1]
            phi = [phi_kk]
        else:
            numerator = r[k] - sum(phi[j] * r[k - 1 - j] for j in range(k - 1))
            denominator = 1.0 - sum(phi[j] * r[j + 1] for j in range(k - 1))
            if abs(denominator) < 1e-12:
                phi_kk = 0.0
            else:
                phi_kk = numerator / denominator
            phi = [
                phi[j] - phi_kk * phi[k - 2 - j] for j in range(k - 1)
            ] + [phi_kk]
        out.append(phi_kk)
    return out


def ljung_box(x: Series, lags: int = 10) -> Tuple[float, int]:
    """
    Ljung-Box Q statistic for lags ``1..lags`` and its degrees of
    freedom. Large Q (relative to a chi-square with ``lags`` df)
    suggests the series is not white noise. Returns ``(Q, df)``;
    p-values are left to the caller to avoid a stats dependency.
    """
    vals = _validate_series(x, 3)
    n = len(vals)
    if lags < 1 or lags >= n:
        raise ValueError("lags must be in [1, len(series)-1]")
    r = acf(vals, max_lag=lags)
    q = n * (n + 2) * sum((r[k] ** 2) / (n - k) for k in range(1, lags + 1))
    return q, lags


def is_white_noise(x: Series, lags: int = 10, alpha: float = 0.05) -> bool:
    """
    Rough white-noise check: True when every ACF value at lags
    1..``lags`` lies inside the approximate ``+/- z/sqrt(n)`` band.
    Only alpha=0.05 (z=1.96) and alpha=0.01 (z=2.576) are supported.
    """
    z_map = {0.05: 1.96, 0.01: 2.576}
    if alpha not in z_map:
        raise ValueError("alpha must be 0.05 or 0.01")
    vals = _validate_series(x, 3)
    r = acf(vals, max_lag=lags)
    band = z_map[alpha] / math.sqrt(len(vals))
    return all(abs(v) <= band for v in r[1:])


# ======================================================================
# Anomaly detection
# ======================================================================

@dataclass
class Anomaly:
    index: int
    value: float
    score: float        # method-specific score (z, distance, ...)
    method: str


def zscore_anomalies(x: Series, threshold: float = 3.0) -> List[Anomaly]:
    """Flag points whose |z-score| exceeds ``threshold``."""
    vals = _validate_series(x, 2)
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    m = mean(vals)
    sd = std_dev(vals)
    if sd == 0:
        return []
    return [
        Anomaly(i, v, (v - m) / sd, "zscore")
        for i, v in enumerate(vals)
        if abs((v - m) / sd) > threshold
    ]


def iqr_anomalies(x: Series, factor: float = 1.5) -> List[Anomaly]:
    """
    Flag points outside ``[Q1 - factor*IQR, Q3 + factor*IQR]``.
    The score is the distance beyond the nearer fence, in IQR units.
    """
    vals = _validate_series(x, 4)
    if factor <= 0:
        raise ValueError("factor must be > 0")
    q1, q3 = quantile(vals, 0.25), quantile(vals, 0.75)
    iqr = q3 - q1
    if iqr == 0:
        return []
    lo, hi = q1 - factor * iqr, q3 + factor * iqr
    out: List[Anomaly] = []
    for i, v in enumerate(vals):
        if v < lo:
            out.append(Anomaly(i, v, (lo - v) / iqr, "iqr"))
        elif v > hi:
            out.append(Anomaly(i, v, (v - hi) / iqr, "iqr"))
    return out


def mad_anomalies(x: Series, threshold: float = 3.5) -> List[Anomaly]:
    """
    Modified z-score using the median absolute deviation (robust to
    the outliers themselves). ``score = 0.6745*(x-median)/MAD``.
    """
    vals = _validate_series(x, 2)
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    med = median(vals)
    mad = median([abs(v - med) for v in vals])
    if mad == 0:
        return []
    out: List[Anomaly] = []
    for i, v in enumerate(vals):
        score = 0.6745 * (v - med) / mad
        if abs(score) > threshold:
            out.append(Anomaly(i, v, score, "mad"))
    return out


def residual_anomalies(
    x: Series,
    period: Optional[int] = None,
    threshold: float = 3.0,
) -> List[Anomaly]:
    """
    Flag points whose decomposition residual (or, without a period,
    detrended value) is a z-score outlier. This catches spikes that
    a global z-score misses in trending / seasonal data.
    """
    vals = _validate_series(x, 4)
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    if period is not None:
        decomp = classical_decomposition(vals, period, model="additive")
        residuals = decomp.residual
    else:
        residuals = list(detrend(vals))  # type: ignore[assignment]
    defined = [(i, r) for i, r in enumerate(residuals) if r is not None]
    if len(defined) < 2:
        return []
    res_vals = [r for _, r in defined]
    m, sd = mean(res_vals), std_dev(res_vals)
    if sd == 0:
        return []
    return [
        Anomaly(i, vals[i], (r - m) / sd, "residual")
        for i, r in defined
        if abs((r - m) / sd) > threshold
    ]


def rolling_zscore_anomalies(
    x: Series,
    window: int = 10,
    threshold: float = 3.0,
) -> List[Anomaly]:
    """
    Flag points that are outliers relative to the preceding
    ``window`` observations (exclusive). Adapts to level shifts.
    """
    vals = _validate_series(x, 3)
    if window < 2:
        raise ValueError("window must be >= 2")
    if threshold <= 0:
        raise ValueError("threshold must be > 0")
    out: List[Anomaly] = []
    for i in range(window, len(vals)):
        history = vals[i - window: i]
        m, sd = mean(history), std_dev(history)
        if sd == 0:
            if vals[i] != m:
                out.append(Anomaly(i, vals[i], float("inf"), "rolling_zscore"))
            continue
        score = (vals[i] - m) / sd
        if abs(score) > threshold:
            out.append(Anomaly(i, vals[i], score, "rolling_zscore"))
    return out


# ======================================================================
# Changepoint detection
# ======================================================================

def cusum(x: Series, target: Optional[float] = None) -> List[float]:
    """
    Cumulative sum of deviations from ``target`` (default: the mean).
    A sustained slope change in the CUSUM path indicates a mean shift.
    """
    vals = _validate_series(x, 1)
    mu = mean(vals) if target is None else float(target)
    out: List[float] = []
    running = 0.0
    for v in vals:
        running += v - mu
        out.append(running)
    return out


def _segment_cost_mean(vals: List[float], start: int, end: int) -> float:
    """Sum of squared errors around the segment mean, vals[start:end]."""
    seg = vals[start:end]
    if not seg:
        return 0.0
    m = sum(seg) / len(seg)
    return sum((v - m) ** 2 for v in seg)


def _best_single_split(
    vals: List[float],
    start: int,
    end: int,
    min_size: int,
) -> Tuple[Optional[int], float]:
    """
    Best single mean-shift split inside ``vals[start:end]``.
    Returns ``(split_index, gain)`` where gain is the SSE reduction
    versus no split; split_index is None if no valid split exists.
    """
    base = _segment_cost_mean(vals, start, end)
    best_idx: Optional[int] = None
    best_gain = 0.0
    for split in range(start + min_size, end - min_size + 1):
        cost = _segment_cost_mean(vals, start, split) + _segment_cost_mean(
            vals, split, end
        )
        gain = base - cost
        if gain > best_gain:
            best_gain, best_idx = gain, split
    return best_idx, best_gain


def binary_segmentation(
    x: Series,
    penalty: Optional[float] = None,
    min_size: int = 5,
    max_changepoints: Optional[int] = None,
) -> List[int]:
    """
    Binary-segmentation changepoint detection for mean shifts.

    Recursively splits the segment with the largest SSE gain while
    the gain exceeds ``penalty``. Default penalty is BIC-like:
    ``log(n) * variance``. Returns sorted changepoint indices; a
    changepoint at index ``k`` means the new regime starts at ``k``.
    """
    vals = _validate_series(x, 2)
    if min_size < 1:
        raise ValueError("min_size must be >= 1")
    n = len(vals)
    if penalty is None:
        penalty = math.log(n) * variance(vals) if variance(vals) > 0 else 0.0
    if penalty < 0:
        raise ValueError("penalty must be >= 0")

    changepoints: List[int] = []
    # Stack of (start, end) segments still to examine.
    stack: List[Tuple[int, int]] = [(0, n)]
    while stack:
        if max_changepoints is not None and len(changepoints) >= max_changepoints:
            break
        start, end = stack.pop()
        if end - start < 2 * min_size:
            continue
        split, gain = _best_single_split(vals, start, end, min_size)
        if split is None or gain <= penalty:
            continue
        changepoints.append(split)
        stack.append((start, split))
        stack.append((split, end))
    return sorted(changepoints)


def detect_changepoints_mean(
    x: Series,
    penalty: Optional[float] = None,
    min_size: int = 5,
    max_changepoints: Optional[int] = None,
) -> List[int]:
    """Alias for :func:`binary_segmentation` (mean-shift detection)."""
    return binary_segmentation(
        x, penalty=penalty, min_size=min_size,
        max_changepoints=max_changepoints,
    )


def detect_changepoints_variance(
    x: Series,
    window: int = 10,
    threshold: float = 3.0,
) -> List[int]:
    """
    Simple variance-changepoint scan: compare rolling variance in the
    window before vs after each candidate point; flag local maxima
    of the variance ratio above ``threshold`` (or below 1/threshold).
    """
    vals = _validate_series(x, 3)
    if window < 2:
        raise ValueError("window must be >= 2")
    if threshold <= 1:
        raise ValueError("threshold must be > 1")
    if len(vals) < 2 * window:
        raise ValueError("series shorter than two windows")
    ratios: List[Tuple[int, float]] = []
    for i in range(window, len(vals) - window + 1):
        before = variance(vals[i - window: i])
        after = variance(vals[i: i + window])
        if before == 0 and after == 0:
            ratio = 1.0
        elif before == 0:
            ratio = float("inf")
        else:
            ratio = after / before
        ratios.append((i, ratio))
    out: List[int] = []
    for j, (i, ratio) in enumerate(ratios):
        extreme = ratio > threshold or ratio < 1.0 / threshold
        if not extreme:
            continue
        # Keep only local extrema to avoid flagging a whole plateau.
        score = abs(math.log(ratio)) if ratio not in (0.0, float("inf")) else float("inf")
        prev_score = -1.0
        next_score = -1.0
        if j > 0:
            r = ratios[j - 1][1]
            prev_score = abs(math.log(r)) if r not in (0.0, float("inf")) else float("inf")
        if j < len(ratios) - 1:
            r = ratios[j + 1][1]
            next_score = abs(math.log(r)) if r not in (0.0, float("inf")) else float("inf")
        if score >= prev_score and score >= next_score:
            if not out or i - out[-1] >= window:
                out.append(i)
    return out


def segment_means(x: Series, changepoints: Sequence[int]) -> List[float]:
    """Mean of each segment implied by ``changepoints``."""
    vals = _validate_series(x, 1)
    bounds = [0] + sorted(int(c) for c in changepoints) + [len(vals)]
    for c in bounds[1:-1]:
        if not 0 < c < len(vals):
            raise ValueError(f"changepoint {c} out of range")
    return [mean(vals[bounds[i]:bounds[i + 1]]) for i in range(len(bounds) - 1)]


# ======================================================================
# Forecast evaluation
# ======================================================================

def mae(actual: Series, predicted: Series) -> float:
    """Mean absolute error."""
    a, p = _validate_pair(actual, predicted)
    return sum(abs(ai - pi) for ai, pi in zip(a, p)) / len(a)


def mse(actual: Series, predicted: Series) -> float:
    """Mean squared error."""
    a, p = _validate_pair(actual, predicted)
    return sum((ai - pi) ** 2 for ai, pi in zip(a, p)) / len(a)


def rmse(actual: Series, predicted: Series) -> float:
    """Root mean squared error."""
    return math.sqrt(mse(actual, predicted))


def mape(actual: Series, predicted: Series) -> float:
    """
    Mean absolute percentage error, in percent (e.g. 5.0 means 5%).
    Raises if any actual value is zero.
    """
    a, p = _validate_pair(actual, predicted)
    if any(ai == 0 for ai in a):
        raise ValueError("MAPE undefined when an actual value is zero")
    return 100.0 * sum(abs(ai - pi) / abs(ai) for ai, pi in zip(a, p)) / len(a)


def smape(actual: Series, predicted: Series) -> float:
    """
    Symmetric MAPE in percent, bounded in [0, 200]. Pairs where both
    values are zero contribute 0.
    """
    a, p = _validate_pair(actual, predicted)
    total = 0.0
    for ai, pi in zip(a, p):
        denom = (abs(ai) + abs(pi)) / 2.0
        total += 0.0 if denom == 0 else abs(ai - pi) / denom
    return 100.0 * total / len(a)


def bias(actual: Series, predicted: Series) -> float:
    """Mean error (predicted - actual); positive means over-forecasting."""
    a, p = _validate_pair(actual, predicted)
    return sum(pi - ai for ai, pi in zip(a, p)) / len(a)


def r_squared(actual: Series, predicted: Series) -> float:
    """Coefficient of determination R^2 (can be negative)."""
    a, p = _validate_pair(actual, predicted)
    m = sum(a) / len(a)
    ss_tot = sum((ai - m) ** 2 for ai in a)
    if ss_tot == 0:
        raise ValueError("R^2 undefined for a constant actual series")
    ss_res = sum((ai - pi) ** 2 for ai, pi in zip(a, p))
    return 1.0 - ss_res / ss_tot


def mase(
    actual: Series,
    predicted: Series,
    train: Series,
    period: int = 1,
) -> float:
    """
    Mean absolute scaled error: MAE divided by the in-sample MAE of
    a (seasonal) naive forecast on ``train``. Below 1 beats naive.
    """
    a, p = _validate_pair(actual, predicted)
    tr = _validate_series(train, 2, "train")
    if period < 1 or period >= len(tr):
        raise ValueError("period must be in [1, len(train)-1]")
    scale = sum(
        abs(tr[t] - tr[t - period]) for t in range(period, len(tr))
    ) / (len(tr) - period)
    if scale == 0:
        raise ValueError("MASE undefined: naive in-sample MAE is zero")
    return mae(a, p) / scale


def evaluate_forecast(
    actual: Series,
    predicted: Series,
    train: Optional[Series] = None,
    period: int = 1,
) -> dict:
    """
    Bundle of forecast metrics. MAPE is ``None`` when an actual is
    zero; MASE is included only when ``train`` is supplied.
    """
    a, p = _validate_pair(actual, predicted)
    result: dict = {
        "n": len(a),
        "mae": mae(a, p),
        "mse": mse(a, p),
        "rmse": rmse(a, p),
        "smape": smape(a, p),
        "bias": bias(a, p),
        "mape": None if any(ai == 0 for ai in a) else mape(a, p),
    }
    try:
        result["r_squared"] = r_squared(a, p)
    except ValueError:
        result["r_squared"] = None
    if train is not None:
        result["mase"] = mase(a, p, train, period=period)
    return result


# ======================================================================
# Naive baselines
# ======================================================================

def naive_forecast(train: Series, horizon: int) -> List[float]:
    """Repeat the last observed value."""
    vals = _validate_series(train, 1, "train")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return [vals[-1]] * horizon


def seasonal_naive_forecast(train: Series, horizon: int, period: int) -> List[float]:
    """Repeat the last observed season."""
    vals = _validate_series(train, 1, "train")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if period < 1 or period > len(vals):
        raise ValueError("period must be in [1, len(train)]")
    season = vals[-period:]
    return [season[h % period] for h in range(horizon)]


def mean_forecast(train: Series, horizon: int) -> List[float]:
    """Forecast the training mean for every horizon step."""
    vals = _validate_series(train, 1, "train")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return [mean(vals)] * horizon


def drift_forecast(train: Series, horizon: int) -> List[float]:
    """
    Drift method: extrapolate the average historical change,
    ``y[n+h] = y[n] + h * (y[n]-y[1]) / (n-1)``.
    """
    vals = _validate_series(train, 2, "train")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    slope = (vals[-1] - vals[0]) / (len(vals) - 1)
    return [vals[-1] + (h + 1) * slope for h in range(horizon)]


# ======================================================================
# Backtesting
# ======================================================================

def train_test_split_ts(
    x: Series,
    test_size: int,
) -> Tuple[List[float], List[float]]:
    """Chronological split: first ``n-test_size`` train, rest test."""
    vals = _validate_series(x, 2)
    if test_size < 1 or test_size >= len(vals):
        raise ValueError("test_size must be in [1, len(series)-1]")
    return vals[:-test_size], vals[-test_size:]


def expanding_window_splits(
    n: int,
    initial_train: int,
    horizon: int = 1,
    step: int = 1,
) -> List[Tuple[int, int]]:
    """
    ``(train_end, test_end)`` index pairs for expanding-window CV:
    train is ``x[:train_end]``, test is ``x[train_end:test_end]``.
    """
    if initial_train < 1:
        raise ValueError("initial_train must be >= 1")
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be >= 1")
    splits: List[Tuple[int, int]] = []
    train_end = initial_train
    while train_end + horizon <= n:
        splits.append((train_end, train_end + horizon))
        train_end += step
    if not splits:
        raise ValueError("no valid splits: series too short")
    return splits


def sliding_window_splits(
    n: int,
    window: int,
    horizon: int = 1,
    step: int = 1,
) -> List[Tuple[int, int, int]]:
    """
    ``(train_start, train_end, test_end)`` triples for sliding-window
    CV with a fixed-size training window.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be >= 1")
    splits: List[Tuple[int, int, int]] = []
    start = 0
    while start + window + horizon <= n:
        splits.append((start, start + window, start + window + horizon))
        start += step
    if not splits:
        raise ValueError("no valid splits: series too short")
    return splits


@dataclass
class BacktestResult:
    """Aggregated rolling-origin backtest outcome."""
    horizon: int
    n_folds: int
    actuals: List[float]       # flattened across folds, in order
    predictions: List[float]   # flattened across folds, in order
    fold_metrics: List[dict]   # evaluate_forecast dict per fold
    metrics: dict              # evaluate_forecast over all points
    origins: List[int]         # train_end index of each fold


def rolling_origin_backtest(
    x: Series,
    forecaster: Callable[[List[float], int], Sequence[float]],
    initial_train: int,
    horizon: int = 1,
    step: int = 1,
    window: Optional[int] = None,
    period: int = 1,
) -> BacktestResult:
    """
    Rolling-origin (time-series CV) backtest.

    ``forecaster(train, horizon)`` must return exactly ``horizon``
    forecasts. With ``window=None`` the training set expands; with a
    fixed ``window`` it slides. Metrics aggregate every forecast
    point across folds, and per-fold metrics are kept too.
    """
    vals = _validate_series(x, 2)
    if horizon < 1 or step < 1:
        raise ValueError("horizon and step must be >= 1")
    if window is not None and window < 1:
        raise ValueError("window must be >= 1")

    if window is None:
        folds = [
            (0, train_end, test_end)
            for train_end, test_end in expanding_window_splits(
                len(vals), initial_train, horizon=horizon, step=step
            )
        ]
    else:
        if initial_train != window:
            # initial_train is ignored for sliding windows; the first
            # fold trains on x[:window]. Keep behaviour explicit.
            pass
        folds = sliding_window_splits(
            len(vals), window, horizon=horizon, step=step
        )

    all_actual: List[float] = []
    all_pred: List[float] = []
    fold_metrics: List[dict] = []
    origins: List[int] = []
    for train_start, train_end, test_end in folds:
        train = vals[train_start:train_end]
        actual = vals[train_end:test_end]
        predicted = [float(v) for v in forecaster(list(train), horizon)]
        if len(predicted) != horizon:
            raise ValueError(
                f"forecaster returned {len(predicted)} values, "
                f"expected horizon={horizon}"
            )
        fold_metrics.append(
            evaluate_forecast(actual, predicted, train=train, period=period)
            if len(train) > period else evaluate_forecast(actual, predicted)
        )
        all_actual.extend(actual)
        all_pred.extend(predicted)
        origins.append(train_end)

    metrics = evaluate_forecast(
        all_actual, all_pred,
        train=vals[:folds[0][1]] if folds[0][1] > period else None,
        period=period,
    )
    return BacktestResult(
        horizon=horizon,
        n_folds=len(folds),
        actuals=all_actual,
        predictions=all_pred,
        fold_metrics=fold_metrics,
        metrics=metrics,
        origins=origins,
    )


def backtest_ar(
    x: Series,
    order: int = 1,
    initial_train: int = 20,
    horizon: int = 1,
    step: int = 1,
) -> BacktestResult:
    """Convenience backtest for an AR(p) forecaster."""
    def _forecaster(train: List[float], h: int) -> List[float]:
        return fit_ar(train, order=order).forecast(h)
    return rolling_origin_backtest(
        x, _forecaster, initial_train=initial_train,
        horizon=horizon, step=step,
    )


def backtest_holt_winters(
    x: Series,
    period: int,
    initial_train: Optional[int] = None,
    horizon: int = 1,
    step: int = 1,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.1,
    seasonal_type: str = "additive",
) -> BacktestResult:
    """Convenience backtest for a Holt-Winters forecaster."""
    if initial_train is None:
        initial_train = 2 * period
    def _forecaster(train: List[float], h: int) -> List[float]:
        model = holt_winters(
            train, period=period, alpha=alpha, beta=beta,
            gamma=gamma, seasonal_type=seasonal_type,
        )
        return model.forecast(h)
    return rolling_origin_backtest(
        x, _forecaster, initial_train=initial_train,
        horizon=horizon, step=step, period=period,
    )


def compare_forecasters(
    x: Series,
    forecasters: dict,
    initial_train: int,
    horizon: int = 1,
    step: int = 1,
) -> dict:
    """
    Backtest several named forecasters on identical folds and return
    ``{name: BacktestResult}`` sorted by RMSE (best first).
    """
    if not forecasters:
        raise ValueError("forecasters must not be empty")
    results = {}
    for name, fn in forecasters.items():
        results[name] = rolling_origin_backtest(
            x, fn, initial_train=initial_train,
            horizon=horizon, step=step,
        )
    return dict(sorted(results.items(), key=lambda kv: kv[1].metrics["rmse"]))


# ======================================================================
# Small extras: rolling statistics & stationarity-flavoured helpers
# ======================================================================

def rolling_mean(x: Series, window: int) -> MaybeSeries:
    """Alias of :func:`simple_moving_average`."""
    return simple_moving_average(x, window)


def rolling_std(x: Series, window: int, ddof: int = 0) -> MaybeSeries:
    """Trailing rolling standard deviation, aligned, None-padded."""
    vals = _validate_series(x, 1)
    _validate_window(window, len(vals))
    out: MaybeSeries = [None] * (window - 1)
    for i in range(window - 1, len(vals)):
        out.append(std_dev(vals[i - window + 1: i + 1], ddof=ddof))
    return out


def rolling_min(x: Series, window: int) -> MaybeSeries:
    """Trailing rolling minimum, aligned, None-padded."""
    vals = _validate_series(x, 1)
    _validate_window(window, len(vals))
    out: MaybeSeries = [None] * (window - 1)
    for i in range(window - 1, len(vals)):
        out.append(min(vals[i - window + 1: i + 1]))
    return out


def rolling_max(x: Series, window: int) -> MaybeSeries:
    """Trailing rolling maximum, aligned, None-padded."""
    vals = _validate_series(x, 1)
    _validate_window(window, len(vals))
    out: MaybeSeries = [None] * (window - 1)
    for i in range(window - 1, len(vals)):
        out.append(max(vals[i - window + 1: i + 1]))
    return out


def pct_change(x: Series, lag: int = 1) -> MaybeSeries:
    """Percentage change versus ``lag`` steps ago, aligned."""
    vals = _validate_series(x, 1)
    if lag < 1:
        raise ValueError("lag must be >= 1")
    out: MaybeSeries = [None] * min(lag, len(vals))
    for i in range(lag, len(vals)):
        prev = vals[i - lag]
        out.append(None if prev == 0 else (vals[i] - prev) / abs(prev) * 100.0)
    return out


def summary_stats(x: Series) -> dict:
    """One-shot descriptive summary of a series."""
    vals = _validate_series(x, 1)
    intercept, slope = linear_trend(vals) if len(vals) >= 2 else (vals[0], 0.0)
    return {
        "n": len(vals),
        "mean": mean(vals),
        "median": median(vals),
        "std": std_dev(vals),
        "variance": variance(vals),
        "min": min(vals),
        "max": max(vals),
        "q1": quantile(vals, 0.25),
        "q3": quantile(vals, 0.75),
        "trend_intercept": intercept,
        "trend_slope": slope,
        "first": vals[0],
        "last": vals[-1],
    }
