"""Tests for src/timeseries.py — pure stdlib unittest, 40+ cases."""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import timeseries as ts  # noqa: E402


def seasonal_series(n=48, period=4, trend=0.5, amp=5.0, base=10.0):
    return [base + trend * t + amp * math.sin(2 * math.pi * t / period)
            for t in range(n)]


class TestHelpers(unittest.TestCase):
    def test_mean_median_quantile(self):
        self.assertAlmostEqual(ts.mean([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(ts.median([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(ts.quantile([1, 2, 3, 4], 0.25), 1.75)
        self.assertAlmostEqual(ts.percentile([1, 2, 3, 4], 100), 4.0)

    def test_variance_std(self):
        self.assertAlmostEqual(ts.variance([2, 4, 4, 4, 5, 5, 7, 9]), 4.0)
        self.assertAlmostEqual(ts.std_dev([2, 4, 4, 4, 5, 5, 7, 9]), 2.0)
        self.assertGreater(ts.variance([1, 2, 3], ddof=1),
                           ts.variance([1, 2, 3], ddof=0))

    def test_linear_trend_and_detrend(self):
        intercept, slope = ts.linear_trend([3, 5, 7, 9])
        self.assertAlmostEqual(intercept, 3.0)
        self.assertAlmostEqual(slope, 2.0)
        self.assertTrue(all(abs(v) < 1e-9 for v in ts.detrend([3, 5, 7, 9])))

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            ts.mean([])
        with self.assertRaises(ValueError):
            ts.mean([1.0, float("nan")])

    def test_summary_stats(self):
        s = ts.summary_stats([1, 2, 3, 4, 5])
        self.assertEqual(s["n"], 5)
        self.assertAlmostEqual(s["trend_slope"], 1.0)
        self.assertEqual(s["min"], 1.0)
        self.assertEqual(s["max"], 5.0)


class TestDifferencing(unittest.TestCase):
    def test_difference(self):
        self.assertEqual(ts.difference([1, 3, 6, 10]), [2.0, 3.0, 4.0])

    def test_difference_order2(self):
        self.assertEqual(ts.difference([1, 3, 6, 10], order=2), [1.0, 1.0])

    def test_seasonal_difference(self):
        x = [10, 20, 11, 21, 12, 22]
        self.assertEqual(ts.seasonal_difference(x, 2), [1.0, 1.0, 1.0, 1.0])

    def test_inverse_difference_roundtrip(self):
        x = [5.0, 8.0, 6.0, 11.0, 13.0]
        rebuilt = ts.inverse_difference(ts.difference(x), x[:1])
        self.assertEqual(rebuilt, x)

    def test_log_exp_roundtrip(self):
        x = [1.0, math.e, math.e ** 2]
        for a, b in zip(ts.exp_transform(ts.log_transform(x)), x):
            self.assertAlmostEqual(a, b)
        with self.assertRaises(ValueError):
            ts.log_transform([1.0, 0.0])

    def test_difference_too_short(self):
        with self.assertRaises(ValueError):
            ts.difference([1.0], lag=1)


class TestMovingAverages(unittest.TestCase):
    def test_sma(self):
        self.assertEqual(ts.simple_moving_average([1, 2, 3, 4], 2),
                         [None, 1.5, 2.5, 3.5])

    def test_sma_window1_and_too_big(self):
        self.assertEqual(ts.simple_moving_average([1, 2], 1), [1.0, 2.0])
        with self.assertRaises(ValueError):
            ts.simple_moving_average([1, 2], 3)

    def test_weighted_ma(self):
        out = ts.weighted_moving_average([1, 2, 3], [1, 3])
        self.assertIsNone(out[0])
        self.assertAlmostEqual(out[1], (1 * 1 + 3 * 2) / 4)
        self.assertAlmostEqual(out[2], (1 * 2 + 3 * 3) / 4)

    def test_ema_alpha1_and_span(self):
        self.assertEqual(ts.exponential_moving_average([1, 5, 2], alpha=1.0),
                         [1.0, 5.0, 2.0])
        out = ts.exponential_moving_average([10, 10, 10], span=5)
        self.assertTrue(all(abs(v - 10) < 1e-12 for v in out))
        with self.assertRaises(ValueError):
            ts.exponential_moving_average([1, 2])
        with self.assertRaises(ValueError):
            ts.exponential_moving_average([1, 2], alpha=0.5, span=3)

    def test_ema_adjust(self):
        out = ts.exponential_moving_average([1, 2, 3], alpha=0.5, adjust=True)
        self.assertAlmostEqual(out[0], 1.0)
        self.assertAlmostEqual(out[-1], (3 + 0.5 * 2 + 0.25 * 1) / 1.75)

    def test_centered_ma_odd_even(self):
        odd = ts.centered_moving_average([1, 2, 3, 4, 5], 3)
        self.assertEqual(odd, [None, 2.0, 3.0, 4.0, None])
        even = ts.centered_moving_average([1, 2, 3, 4, 5, 6], 4)
        self.assertAlmostEqual(even[2], 3.0)
        self.assertAlmostEqual(even[3], 4.0)

    def test_cumulative_and_double_and_triangular(self):
        self.assertEqual(ts.cumulative_moving_average([2, 4, 6]),
                         [2.0, 3.0, 4.0])
        dbl = ts.double_moving_average([1, 2, 3, 4, 5], 2)
        self.assertEqual(len(dbl), 5)
        self.assertAlmostEqual(dbl[-1], 4.0)
        tri = ts.triangular_moving_average([1, 2, 3], 3)
        self.assertAlmostEqual(tri[2], 2.0)

    def test_rolling_stats(self):
        self.assertEqual(ts.rolling_min([3, 1, 4], 2), [None, 1.0, 1.0])
        self.assertEqual(ts.rolling_max([3, 1, 4], 2), [None, 3.0, 4.0])
        self.assertAlmostEqual(ts.rolling_std([2, 4], 2)[1], 1.0)
        pct = ts.pct_change([100, 110, 99])
        self.assertAlmostEqual(pct[1], 10.0)
        self.assertAlmostEqual(pct[2], -10.0)


class TestDecomposition(unittest.TestCase):
    def test_additive_recovers_seasonal(self):
        x = seasonal_series()
        d = ts.classical_decomposition(x, 4, model="additive")
        self.assertAlmostEqual(sum(d.seasonal_indices), 0.0, places=9)
        self.assertAlmostEqual(d.seasonal_indices[1], 5.0, places=6)
        self.assertAlmostEqual(d.seasonal_indices[3], -5.0, places=6)
        residuals = [r for r in d.residual if r is not None]
        self.assertTrue(all(abs(r) < 1e-6 for r in residuals))

    def test_multiplicative(self):
        x = [100 * (1.1 ** (t // 4)) * [0.8, 1.2, 1.0, 1.0][t % 4]
             for t in range(40)]
        d = ts.classical_decomposition(x, 4, model="multiplicative")
        self.assertAlmostEqual(sum(d.seasonal_indices) / 4, 1.0, places=9)
        self.assertLess(d.seasonal_indices[0], 1.0)
        self.assertGreater(d.seasonal_indices[1], 1.0)

    def test_deseasonalize_removes_seasonality(self):
        x = seasonal_series()
        flat = ts.deseasonalize(x, 4)
        diffs = ts.difference(flat)
        self.assertTrue(all(abs(d - 0.5) < 1e-6 for d in diffs))

    def test_decomposition_errors(self):
        with self.assertRaises(ValueError):
            ts.classical_decomposition([1, 2, 3], 4)
        with self.assertRaises(ValueError):
            ts.classical_decomposition([1] * 12, 4, model="bogus")
        with self.assertRaises(ValueError):
            ts.classical_decomposition([-1] * 12, 4, model="multiplicative")


class TestExponentialSmoothing(unittest.TestCase):
    def test_ses_constant(self):
        r = ts.simple_exponential_smoothing([7.0] * 10, alpha=0.4)
        self.assertAlmostEqual(r.level, 7.0)
        self.assertEqual(r.forecast(3), [7.0, 7.0, 7.0])
        self.assertAlmostEqual(r.sse, 0.0)

    def test_ses_alpha_validation(self):
        with self.assertRaises(ValueError):
            ts.simple_exponential_smoothing([1, 2], alpha=1.5)

    def test_holt_tracks_trend(self):
        x = [float(2 * t + 1) for t in range(20)]
        r = ts.holt_linear_trend(x, alpha=0.8, beta=0.5)
        fc = r.forecast(3)
        self.assertAlmostEqual(fc[0], 41.0, delta=1.0)
        self.assertLess(fc[0], fc[1])
        self.assertLess(fc[1], fc[2])

    def test_damped_holt_flattens(self):
        x = [float(t) for t in range(30)]
        damped = ts.damped_holt(x, alpha=0.8, beta=0.5, phi=0.8)
        plain = ts.holt_linear_trend(x, alpha=0.8, beta=0.5)
        self.assertLess(damped.forecast(10)[-1], plain.forecast(10)[-1])
        with self.assertRaises(ValueError):
            ts.damped_holt(x, phi=0.0)

    def test_holt_winters_additive_forecast(self):
        x = seasonal_series(40)
        r = ts.holt_winters(x, period=4)
        fc = r.forecast(4)
        truth = seasonal_series(44)[40:]
        for f, t in zip(fc, truth):
            self.assertAlmostEqual(f, t, delta=1.5)

    def test_holt_winters_multiplicative(self):
        x = [100 + 2 * t for t in range(40)]
        x = [v * [0.8, 1.2, 1.0, 1.0][i % 4] for i, v in enumerate(x)]
        r = ts.holt_winters(x, period=4, seasonal_type="multiplicative")
        fc = r.forecast(4)
        self.assertEqual(len(fc), 4)
        self.assertTrue(all(v > 0 for v in fc))
        self.assertLess(fc[0], fc[1])  # low season then high season

    def test_holt_winters_errors(self):
        with self.assertRaises(ValueError):
            ts.holt_winters([1.0] * 6, period=4)

    def test_optimize_ses_and_holt(self):
        x = [float(t) + (1 if t % 2 else -1) for t in range(30)]
        best_ses = ts.optimize_ses_alpha(x)
        self.assertTrue(0 < best_ses.alpha < 1)
        best_holt = ts.optimize_holt(x)
        self.assertLessEqual(
            best_holt.sse,
            ts.holt_linear_trend(x, alpha=0.1, beta=0.01).sse + 1e-9)


class TestAR(unittest.TestCase):
    def _ar1_series(self, phi=0.7, n=300, seed=42):
        rng = random.Random(seed)
        y = [0.0]
        for _ in range(n - 1):
            y.append(phi * y[-1] + rng.gauss(0, 1))
        return y

    def test_fit_ar1_recovers_phi(self):
        model = ts.fit_ar(self._ar1_series(), order=1)
        self.assertAlmostEqual(model.coefficients[0], 0.7, delta=0.15)
        self.assertEqual(model.order, 1)
        self.assertIsNone(model.fitted[0])
        self.assertEqual(len(model.residuals), 299)

    def test_fit_ar2_and_forecast(self):
        rng = random.Random(1)
        y = [0.0, 0.0]
        for _ in range(300):
            y.append(0.5 * y[-1] + 0.3 * y[-2] + rng.gauss(0, 0.5))
        model = ts.fit_ar(y, order=2)
        self.assertAlmostEqual(model.coefficients[0], 0.5, delta=0.15)
        self.assertAlmostEqual(model.coefficients[1], 0.3, delta=0.15)
        fc = model.forecast(5)
        self.assertEqual(len(fc), 5)
        self.assertEqual(fc, ts.forecast_ar(model, 5))

    def test_ar_forecast_decays_to_mean(self):
        model = ts.fit_ar(self._ar1_series(), order=1)
        fc = model.forecast(50)
        self.assertAlmostEqual(fc[-1], model.intercept /
                               (1 - model.coefficients[0]), delta=0.5)

    def test_select_ar_order(self):
        model = ts.select_ar_order(self._ar1_series(), max_order=4,
                                   criterion="bic")
        self.assertIn(model.order, (1, 2))
        self.assertTrue(math.isfinite(model.aic))
        self.assertTrue(math.isfinite(model.bic))

    def test_ar_errors(self):
        with self.assertRaises(ValueError):
            ts.fit_ar([1.0, 2.0], order=2)
        with self.assertRaises(ValueError):
            ts.fit_ar([1.0] * 20, order=1)  # singular with intercept


class TestAutocorrelation(unittest.TestCase):
    def test_acf_lag0_and_decay(self):
        rng = random.Random(42)
        y = [0.0]
        for _ in range(299):
            y.append(0.8 * y[-1] + rng.gauss(0, 1))
        r = ts.acf(y, max_lag=5)
        self.assertAlmostEqual(r[0], 1.0)
        self.assertGreater(r[1], 0.5)
        self.assertGreater(r[1], r[3])

    def test_acf_white_noise_small(self):
        rng = random.Random(7)
        y = [rng.gauss(0, 1) for _ in range(500)]
        r = ts.acf(y, max_lag=5)
        self.assertTrue(all(abs(v) < 0.15 for v in r[1:]))
        self.assertTrue(ts.is_white_noise(y, lags=5))

    def test_pacf_ar1_cuts_off(self):
        rng = random.Random(42)
        y = [0.0]
        for _ in range(299):
            y.append(0.8 * y[-1] + rng.gauss(0, 1))
        p = ts.pacf(y, max_lag=5)
        self.assertAlmostEqual(p[0], 1.0)
        self.assertGreater(p[1], 0.5)
        self.assertLess(abs(p[2]), 0.2)

    def test_autocovariance_and_ljung_box(self):
        cov = ts.autocovariance([1, 2, 3, 4], max_lag=1)
        self.assertAlmostEqual(cov[0], 1.25)
        q, df = ts.ljung_box([1, 2, 3, 4, 5, 6, 7, 8], lags=3)
        self.assertEqual(df, 3)
        self.assertGreater(q, 0)
        with self.assertRaises(ValueError):
            ts.acf([5.0] * 10)


class TestAnomalies(unittest.TestCase):
    def test_zscore(self):
        x = [10.0] * 30 + [100.0]
        found = ts.zscore_anomalies(x, threshold=3.0)
        self.assertEqual([a.index for a in found], [30])

    def test_iqr(self):
        x = [float(v) for v in range(1, 21)] + [200.0]
        found = ts.iqr_anomalies(x)
        self.assertEqual([a.index for a in found], [20])

    def test_mad(self):
        x = [10.0, 11.0, 9.0, 10.5, 9.5] * 6 + [80.0]
        found = ts.mad_anomalies(x)
        self.assertIn(30, [a.index for a in found])

    def test_residual_anomalies_seasonal(self):
        x = seasonal_series(48)
        x[25] += 30.0
        found = ts.residual_anomalies(x, period=4, threshold=3.0)
        self.assertIn(25, [a.index for a in found])

    def test_rolling_zscore(self):
        x = [10.0, 10.1, 9.9, 10.0, 10.2, 9.8] * 3 + [50.0]
        found = ts.rolling_zscore_anomalies(x, window=6, threshold=3.0)
        self.assertIn(len(x) - 1, [a.index for a in found])

    def test_no_anomalies_in_clean_data(self):
        self.assertEqual(ts.zscore_anomalies([1.0, 2.0, 3.0, 2.0, 1.0]), [])
        self.assertEqual(ts.iqr_anomalies([1.0, 2.0, 3.0, 4.0, 5.0]), [])


class TestChangepoints(unittest.TestCase):
    def test_cusum(self):
        self.assertEqual(ts.cusum([1, 2, 3], target=2.0), [-1.0, -1.0, 0.0])

    def test_single_mean_shift(self):
        rng = random.Random(0)
        x = [rng.gauss(0, 0.5) for _ in range(30)] + \
            [rng.gauss(10, 0.5) for _ in range(30)]
        cps = ts.detect_changepoints_mean(x, min_size=5)
        self.assertEqual(len(cps), 1)
        self.assertAlmostEqual(cps[0], 30, delta=2)

    def test_two_mean_shifts_and_segment_means(self):
        x = [0.0] * 20 + [10.0] * 20 + [0.0] * 20
        # tiny deterministic jitter so variance > 0
        x = [v + (0.01 if i % 2 else -0.01) for i, v in enumerate(x)]
        cps = ts.binary_segmentation(x, min_size=5)
        self.assertEqual(cps, [20, 40])
        means = ts.segment_means(x, cps)
        self.assertAlmostEqual(means[0], 0.0, delta=0.1)
        self.assertAlmostEqual(means[1], 10.0, delta=0.1)

    def test_no_changepoint_in_constant(self):
        self.assertEqual(ts.detect_changepoints_mean([5.0] * 40), [])

    def test_variance_changepoint(self):
        rng = random.Random(3)
        x = [rng.gauss(0, 0.1) for _ in range(40)] + \
            [rng.gauss(0, 5.0) for _ in range(40)]
        cps = ts.detect_changepoints_variance(x, window=10, threshold=3.0)
        self.assertTrue(any(abs(c - 40) <= 10 for c in cps))


class TestEvaluation(unittest.TestCase):
    def test_mae_rmse_mse(self):
        self.assertAlmostEqual(ts.mae([1, 2, 3], [1, 2, 5]), 2 / 3)
        self.assertAlmostEqual(ts.mse([1, 2, 3], [1, 2, 5]), 4 / 3)
        self.assertAlmostEqual(ts.rmse([1, 2, 3], [1, 2, 5]),
                               math.sqrt(4 / 3))

    def test_mape_smape(self):
        self.assertAlmostEqual(ts.mape([100, 100], [110, 90]), 10.0)
        self.assertAlmostEqual(ts.smape([100], [100]), 0.0)
        self.assertAlmostEqual(ts.smape([0], [0]), 0.0)
        with self.assertRaises(ValueError):
            ts.mape([0, 1], [1, 1])

    def test_bias_r2(self):
        self.assertAlmostEqual(ts.bias([1, 2], [2, 3]), 1.0)
        self.assertAlmostEqual(ts.r_squared([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertLess(ts.r_squared([1, 2, 3], [3, 2, 1]), 0)

    def test_mase_and_evaluate_bundle(self):
        train = [float(t) for t in range(20)]
        self.assertAlmostEqual(
            ts.mase([20, 21], [20, 21], train), 0.0)
        bundle = ts.evaluate_forecast([1, 2, 3], [1, 2, 4], train=train)
        for key in ("mae", "rmse", "mape", "smape", "bias", "mase"):
            self.assertIn(key, bundle)
        zero_bundle = ts.evaluate_forecast([0, 1], [0, 1])
        self.assertIsNone(zero_bundle["mape"])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            ts.mae([1, 2], [1])


class TestBaselinesAndBacktesting(unittest.TestCase):
    def test_naive_baselines(self):
        self.assertEqual(ts.naive_forecast([1, 2, 9], 2), [9.0, 9.0])
        self.assertEqual(
            ts.seasonal_naive_forecast([1, 2, 3, 4, 5, 6], 4, period=3),
            [4.0, 5.0, 6.0, 4.0])
        self.assertEqual(ts.mean_forecast([2, 4], 2), [3.0, 3.0])
        self.assertEqual(ts.drift_forecast([0, 10], 2), [20.0, 30.0])

    def test_train_test_split(self):
        train, test = ts.train_test_split_ts([1, 2, 3, 4, 5], 2)
        self.assertEqual(train, [1.0, 2.0, 3.0])
        self.assertEqual(test, [4.0, 5.0])
        with self.assertRaises(ValueError):
            ts.train_test_split_ts([1, 2], 2)

    def test_window_splits(self):
        self.assertEqual(ts.expanding_window_splits(10, 6, horizon=2, step=2),
                         [(6, 8), (8, 10)])
        self.assertEqual(ts.sliding_window_splits(10, 5, horizon=1, step=2),
                         [(0, 5, 6), (2, 7, 8), (4, 9, 10)])

    def test_rolling_origin_backtest_naive(self):
        x = [float(t) for t in range(30)]
        result = ts.rolling_origin_backtest(
            x, lambda tr, h: ts.naive_forecast(tr, h),
            initial_train=20, horizon=1)
        self.assertEqual(result.n_folds, 10)
        self.assertAlmostEqual(result.metrics["mae"], 1.0)
        self.assertEqual(len(result.fold_metrics), 10)

    def test_backtest_sliding_window_and_horizon(self):
        x = seasonal_series(48)
        result = ts.rolling_origin_backtest(
            x, lambda tr, h: ts.seasonal_naive_forecast(tr, h, 4),
            initial_train=16, horizon=4, step=4, window=16, period=4)
        self.assertGreater(result.n_folds, 0)
        self.assertEqual(len(result.actuals), result.n_folds * 4)
        # seasonal naive on a trending series errs by trend*period
        self.assertAlmostEqual(result.metrics["mae"], 2.0, delta=0.01)

    def test_backtest_ar_and_holt_winters(self):
        rng = random.Random(42)
        y = [0.0]
        for _ in range(119):
            y.append(0.7 * y[-1] + rng.gauss(0, 1))
        ar_result = ts.backtest_ar(y, order=1, initial_train=60, step=5)
        self.assertGreater(ar_result.n_folds, 0)
        self.assertLess(ar_result.metrics["mase"], 1.2)

        x = seasonal_series(60)
        hw_result = ts.backtest_holt_winters(x, period=4, horizon=4, step=4)
        self.assertLess(hw_result.metrics["mae"], 2.0)

    def test_compare_forecasters_sorted_by_rmse(self):
        x = [float(t) for t in range(40)]
        results = ts.compare_forecasters(
            x,
            {"naive": lambda tr, h: ts.naive_forecast(tr, h),
             "drift": lambda tr, h: ts.drift_forecast(tr, h),
             "mean": lambda tr, h: ts.mean_forecast(tr, h)},
            initial_train=20, horizon=2, step=2)
        names = list(results.keys())
        self.assertEqual(names[0], "drift")  # perfect on a linear series
        self.assertAlmostEqual(results["drift"].metrics["rmse"], 0.0)

    def test_backtest_bad_forecaster_raises(self):
        with self.assertRaises(ValueError):
            ts.rolling_origin_backtest(
                [1.0] * 20, lambda tr, h: [1.0],
                initial_train=10, horizon=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
