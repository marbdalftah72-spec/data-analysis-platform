"""Tests for src/stats_engine.py -- run with pytest or unittest.

Reference values are textbook / known-distribution values (e.g.
Phi(1.96)=0.975, t_{0.975,10}=2.228, chi2_{0.95,1}=3.841).
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import stats_engine as s  # noqa: E402


class TestDescriptive(unittest.TestCase):
    def test_mean_median_mode(self):
        self.assertAlmostEqual(s.mean([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(s.median([3, 1, 2]), 2.0)
        self.assertAlmostEqual(s.median([1, 2, 3, 4]), 2.5)
        self.assertEqual(s.mode([1, 2, 2, 3]), 2.0)
        self.assertEqual(s.modes([1, 1, 2, 2, 3]), [1.0, 2.0])

    def test_variance_stdev(self):
        data = [2, 4, 4, 4, 5, 5, 7, 9]  # classic example: pstdev = 2
        self.assertAlmostEqual(s.pvariance(data), 4.0)
        self.assertAlmostEqual(s.pstdev(data), 2.0)
        self.assertAlmostEqual(s.variance(data), 32.0 / 7.0)
        self.assertAlmostEqual(s.stdev(data), math.sqrt(32.0 / 7.0))

    def test_quantiles_iqr(self):
        data = list(range(1, 11))
        self.assertAlmostEqual(s.quantile(data, 0.25), 3.25)
        self.assertAlmostEqual(s.percentile(data, 90), 9.1)
        q1, med, q3 = s.quartiles(data)
        self.assertAlmostEqual((q1, med, q3), (3.25, 5.5, 7.75))
        self.assertAlmostEqual(s.iqr(data), 4.5)

    def test_range_midrange(self):
        self.assertAlmostEqual(s.data_range([3, 9, -2]), 11.0)
        self.assertAlmostEqual(s.midrange([3, 9, -2]), 3.5)

    def test_skewness_symmetric(self):
        self.assertAlmostEqual(s.skewness([1, 2, 3, 4, 5]), 0.0, places=10)
        self.assertGreater(s.skewness([1, 1, 1, 2, 10]), 0.0)

    def test_kurtosis(self):
        # uniform-ish discrete sample has negative excess kurtosis
        self.assertLess(s.kurtosis(list(range(1, 21))), 0.0)
        self.assertAlmostEqual(
            s.kurtosis(list(range(1, 21)), excess=False)
            - s.kurtosis(list(range(1, 21))), 3.0)

    def test_trimmed_winsorized(self):
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
        self.assertAlmostEqual(s.trimmed_mean(data, 0.1), 5.5)
        self.assertLess(s.winsorized_mean(data, 0.1), s.mean(data))

    def test_geometric_harmonic(self):
        self.assertAlmostEqual(s.geometric_mean([1, 4]), 2.0)
        self.assertAlmostEqual(s.harmonic_mean([1, 2, 4]), 12.0 / 7.0)
        with self.assertRaises(ValueError):
            s.geometric_mean([1, -1])

    def test_mad(self):
        self.assertAlmostEqual(s.mad([1, 1, 2, 2, 4, 6, 9]), 1.0)
        self.assertAlmostEqual(s.mad([1, 1, 2, 2, 4, 6, 9], scaled=True),
                               1.4826)

    def test_describe(self):
        d = s.describe([1, 2, 3, 4, 5])
        self.assertEqual(d["count"], 5.0)
        self.assertAlmostEqual(d["mean"], 3.0)
        self.assertAlmostEqual(d["sum"], 15.0)
        self.assertIn("skewness", d)

    def test_frequency_table(self):
        table = s.frequency_table(list(range(100)), bins=10)
        self.assertEqual(len(table), 10)
        self.assertAlmostEqual(sum(r["count"] for r in table), 100.0)
        self.assertAlmostEqual(table[-1]["cumulative"], 1.0)

    def test_zscores_standardize_scale(self):
        z = s.zscores([1, 2, 3, 4, 5])
        self.assertAlmostEqual(s.mean(z), 0.0, places=10)
        self.assertAlmostEqual(s.pstdev(z), 1.0, places=10)
        self.assertAlmostEqual(s.stdev(s.standardize([2, 4, 6, 8])), 1.0)
        self.assertEqual(s.min_max_scale([0, 5, 10]), [0.0, 0.5, 1.0])

    def test_covariance_and_matrices(self):
        self.assertAlmostEqual(s.covariance([1, 2, 3], [2, 4, 6]), 2.0)
        cm = s.covariance_matrix([[1, 2, 3], [2, 4, 6]])
        self.assertAlmostEqual(cm[0][1], 2.0)
        rm = s.correlation_matrix([[1, 2, 3], [2, 4, 6], [3, 2, 1]])
        self.assertAlmostEqual(rm[0][1], 1.0)
        self.assertAlmostEqual(rm[0][2], -1.0)
        self.assertAlmostEqual(rm[1][1], 1.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            s.mean([])
        with self.assertRaises(ValueError):
            s.variance([1])
        with self.assertRaises(ValueError):
            s.quantile([1, 2], 1.5)


class TestDistributions(unittest.TestCase):
    def test_normal_pdf_cdf(self):
        self.assertAlmostEqual(s.normal_pdf(0), 0.3989422804, places=9)
        self.assertAlmostEqual(s.normal_cdf(0), 0.5)
        self.assertAlmostEqual(s.normal_cdf(1.96), 0.9750021, places=6)
        self.assertAlmostEqual(s.normal_cdf(-1.0), 1 - s.normal_cdf(1.0))

    def test_normal_ppf(self):
        self.assertAlmostEqual(s.normal_ppf(0.975), 1.959964, places=5)
        self.assertAlmostEqual(s.normal_ppf(0.5), 0.0, places=10)
        self.assertAlmostEqual(s.normal_cdf(s.normal_ppf(0.01)), 0.01,
                               places=9)
        self.assertAlmostEqual(s.normal_ppf(0.975, mu=10, sigma=2),
                               10 + 2 * 1.959964, places=4)

    def test_t_distribution(self):
        self.assertAlmostEqual(s.t_cdf(0, 10), 0.5)
        self.assertAlmostEqual(s.t_cdf(2.228139, 10), 0.975, places=5)
        self.assertAlmostEqual(s.t_ppf(0.975, 10), 2.228139, places=4)
        self.assertAlmostEqual(s.t_pdf(0, 1), 1.0 / math.pi, places=9)

    def test_chi2_distribution(self):
        self.assertAlmostEqual(s.chi2_cdf(3.841459, 1), 0.95, places=5)
        self.assertAlmostEqual(s.chi2_sf(3.841459, 1), 0.05, places=5)
        self.assertAlmostEqual(s.chi2_ppf(0.95, 1), 3.841459, places=4)
        self.assertAlmostEqual(s.chi2_cdf(18.307, 10), 0.95, places=4)

    def test_f_distribution(self):
        self.assertAlmostEqual(s.f_cdf(4.964603, 1, 10), 0.95, places=4)
        self.assertAlmostEqual(s.f_sf(4.964603, 1, 10), 0.05, places=4)
        self.assertAlmostEqual(s.f_ppf(0.95, 1, 10), 4.964603, places=3)
        # F(1, df) is the square of t(df)
        self.assertAlmostEqual(s.f_sf(2.228139 ** 2, 1, 10), 0.05, places=4)

    def test_binomial(self):
        self.assertAlmostEqual(s.binomial_pmf(2, 4, 0.5), 0.375)
        self.assertAlmostEqual(s.binomial_cdf(2, 10, 0.5), 0.0546875,
                               places=7)
        total = sum(s.binomial_pmf(k, 12, 0.3) for k in range(13))
        self.assertAlmostEqual(total, 1.0, places=10)
        self.assertAlmostEqual(s.binomial_sf(2, 10, 0.5),
                               1 - 0.0546875, places=7)

    def test_poisson(self):
        self.assertAlmostEqual(s.poisson_pmf(0, 3), math.exp(-3), places=10)
        self.assertAlmostEqual(s.poisson_cdf(2, 3), 0.4231901, places=6)
        total = sum(s.poisson_pmf(k, 4.5) for k in range(40))
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_exponential_uniform(self):
        self.assertAlmostEqual(s.exponential_cdf(1, 1), 1 - math.exp(-1))
        self.assertAlmostEqual(s.exponential_ppf(0.5), math.log(2))
        self.assertAlmostEqual(s.uniform_cdf(0.25, 0, 2), 0.125)
        self.assertAlmostEqual(s.uniform_ppf(0.75, 0, 2), 1.5)
        self.assertAlmostEqual(s.uniform_pdf(1, 0, 2), 0.5)

    def test_beta_gamma(self):
        self.assertAlmostEqual(s.beta_cdf(0.5, 2, 2), 0.5, places=9)
        self.assertAlmostEqual(s.beta_pdf(0.5, 2, 2), 1.5, places=9)
        # gamma shape=1 is exponential
        self.assertAlmostEqual(s.gamma_cdf(1.5, 1, 2.0),
                               s.exponential_cdf(1.5, 0.5), places=9)

    def test_incomplete_functions(self):
        self.assertAlmostEqual(s.regularized_incomplete_beta(0.3, 1, 1), 0.3)
        self.assertAlmostEqual(
            s.regularized_gamma_p(2, 3) + s.regularized_gamma_q(2, 3), 1.0,
            places=10)


class TestCorrelation(unittest.TestCase):
    def test_pearson(self):
        self.assertAlmostEqual(s.pearson_r([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(s.pearson_r([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertAlmostEqual(
            s.pearson_r([1, 2, 3, 4, 5], [2, 4, 5, 4, 5]), 0.7745967,
            places=6)

    def test_spearman(self):
        self.assertAlmostEqual(s.spearman_rho([1, 2, 3, 4], [1, 8, 27, 64]),
                               1.0)
        # ties use average ranks
        self.assertAlmostEqual(s.spearman_rho([1, 1, 2], [1, 2, 3]),
                               math.sqrt(3) / 2, places=9)

    def test_kendall(self):
        self.assertAlmostEqual(s.kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]), 1.0)
        self.assertAlmostEqual(s.kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]),
                               -1.0)
        self.assertAlmostEqual(s.kendall_tau([1, 2, 3], [1, 3, 2]), 1 / 3)

    def test_point_biserial_partial(self):
        r = s.point_biserial_r([0, 0, 1, 1], [1, 2, 3, 4])
        self.assertAlmostEqual(r, s.pearson_r([0, 0, 1, 1], [1, 2, 3, 4]))
        # controlling for the common cause removes the correlation
        z = [1, 2, 3, 4, 5, 6, 7, 8]
        x = [v + e for v, e in zip(z, [0.3, -0.2, 0.1, 0.4,
                                       -0.3, 0.2, -0.1, 0.0])]
        y = [v + e for v, e in zip(z, [-0.1, 0.4, -0.3, 0.2,
                                       0.1, -0.4, 0.3, -0.2])]
        self.assertLess(abs(s.partial_correlation(x, y, z)),
                        abs(s.pearson_r(x, y)))

    def test_correlation_test(self):
        res = s.correlation_test(list(range(20)),
                                 [2 * i + (i % 3) for i in range(20)])
        self.assertGreater(res["coefficient"], 0.99)
        self.assertLess(res["p_value"], 0.001)
        res2 = s.correlation_test([1, 2, 3, 4, 5, 6], [1, 3, 2, 5, 4, 6],
                                  method="spearman")
        self.assertAlmostEqual(res2["coefficient"], 0.8857143, places=6)


class TestHypothesisTests(unittest.TestCase):
    def test_z_test(self):
        res = s.z_test_one_sample([10, 12, 11, 13, 12], mu0=10, sigma=2)
        self.assertAlmostEqual(res["statistic"], 1.6 / (2 / math.sqrt(5)))
        self.assertLess(res["p_value"], 0.1)

    def test_t_one_sample(self):
        res = s.t_test_one_sample([5, 6, 7, 8, 9], mu0=5)
        self.assertAlmostEqual(res["mean"], 7.0)
        self.assertLess(res["p_value"], 0.05)
        self.assertAlmostEqual(res["df"], 4.0)

    def test_t_paired(self):
        res = s.t_test_paired([10, 12, 14, 16], [8, 10, 11, 13])
        self.assertAlmostEqual(res["mean_difference"], 2.5)
        self.assertLess(res["p_value"], 0.05)

    def test_t_independent_welch_and_pooled(self):
        x, y = [5, 6, 7, 8, 9], [1, 2, 3, 4, 5]
        welch = s.t_test_independent(x, y)
        pooled = s.t_test_independent(x, y, equal_var=True)
        self.assertAlmostEqual(welch["statistic"], pooled["statistic"],
                               places=9)  # equal n and variance here
        self.assertAlmostEqual(pooled["df"], 8.0)
        self.assertLess(welch["p_value"], 0.01)
        self.assertGreater(welch["cohens_d"], 2.0)

    def test_t_alternatives(self):
        x, y = [5, 6, 7, 8, 9], [1, 2, 3, 4, 5]
        greater = s.t_test_independent(x, y, alternative="greater")
        two = s.t_test_independent(x, y)
        self.assertAlmostEqual(greater["p_value"], two["p_value"] / 2,
                               places=9)

    def test_chi_square_gof(self):
        fair = s.chi_square_goodness_of_fit([16, 18, 16, 14, 12, 24])
        self.assertGreater(fair["p_value"], 0.05)
        loaded = s.chi_square_goodness_of_fit([5, 5, 5, 5, 5, 75])
        self.assertLess(loaded["p_value"], 0.001)
        self.assertAlmostEqual(loaded["df"], 5.0)

    def test_chi_square_independence(self):
        res = s.chi_square_independence([[10, 20], [20, 10]])
        self.assertAlmostEqual(res["statistic"], 20.0 / 3.0, places=9)
        self.assertAlmostEqual(res["df"], 1.0)
        self.assertLess(res["p_value"], 0.05)
        self.assertAlmostEqual(res["expected"][0][0], 15.0)
        self.assertAlmostEqual(res["cramers_v"], 1.0 / 3.0, places=9)

    def test_anova(self):
        res = s.anova_one_way([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertAlmostEqual(res["statistic"], 27.0)
        self.assertAlmostEqual(res["p_value"], 0.001, places=6)
        self.assertAlmostEqual(res["eta_squared"], 0.9)
        self.assertAlmostEqual(res["ss_total"], 60.0)

    def test_anova_no_difference(self):
        res = s.anova_one_way([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
        self.assertAlmostEqual(res["statistic"], 0.0)
        self.assertAlmostEqual(res["p_value"], 1.0)

    def test_kruskal_wallis(self):
        res = s.kruskal_wallis([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertAlmostEqual(res["statistic"], 7.2, places=9)
        self.assertLess(res["p_value"], 0.05)

    def test_mann_whitney(self):
        res = s.mann_whitney_u([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(res["u_x"], 0.0)
        self.assertAlmostEqual(res["u_y"], 9.0)
        same = s.mann_whitney_u([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertGreater(same["p_value"], 0.5)

    def test_wilcoxon(self):
        res = s.wilcoxon_signed_rank([3, 4, 5, 6, 7, 8, 9, 10],
                                     [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertAlmostEqual(res["w_minus"], 0.0)
        self.assertLess(res["p_value"], 0.05)

    def test_sign_test(self):
        res = s.sign_test([1, 2, 3, 4, 5, 6, 7, 8, 9, -1])
        self.assertEqual(res["positives"], 9.0)
        self.assertAlmostEqual(res["p_value"], 0.021484375, places=9)

    def test_proportion_tests(self):
        res = s.proportion_z_test_one(60, 100, 0.5)
        self.assertAlmostEqual(res["statistic"], 2.0)
        self.assertAlmostEqual(res["p_value"], 0.0455003, places=6)
        two = s.proportion_z_test_two(40, 100, 60, 100)
        self.assertLess(two["statistic"], 0)
        self.assertAlmostEqual(two["chi_square"], two["statistic"] ** 2)

    def test_ks_normal(self):
        # deterministic near-normal sample from quantiles
        sample = [s.normal_ppf((i + 0.5) / 50) for i in range(50)]
        res = s.kolmogorov_smirnov_normal(sample, mu=0, sigma=1)
        self.assertLess(res["statistic"], 0.1)
        self.assertGreater(res["p_value"], 0.5)
        shifted = s.kolmogorov_smirnov_normal([v + 2 for v in sample],
                                              mu=0, sigma=1)
        self.assertLess(shifted["p_value"], 0.001)

    def test_levene(self):
        same = s.levene_test([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
        self.assertGreater(same["p_value"], 0.5)
        diff = s.levene_test([[5, 5, 5, 5, 6, 4], [0, 10, -5, 15, 2, 8]])
        self.assertLess(diff["p_value"], 0.05)

    def test_jarque_bera(self):
        sample = [s.normal_ppf((i + 0.5) / 200) for i in range(200)]
        self.assertGreater(s.jarque_bera(sample)["p_value"], 0.05)
        skewed = [0.0] * 90 + [10.0] * 10
        self.assertLess(s.jarque_bera(skewed)["p_value"], 0.001)


class TestRegression(unittest.TestCase):
    def test_simple_perfect_fit(self):
        model = s.linear_regression([1, 2, 3, 4, 5], [3, 5, 7, 9, 11])
        self.assertAlmostEqual(model["slope"], 2.0)
        self.assertAlmostEqual(model["intercept"], 1.0)
        self.assertAlmostEqual(model["r_squared"], 1.0)

    def test_simple_known_values(self):
        model = s.linear_regression([1, 2, 3, 4, 5], [2, 4, 5, 4, 5])
        self.assertAlmostEqual(model["slope"], 0.6)
        self.assertAlmostEqual(model["intercept"], 2.2)
        self.assertAlmostEqual(model["r_squared"], 0.6)
        self.assertAlmostEqual(model["r"], math.sqrt(0.6))
        self.assertAlmostEqual(sum(model["residuals"]), 0.0, places=9)

    def test_multiple_regression_recovers_coefficients(self):
        x1 = [1, 2, 3, 4, 5, 6, 7, 8]
        x2 = [2, 1, 4, 3, 6, 5, 8, 7]
        y = [3 + 2 * a - 1.5 * b for a, b in zip(x1, x2)]
        model = s.multiple_regression(y, [x1, x2])
        self.assertAlmostEqual(model["coefficients"][0], 3.0, places=8)
        self.assertAlmostEqual(model["coefficients"][1], 2.0, places=8)
        self.assertAlmostEqual(model["coefficients"][2], -1.5, places=8)
        self.assertAlmostEqual(model["r_squared"], 1.0, places=9)

    def test_multiple_regression_inference(self):
        x1 = list(range(1, 31))
        x2 = [(i * 7) % 13 for i in x1]
        y = [1 + 0.5 * a + 2 * b + ((i * 37) % 5 - 2) * 0.1
             for i, (a, b) in enumerate(zip(x1, x2))]
        model = s.multiple_regression(y, [x1, x2])
        self.assertLess(model["p_values"][1], 0.001)
        self.assertLess(model["p_values"][2], 0.001)
        self.assertLess(model["f_p_value"], 0.001)
        lo, hi = model["confidence_intervals"][1]
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)
        self.assertLess(model["adj_r_squared"], model["r_squared"])

    def test_predict_and_intervals(self):
        model = s.linear_regression([1, 2, 3, 4, 5, 6],
                                    [2.1, 3.9, 6.2, 7.8, 10.1, 12.0])
        preds = s.predict(model, [[7, 8]])
        self.assertAlmostEqual(preds[1] - preds[0], model["slope"], places=9)
        point, lo, hi = s.prediction_interval(model, [3.5])
        _, clo, chi = s.prediction_interval(model, [3.5], kind="confidence")
        self.assertLess(lo, point)
        self.assertGreater(hi, point)
        self.assertGreater(hi - lo, chi - clo)  # PI wider than CI

    def test_diagnostics_bundle(self):
        x = list(range(1, 21))
        y = [2 * v + ((i * 53) % 7 - 3) for i, v in enumerate(x)]
        model = s.linear_regression(x, y)
        diag = s.regression_diagnostics(model)
        self.assertEqual(len(diag["residuals"]), 20)
        self.assertEqual(len(diag["cooks_distance"]), 20)
        self.assertAlmostEqual(sum(diag["leverage"]), 2.0, places=8)
        self.assertEqual(diag["vif"], [1.0])
        self.assertGreater(diag["durbin_watson"], 0.0)
        self.assertLess(diag["durbin_watson"], 4.0)
        self.assertIn("p_value", diag["breusch_pagan"])

    def test_vif_detects_collinearity(self):
        x1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        x2 = [v + (0.01 if i % 2 else -0.01) for i, v in enumerate(x1)]
        x3 = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
        vifs = s.variance_inflation_factors([x1, x2, x3])
        self.assertGreater(vifs[0], 100)
        self.assertGreater(vifs[1], 100)
        self.assertLess(vifs[2], 5)

    def test_durbin_watson_extremes(self):
        self.assertAlmostEqual(s.durbin_watson([1, -1, 1, -1, 1, -1]),
                               4.0 * 5 / 6, places=9)
        self.assertLess(s.durbin_watson([1, 1.1, 1.2, 1.3, 1.4]), 0.1)

    def test_singular_design_raises(self):
        x = [1, 2, 3, 4, 5]
        with self.assertRaises(ValueError):
            s.multiple_regression([1, 2, 3, 4, 5], [x, [2 * v for v in x]])

    def test_breusch_pagan_heteroscedastic(self):
        x = list(range(1, 61))
        y = [v + (v if i % 2 else -v) * 0.3 for i, v in enumerate(x)]
        model = s.linear_regression(x, y)
        self.assertLess(s.breusch_pagan(model)["p_value"], 0.05)


class TestConfidenceIntervals(unittest.TestCase):
    def test_mean_ci(self):
        est, lo, hi = s.mean_confidence_interval([5, 6, 7, 8, 9])
        self.assertAlmostEqual(est, 7.0)
        self.assertLess(lo, 7.0)
        self.assertGreater(hi, 7.0)
        _, lo99, hi99 = s.mean_confidence_interval([5, 6, 7, 8, 9],
                                                   confidence=0.99)
        self.assertGreater(hi99 - lo99, hi - lo)

    def test_mean_ci_known_sigma(self):
        est, lo, hi = s.mean_confidence_interval([10] * 100, sigma=5)
        self.assertAlmostEqual(hi - est, 1.959964 * 0.5, places=5)

    def test_proportion_cis(self):
        est, lo, hi = s.proportion_confidence_interval(50, 100)
        self.assertAlmostEqual(est, 0.5)
        self.assertAlmostEqual(hi - est, 0.098, places=3)
        _, wlo, whi = s.wilson_interval(50, 100)
        self.assertLess(wlo, 0.5)
        self.assertGreater(whi, 0.5)
        # Wilson stays inside [0, 1] at the boundary, Wald collapses
        _, lo0, hi0 = s.wilson_interval(0, 20)
        self.assertGreaterEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.05)

    def test_difference_cis(self):
        diff, lo, hi = s.difference_of_means_ci([5, 6, 7, 8, 9],
                                                [1, 2, 3, 4, 5])
        self.assertAlmostEqual(diff, 4.0)
        self.assertGreater(lo, 0.0)
        pdiff, plo, phi = s.difference_of_proportions_ci(60, 100, 40, 100)
        self.assertAlmostEqual(pdiff, 0.2)
        self.assertGreater(plo, 0.0)

    def test_variance_ci(self):
        est, lo, hi = s.variance_confidence_interval(
            [2, 4, 4, 4, 5, 5, 7, 9])
        self.assertAlmostEqual(est, 32.0 / 7.0)
        self.assertLess(lo, est)
        self.assertGreater(hi, est)


class TestEffectSizes(unittest.TestCase):
    def test_cohens_d_hedges_glass(self):
        x, y = [5, 6, 7, 8, 9], [1, 2, 3, 4, 5]
        d = s.cohens_d(x, y)
        self.assertAlmostEqual(d, 4.0 / math.sqrt(2.5))
        self.assertLess(s.hedges_g(x, y), d)
        self.assertAlmostEqual(s.glass_delta(x, y), d)  # same SDs here

    def test_eta_omega(self):
        groups = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        self.assertAlmostEqual(s.eta_squared(groups), 0.9)
        self.assertLess(s.omega_squared(groups), 0.9)

    def test_cramers_phi_odds_risk(self):
        table = [[10, 20], [20, 10]]
        self.assertAlmostEqual(s.cramers_v(table), 1 / 3, places=9)
        self.assertAlmostEqual(s.phi_coefficient(table), -1 / 3, places=9)
        self.assertAlmostEqual(s.odds_ratio(table), 0.25)
        self.assertAlmostEqual(s.risk_ratio([[20, 80], [10, 90]]), 2.0)

    def test_cohens_h_and_conversions(self):
        self.assertAlmostEqual(s.cohens_h(0.5, 0.5), 0.0)
        self.assertGreater(s.cohens_h(0.8, 0.2), 0.0)
        self.assertAlmostEqual(s.d_to_r(s.r_to_d(0.3)), 0.3, places=10)
        self.assertAlmostEqual(s.r_to_d(0.0), 0.0)


class TestResamplingAndPower(unittest.TestCase):
    def test_bootstrap_ci_seeded(self):
        data = list(range(1, 51))
        est, lo, hi = s.bootstrap_ci(data, n_resamples=1000, seed=42)
        self.assertAlmostEqual(est, 25.5)
        self.assertLess(lo, 25.5)
        self.assertGreater(hi, 25.5)
        again = s.bootstrap_ci(data, n_resamples=1000, seed=42)
        self.assertEqual((est, lo, hi), again)  # reproducible

    def test_permutation_test(self):
        res = s.permutation_test([10, 11, 12, 13, 14], [1, 2, 3, 4, 5],
                                 n_permutations=2000, seed=7)
        self.assertLess(res["p_value"], 0.05)
        same = s.permutation_test([1, 2, 3, 4], [1, 2, 3, 4],
                                  n_permutations=1000, seed=7)
        self.assertGreater(same["p_value"], 0.5)

    def test_sample_sizes(self):
        self.assertEqual(s.sample_size_for_proportion(0.05), 385)
        self.assertEqual(s.sample_size_for_mean(sigma=10, margin=2), 97)

    def test_power(self):
        self.assertGreater(s.power_one_sample_t(0.5, 50),
                           s.power_one_sample_t(0.5, 10))
        self.assertAlmostEqual(s.power_one_sample_t(0.0, 30), 0.05,
                               delta=0.01)
        self.assertGreater(s.power_one_sample_t(0.8, 100), 0.99)


if __name__ == "__main__":
    unittest.main()
