"""Tests for src/ml_prep.py -- pure stdlib unittest, 40+ cases.

Run from the project root:  python3 -m unittest discover -s tests -v
or directly:                python3 tests/test_ml_prep.py
"""
import math
import os
import sys
import unittest
from collections import Counter
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import ml_prep as mp  # noqa: E402


class TinyClassifier:
    """Nearest-centroid classifier used to exercise CV / Pipeline."""

    def fit(self, X, y):
        self.centroids_ = {}
        for label in sorted(set(y)):
            rows = [r for r, t in zip(X, y) if t == label]
            self.centroids_[label] = [
                sum(r[j] for r in rows) / len(rows)
                for j in range(len(rows[0]))]
        return self

    def predict(self, X):
        out = []
        for row in X:
            best = min(self.centroids_,
                       key=lambda c: sum((a - b) ** 2 for a, b in
                                         zip(row, self.centroids_[c])))
            out.append(best)
        return out


class TestHelpers(unittest.TestCase):
    def test_is_missing(self):
        self.assertTrue(mp.is_missing(None))
        self.assertTrue(mp.is_missing(float("nan")))
        self.assertFalse(mp.is_missing(0))

    def test_quantile_median_mean(self):
        self.assertEqual(mp.median([1, 2, 3, 4]), 2.5)
        self.assertAlmostEqual(mp.quantile([0, 10], 0.25), 2.5)
        self.assertAlmostEqual(mp.mean([1, None, 3]), 2.0)

    def test_correlation(self):
        self.assertAlmostEqual(mp.correlation([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(mp.correlation([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertEqual(mp.correlation([1, 1, 1], [1, 2, 3]), 0.0)

    def test_validate_matrix_errors(self):
        with self.assertRaises(ValueError):
            mp.validate_matrix([[1, 2], [3]])
        with self.assertRaises(ValueError):
            mp.validate_matrix([[1, None]])
        with self.assertRaises(ValueError):
            mp.validate_matrix([["a"]])
        self.assertEqual(mp.validate_matrix([[1, 2], [3, 4]]), (2, 2))


class TestScalers(unittest.TestCase):
    X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]]

    def test_standard_scaler(self):
        out = mp.StandardScaler().fit_transform(self.X)
        col = [r[0] for r in out]
        self.assertAlmostEqual(mp.mean(col), 0.0, places=9)
        self.assertAlmostEqual(mp.std(col), 1.0, places=9)

    def test_standard_inverse_and_constant(self):
        scaler = mp.StandardScaler().fit([[5, 1], [5, 2], [5, 3]])
        out = scaler.transform([[5, 2]])
        self.assertEqual(out[0][0], 0.0)  # constant column, no NaN
        back = scaler.inverse_transform(scaler.transform(self.X[:3]))
        for orig, restored in zip(self.X[:3], back):
            self.assertAlmostEqual(orig[1], restored[1], places=9)

    def test_standard_partial_fit_matches_batch(self):
        inc = mp.StandardScaler().fit(self.X[:2])
        inc.partial_fit(self.X[2:])
        batch = mp.StandardScaler().fit(self.X)
        for a, b in zip(inc.mean_, batch.mean_):
            self.assertAlmostEqual(a, b, places=9)
        for a, b in zip(inc.scale_, batch.scale_):
            self.assertAlmostEqual(a, b, places=9)

    def test_minmax_scaler(self):
        out = mp.MinMaxScaler().fit_transform(self.X)
        self.assertEqual(out[0], [0.0, 0.0])
        self.assertEqual(out[-1], [1.0, 1.0])
        clipped = mp.MinMaxScaler(clip=True).fit(self.X).transform([[99, -5]])
        self.assertEqual(clipped, [[1.0, 0.0]])

    def test_minmax_feature_range(self):
        out = mp.MinMaxScaler(feature_range=(-1, 1)).fit_transform(self.X)
        self.assertEqual(out[0][0], -1.0)
        self.assertEqual(out[-1][0], 1.0)

    def test_robust_scaler_outlier_resistant(self):
        X = [[1.0], [2.0], [3.0], [4.0], [1000.0]]
        robust = mp.RobustScaler().fit(X)
        self.assertEqual(robust.center_[0], 3.0)
        self.assertLess(abs(robust.transform([[4.0]])[0][0]), 1.0)

    def test_maxabs_and_normalizer(self):
        out = mp.MaxAbsScaler().fit_transform([[-2.0], [1.0]])
        self.assertEqual(out, [[-1.0], [0.5]])
        unit = mp.Normalizer().fit_transform([[3.0, 4.0], [0.0, 0.0]])
        self.assertAlmostEqual(math.hypot(*unit[0]), 1.0)
        self.assertEqual(unit[1], [0.0, 0.0])
        l1 = mp.Normalizer(norm="l1").fit_transform([[1.0, 3.0]])
        self.assertEqual(l1, [[0.25, 0.75]])

    def test_power_transformer(self):
        X = [[0.0], [1.0], [3.0], [8.0], [15.0]]
        out = mp.PowerTransformer(lmbda=0.5).fit_transform(X)
        self.assertAlmostEqual(mp.mean([r[0] for r in out]), 0.0, places=9)
        neg = mp.PowerTransformer().fit_transform([[-5.0], [0.0], [5.0]])
        self.assertTrue(all(math.isfinite(r[0]) for r in neg))

    def test_scaler_unfitted_and_width_mismatch(self):
        with self.assertRaises(ValueError):
            mp.StandardScaler().transform([[1.0]])
        scaler = mp.StandardScaler().fit([[1.0, 2.0]])
        with self.assertRaises(ValueError):
            scaler.transform([[1.0]])


class TestEncoders(unittest.TestCase):
    X = [["red", "S"], ["blue", "M"], ["red", "L"], ["green", "M"]]

    def test_onehot(self):
        enc = mp.OneHotEncoder().fit(self.X)
        out = enc.transform([["red", "S"]])
        self.assertEqual(len(out[0]), 3 + 3)
        self.assertEqual(sum(out[0]), 2.0)
        self.assertEqual(enc.get_feature_names_out()[0], "x0_blue")

    def test_onehot_drop_first_and_unknown(self):
        enc = mp.OneHotEncoder(drop="first",
                                handle_unknown="ignore").fit(self.X)
        out = enc.transform([["purple", "L"]])  # L is the dropped level
        self.assertEqual(len(out[0]), 4)
        self.assertEqual(sum(out[0]), 0.0)
        with self.assertRaises(ValueError):
            mp.OneHotEncoder().fit(self.X).transform([["purple", "S"]])

    def test_onehot_min_frequency(self):
        X = [["a"], ["a"], ["a"], ["b"], ["c"]]
        enc = mp.OneHotEncoder(min_frequency=2).fit(X)
        self.assertIn("x0_<infrequent>", enc.get_feature_names_out())
        out = enc.transform([["b"], ["a"]])
        self.assertEqual(out[0], [0.0, 1.0])
        self.assertEqual(out[1], [1.0, 0.0])

    def test_ordinal_explicit_order(self):
        enc = mp.OrdinalEncoder(categories=[["low", "med", "high"]])
        out = enc.fit_transform([["high"], ["low"], ["med"]])
        self.assertEqual(out, [[2.0], [0.0], [1.0]])
        self.assertEqual(enc.inverse_transform(out),
                         [["high"], ["low"], ["med"]])

    def test_ordinal_unknown_value(self):
        enc = mp.OrdinalEncoder(handle_unknown="use_encoded_value",
                                unknown_value=-1).fit([["a"], ["b"]])
        self.assertEqual(enc.transform([["zzz"]]), [[-1.0]])

    def test_label_encoder(self):
        enc = mp.LabelEncoder().fit(["cat", "dog", "cat", "bird"])
        self.assertEqual(enc.classes_, ["bird", "cat", "dog"])
        self.assertEqual(enc.transform(["dog", "bird"]), [2, 0])
        self.assertEqual(enc.inverse_transform([1]), ["cat"])

    def test_target_encoder_smoothing(self):
        X = [["a"], ["a"], ["a"], ["b"]]
        y = [1, 1, 1, 0]
        enc = mp.TargetEncoder(smoothing=0).fit(X, y)
        self.assertEqual(enc.transform([["a"], ["b"], ["new"]]),
                         [[1.0], [0.0], [0.75]])
        smoothed = mp.TargetEncoder(smoothing=10).fit(X, y)
        val = smoothed.transform([["b"]])[0][0]
        self.assertTrue(0.0 < val < 0.75)  # shrunk toward global mean

    def test_frequency_and_binary(self):
        freq = mp.FrequencyEncoder().fit_transform(
            [["a"], ["a"], ["b"], ["a"]])
        self.assertEqual(freq, [[0.75], [0.75], [0.25], [0.75]])
        binary = mp.BinaryEncoder().fit([["a"], ["b"], ["c"], ["d"]])
        out = binary.transform([["a"], ["d"], ["unknown"]])
        self.assertEqual(out[0], [0.0, 0.0, 1.0])   # code 1
        self.assertEqual(out[1], [1.0, 0.0, 0.0])   # code 4
        self.assertEqual(out[2], [0.0, 0.0, 0.0])   # unknown


class TestImputationAndOutliers(unittest.TestCase):
    def test_simple_imputer_strategies(self):
        X = [[1.0, "a"], [None, "b"], [3.0, None], [100.0, "a"]]
        mean_out = mp.SimpleImputer(strategy="mean").fit_transform(
            [[r[0]] for r in X])
        self.assertAlmostEqual(mean_out[1][0], 104.0 / 3.0)
        median_out = mp.SimpleImputer(strategy="median").fit_transform(
            [[r[0]] for r in X])
        self.assertEqual(median_out[1][0], 3.0)
        mode_out = mp.SimpleImputer(
            strategy="most_frequent").fit_transform(X)
        self.assertEqual(mode_out[2][1], "a")
        const = mp.SimpleImputer(strategy="constant",
                                 fill_value=-1).fit_transform([[None]])
        self.assertEqual(const, [[-1]])

    def test_imputer_indicator(self):
        out = mp.SimpleImputer(add_indicator=True).fit_transform(
            [[1.0], [None], [3.0]])
        self.assertEqual(out[1], [2.0, 1.0])
        self.assertEqual(out[0], [1.0, 0.0])

    def test_knn_imputer(self):
        X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [2.1, None]]
        out = mp.KNNImputer(n_neighbors=1).fit(X).transform(X)
        self.assertEqual(out[3][1], 20.0)  # nearest row is [2, 20]
        weighted = mp.KNNImputer(n_neighbors=2, weights="distance")
        out2 = weighted.fit(X).transform([[2.0, None]])
        self.assertTrue(10.0 < out2[0][1] < 30.0)

    def test_outlier_clipper_iqr(self):
        X = [[float(i)] for i in range(1, 11)] + [[1000.0]]
        clipper = mp.OutlierClipper(method="iqr").fit(X)
        out = clipper.transform(X)
        self.assertLess(out[-1][0], 100.0)
        mask = clipper.outlier_mask(X)
        self.assertTrue(mask[-1][0])
        self.assertFalse(mask[0][0])

    def test_outlier_zscore_and_winsorizer(self):
        X = [[float(i)] for i in range(100)]
        z = mp.OutlierClipper(method="zscore", factor=1).fit(X)
        self.assertLess(z.upper_bound_[0], 99.0)
        win = mp.Winsorizer(limits=(0.05, 0.05)).fit_transform(X)
        self.assertAlmostEqual(win[0][0], 4.95)
        self.assertAlmostEqual(win[-1][0], 94.05)


class TestFeatureEngineering(unittest.TestCase):
    def test_polynomial_degree2(self):
        poly = mp.PolynomialFeatures(degree=2).fit([[2.0, 3.0]])
        self.assertEqual(poly.get_feature_names_out(),
                         ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"])
        self.assertEqual(poly.transform([[2.0, 3.0]]),
                         [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]])

    def test_polynomial_interaction_only(self):
        poly = mp.PolynomialFeatures(degree=3, include_bias=False,
                                     interaction_only=True)
        out = poly.fit_transform([[2.0, 3.0, 5.0]])
        self.assertEqual(out, [[2.0, 3.0, 5.0, 6.0, 10.0, 15.0, 30.0]])

    def test_interaction_features(self):
        out = mp.InteractionFeatures().fit_transform([[2.0, 3.0, 4.0]])
        self.assertEqual(out, [[2.0, 3.0, 4.0, 6.0, 8.0, 12.0]])

    def test_date_parts(self):
        X = [[date(2026, 12, 18), 7], ["2026-01-01", 8]]  # Fri, Thu
        extractor = mp.DatePartsExtractor(
            columns=[0],
            parts=("year", "month", "day", "dayofweek", "quarter",
                   "is_weekend"))
        out = extractor.fit_transform(X)
        self.assertEqual(out[0], [7, 2026.0, 12.0, 18.0, 4.0, 4.0, 0.0])
        self.assertEqual(out[1][5], 1.0)  # Q1
        weekend = mp.DatePartsExtractor(
            parts=("is_weekend", "month_sin")).fit_transform(
            [["2026-12-19"]])  # Saturday
        self.assertEqual(weekend[0][0], 1.0)

    def test_kbins_quantile_and_uniform(self):
        X = [[float(i)] for i in range(100)]
        bins = mp.KBinsDiscretizer(n_bins=4, strategy="quantile")
        out = bins.fit_transform(X)
        counts = Counter(r[0] for r in out)
        self.assertEqual(sorted(counts.values()), [25, 25, 25, 25])
        uniform = mp.KBinsDiscretizer(n_bins=2, strategy="uniform",
                                      encode="onehot")
        self.assertEqual(uniform.fit_transform([[0.0], [10.0]]),
                         [[1.0, 0.0], [0.0, 1.0]])
        # Out-of-range values clip into edge bins.
        self.assertEqual(bins.transform([[10_000.0]]), [[3.0]])

    def test_kbins_kmeans(self):
        X = [[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]]
        out = mp.KBinsDiscretizer(n_bins=2, strategy="kmeans") \
            .fit_transform(X)
        self.assertEqual([r[0] for r in out],
                         [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])

    def test_log_and_ratio(self):
        out = mp.LogTransformer(offset=1.0).fit_transform([[0.0], [math.e - 1]])
        self.assertAlmostEqual(out[0][0], 0.0)
        self.assertAlmostEqual(out[1][0], 1.0)
        auto = mp.LogTransformer().fit_transform([[-5.0], [0.0]])
        self.assertTrue(all(math.isfinite(r[0]) for r in auto))
        ratio = mp.RatioFeatures(pairs=[(0, 1)]).fit_transform(
            [[10.0, 4.0], [1.0, 0.0]])
        self.assertEqual(ratio, [[10.0, 4.0, 2.5], [1.0, 0.0, 0.0]])


class TestSplitting(unittest.TestCase):
    def test_train_test_split_sizes_and_disjoint(self):
        X = [[i] for i in range(100)]
        y = [i % 2 for i in range(100)]
        Xtr, Xte, ytr, yte = mp.train_test_split(
            X, y, test_size=0.2, random_state=42)
        self.assertEqual((len(Xtr), len(Xte)), (80, 20))
        self.assertEqual(len(ytr), 80)
        seen = {r[0] for r in Xtr} & {r[0] for r in Xte}
        self.assertEqual(seen, set())

    def test_train_test_split_reproducible_and_unshuffled(self):
        X = [[i] for i in range(20)]
        a = mp.train_test_split(X, test_size=5, random_state=7)
        b = mp.train_test_split(X, test_size=5, random_state=7)
        self.assertEqual(a, b)
        train, test = mp.train_test_split(X, test_size=5, shuffle=False)
        self.assertEqual(test, [[15], [16], [17], [18], [19]])

    def test_stratified_split_preserves_ratio(self):
        X = [[i] for i in range(100)]
        y = [0] * 90 + [1] * 10
        _, _, _, yte = mp.train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=1)
        self.assertEqual(Counter(yte), Counter({0: 18, 1: 2}))

    def test_kfold_coverage(self):
        folds = list(mp.KFold(5).split([[i] for i in range(23)]))
        tested = sorted(i for _, test in folds for i in test)
        self.assertEqual(tested, list(range(23)))
        for train, test in folds:
            self.assertEqual(set(train) & set(test), set())

    def test_stratified_kfold_balance(self):
        y = [0] * 30 + [1] * 10
        X = [[i] for i in range(40)]
        for _, test in mp.StratifiedKFold(5, shuffle=True,
                                          random_state=3).split(X, y):
            self.assertEqual(Counter(y[i] for i in test),
                             Counter({0: 6, 1: 2}))
        with self.assertRaises(ValueError):
            list(mp.StratifiedKFold(11).split(X, y))

    def test_group_kfold_no_leakage(self):
        groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4
        X = [[i] for i in range(16)]
        for train, test in mp.GroupKFold(4).split(X, groups=groups):
            self.assertEqual({groups[i] for i in train}
                             & {groups[i] for i in test}, set())

    def test_time_series_split_order_and_gap(self):
        folds = list(mp.TimeSeriesSplit(3, gap=2).split(
            [[i] for i in range(40)]))
        self.assertEqual(len(folds), 3)
        for train, test in folds:
            self.assertLess(max(train) + 2, min(test))
        self.assertLess(len(folds[0][0]), len(folds[-1][0]))

    def test_shuffle_and_leave_one_out(self):
        folds = list(mp.ShuffleSplit(4, test_size=0.25,
                                     random_state=0).split(
            [[i] for i in range(20)]))
        self.assertTrue(all(len(t) == 5 for _, t in folds))
        loo = list(mp.LeaveOneOut().split([[i] for i in range(5)]))
        self.assertEqual(len(loo), 5)
        self.assertTrue(all(len(t) == 1 for _, t in loo))

    def test_cross_val_score(self):
        X = [[0.0], [0.1], [0.2], [0.3], [10.0], [10.1], [10.2], [10.3]]
        y = [0, 0, 0, 0, 1, 1, 1, 1]
        scores = mp.cross_val_score(TinyClassifier(), X, y,
                                    cv=mp.StratifiedKFold(4))
        self.assertEqual(scores, [1.0, 1.0, 1.0, 1.0])
        result = mp.cross_validate(TinyClassifier(), X, y, cv=mp.StratifiedKFold(2),
                                   scoring="accuracy")
        self.assertEqual(result["mean_test_score"], 1.0)
        self.assertEqual(result["n_splits"], 2)


class TestComposition(unittest.TestCase):
    def test_pipeline_transform_chain(self):
        pipe = mp.Pipeline([("impute", mp.SimpleImputer()),
                            ("scale", mp.StandardScaler())])
        out = pipe.fit_transform([[1.0], [None], [3.0]])
        self.assertAlmostEqual(mp.mean([r[0] for r in out]), 0.0, places=9)
        self.assertIs(pipe.named_steps["scale"], pipe[1])
        self.assertEqual(len(pipe[:1].steps), 1)

    def test_pipeline_with_estimator(self):
        X = [[0.0], [0.2], [10.0], [10.2]]
        y = [0, 0, 1, 1]
        pipe = mp.make_pipeline(mp.StandardScaler(), TinyClassifier())
        pipe.fit(X, y)
        self.assertEqual(pipe.predict([[0.1], [9.9]]), [0, 1])
        self.assertEqual(pipe.score(X, y), 1.0)
        with self.assertRaises(ValueError):
            pipe.transform(X)

    def test_column_transformer_mixed_types(self):
        X = [[1.0, "red"], [2.0, "blue"], [3.0, "red"]]
        ct = mp.ColumnTransformer([
            ("num", mp.StandardScaler(), [0]),
            ("cat", mp.OneHotEncoder(), [1]),
        ])
        out = ct.fit_transform(X)
        self.assertEqual(len(out[0]), 1 + 2)
        self.assertEqual(len(ct.get_feature_names_out()), 3)
        self.assertTrue(ct.get_feature_names_out()[0].startswith("num__"))

    def test_column_transformer_dict_rows_remainder(self):
        X = [{"age": 30, "city": "a", "extra": 9},
             {"age": 40, "city": "b", "extra": 8}]
        ct = mp.ColumnTransformer(
            [("city", mp.OneHotEncoder(), ["city"])],
            remainder="passthrough")
        out = ct.fit_transform(X)
        self.assertEqual(len(out[0]), 2 + 2)
        self.assertIn(9, out[0])

    def test_feature_union_weights(self):
        union = mp.FeatureUnion([
            ("raw", mp.Normalizer()),
            ("poly", mp.PolynomialFeatures(degree=2, include_bias=False)),
        ], transformer_weights={"raw": 2.0})
        out = union.fit_transform([[3.0, 4.0]])
        self.assertEqual(len(out[0]), 2 + 5)  # raw 2 + poly terms 5
        self.assertAlmostEqual(out[0][0], 2.0 * 0.6)


class TestSelection(unittest.TestCase):
    def test_variance_threshold(self):
        X = [[1.0, 5.0, 2.0], [1.0, 6.0, 2.0], [1.0, 7.0, 9.0]]
        sel = mp.VarianceThreshold().fit(X)
        self.assertEqual(sel.get_support(), [False, True, True])
        self.assertEqual(len(sel.transform(X)[0]), 2)

    def test_correlation_selector_pairwise(self):
        X = [[float(i), 2.0 * i, float(i % 3)] for i in range(30)]
        sel = mp.CorrelationSelector(threshold=0.95).fit(X)
        self.assertEqual(sel.get_support(), [True, False, True])

    def test_correlation_selector_target(self):
        y = [float(i) for i in range(20)]
        X = [[float(i), float(i % 2)] for i in range(20)]
        sel = mp.CorrelationSelector(mode="target", k=1).fit(X, y)
        self.assertEqual(sel.get_support(), [True, False])

    def test_mutual_information(self):
        xs = [i % 2 for i in range(100)]
        dependent = list(xs)  # perfectly dependent
        independent = [0] * 50 + [1] * 50
        self.assertGreater(mp.mutual_information(xs, dependent), 0.5)
        self.assertLess(mp.mutual_information(dependent, independent),
                        0.05)

    def test_mutual_info_selector_and_select_k_best(self):
        y = [i % 2 for i in range(60)]
        X = [[float(i % 2), float(i % 7), 1.0] for i in range(60)]
        sel = mp.MutualInfoSelector(k=1).fit(X, y)
        self.assertEqual(sel.get_support(), [True, False, False])
        best = mp.SelectKBest("f_classif", k=1).fit(X, y)
        self.assertEqual(best.get_support(), [True, False, False])
        chi = mp.SelectKBest("chi2", k=2).fit(
            [[abs(v) for v in row] for row in X], y)
        self.assertEqual(sum(chi.get_support()), 2)
        reg = mp.SelectKBest("f_regression", k=1).fit(
            [[float(i), 1.0] for i in range(20)],
            [2.0 * i for i in range(20)])
        self.assertEqual(reg.get_support(), [True, False])


class TestImbalance(unittest.TestCase):
    X = [[float(i)] for i in range(100)]
    y = [0] * 90 + [1] * 10

    def test_random_over_sampler(self):
        X_new, y_new = mp.RandomOverSampler(random_state=0) \
            .fit_resample(self.X, self.y)
        self.assertEqual(Counter(y_new), Counter({0: 90, 1: 90}))
        self.assertEqual(X_new[:100], self.X)  # originals first

    def test_random_under_sampler(self):
        _, y_new = mp.RandomUnderSampler(random_state=0) \
            .fit_resample(self.X, self.y)
        self.assertEqual(Counter(y_new), Counter({0: 10, 1: 10}))

    def test_sampling_strategy_dict_and_ratio(self):
        _, y_new = mp.RandomOverSampler(
            sampling_strategy={1: 50}, random_state=0) \
            .fit_resample(self.X, self.y)
        self.assertEqual(Counter(y_new), Counter({0: 90, 1: 50}))
        _, y_ratio = mp.RandomOverSampler(
            sampling_strategy=0.5, random_state=0) \
            .fit_resample(self.X, self.y)
        self.assertEqual(Counter(y_ratio), Counter({0: 90, 1: 45}))

    def test_smote_balances_and_interpolates(self):
        X = [[float(i), float(i)] for i in range(20)] + \
            [[100.0 + i, 100.0] for i in range(5)]
        y = [0] * 20 + [1] * 5
        X_new, y_new = mp.SMOTE(k_neighbors=2, random_state=0) \
            .fit_resample(X, y)
        self.assertEqual(Counter(y_new), Counter({0: 20, 1: 20}))
        synthetic = X_new[25:]
        self.assertEqual(len(synthetic), 15)
        for row in synthetic:  # inside the minority bounding box
            self.assertTrue(100.0 <= row[0] <= 104.0)
            self.assertEqual(row[1], 100.0)

    def test_smote_singleton_class_raises(self):
        with self.assertRaises(ValueError):
            mp.SMOTE(random_state=0).fit_resample(
                [[0.0], [1.0], [9.0]], [0, 0, 1])

    def test_tomek_links(self):
        X = [[0.0], [0.1], [0.2], [5.0], [5.1], [5.2], [2.6]]
        y = [0, 0, 0, 1, 1, 1, 0]
        # 2.6's nearest is 5.0? distance 2.4 vs 0.2 distance 2.4 -- use
        # a clearer boundary pair instead:
        X = [[0.0], [0.1], [10.0], [10.1], [5.0], [5.05]]
        y = [0, 0, 1, 1, 0, 1]
        X_new, y_new = mp.TomekLinks(remove="both").fit_resample(X, y)
        self.assertEqual(len(X_new), 4)
        self.assertEqual(Counter(y_new), Counter({0: 2, 1: 2}))

    def test_class_weights(self):
        weights = mp.compute_class_weight([0] * 90 + [1] * 10)
        self.assertAlmostEqual(weights[0], 100 / 180)
        self.assertAlmostEqual(weights[1], 5.0)
        sample = mp.compute_sample_weight([0, 1, 1])
        self.assertEqual(len(sample), 3)
        self.assertGreater(sample[0], sample[1])


class TestEndToEnd(unittest.TestCase):
    def test_full_prep_pipeline_cv(self):
        # Mixed types + missing + imbalance, prepared leak-free in CV.
        rows, labels = [], []
        for i in range(60):
            label = 1 if i % 3 == 0 else 0
            rows.append([None if i % 7 == 0 else float(i % 10)
                         + (5.0 if label else 0.0),
                         "even" if i % 2 == 0 else "odd"])
            labels.append(label)
        prep = mp.ColumnTransformer([
            ("num", mp.Pipeline([("imp", mp.SimpleImputer()),
                                 ("clip", mp.OutlierClipper()),
                                 ("sc", mp.StandardScaler())]), [0]),
            ("cat", mp.OneHotEncoder(handle_unknown="ignore"), [1]),
        ])
        model = mp.Pipeline([("prep", prep), ("clf", TinyClassifier())])
        scores = mp.cross_val_score(
            model, rows, labels, cv=mp.StratifiedKFold(3, shuffle=True,
                                                       random_state=0))
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))

    def test_input_not_mutated(self):
        X = [[1.0, None], [3.0, 4.0]]
        snapshot = [list(r) for r in X]
        mp.SimpleImputer().fit_transform(X)
        mp.StandardScaler().fit_transform([[1.0], [2.0]])
        self.assertEqual(X, snapshot)


if __name__ == "__main__":
    unittest.main(verbosity=2)
