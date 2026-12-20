import io
import json
import math
import os
import sys
import unittest
from datetime import date, datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from df_core import (  # noqa: E402
    DataFrame, Series, concat, coerce_value, infer_dtype, is_missing,
    merge, read_csv, read_json,
)


def sample():
    return DataFrame({
        "city": ["cairo", "giza", "cairo", "giza", "cairo", "luxor"],
        "sales": [10, 20, 30, None, 50, 5],
        "qty": [1, 2, 3, 4, 5, 1],
    })


class TestCoercion(unittest.TestCase):
    def test_missing_tokens(self):
        for v in [None, "", "NA", "null", " None ", float("nan")]:
            self.assertTrue(is_missing(v), v)
        self.assertFalse(is_missing(0))
        self.assertFalse(is_missing("x"))

    def test_coerce_int_float_bool(self):
        self.assertEqual(coerce_value("42"), 42)
        self.assertEqual(coerce_value("-3"), -3)
        self.assertEqual(coerce_value("2.5"), 2.5)
        self.assertEqual(coerce_value("1e3"), 1000.0)
        self.assertIs(coerce_value("true"), True)
        self.assertIs(coerce_value("False"), False)
        self.assertIsNone(coerce_value("n/a"))

    def test_coerce_date_and_string(self):
        self.assertEqual(coerce_value("2024-01-15"), date(2024, 1, 15))
        self.assertEqual(coerce_value("2024-01-15 10:30:00"),
                         datetime(2024, 1, 15, 10, 30))
        self.assertEqual(coerce_value(" hello "), "hello")
        self.assertEqual(coerce_value("007"), 7)

    def test_coerce_typed(self):
        self.assertEqual(coerce_value("3.9", "int"), 3)
        self.assertEqual(coerce_value(3, "float"), 3.0)
        self.assertIs(coerce_value("yes", "bool"), True)
        self.assertIs(coerce_value("no", "bool"), False)
        self.assertEqual(coerce_value(12, "str"), "12")
        with self.assertRaises(ValueError):
            coerce_value("maybe", "bool")

    def test_infer_dtype(self):
        self.assertEqual(infer_dtype([1, 2, None]), "int")
        self.assertEqual(infer_dtype([1, 2.5]), "float")
        self.assertEqual(infer_dtype(["a", "b"]), "string")
        self.assertEqual(infer_dtype([True, False]), "bool")
        self.assertEqual(infer_dtype([None, None]), "empty")
        self.assertEqual(infer_dtype([1, "a"]), "mixed")
        self.assertEqual(infer_dtype([date(2024, 1, 1),
                                      datetime(2024, 1, 2)]), "datetime")


class TestSeries(unittest.TestCase):
    def test_basics(self):
        s = Series([1, 2, 3], name="x")
        self.assertEqual(len(s), 3)
        self.assertEqual(s.dtype, "int")
        self.assertEqual(s.to_list(), [1, 2, 3])
        self.assertEqual(s[0], 1)
        self.assertEqual(s[-1], 3)
        self.assertEqual(s[1:].to_list(), [2, 3])
        self.assertEqual(s.head(2).to_list(), [1, 2])
        self.assertEqual(s.tail(1).to_list(), [3])

    def test_arithmetic_scalar_and_series(self):
        s = Series([1, 2, None, 4])
        self.assertEqual((s + 10).to_list(), [11, 12, None, 14])
        self.assertEqual((s * 2).to_list(), [2, 4, None, 8])
        self.assertEqual((s - Series([1, 1, 1, 1])).to_list(), [0, 1, None, 3])
        self.assertEqual((10 - Series([1, 2])).to_list(), [9, 8])
        self.assertEqual((Series([10, 0]) / Series([2, 0])).to_list(), [5.0, None])

    def test_comparison_and_mask(self):
        s = Series([1, 5, 3, None])
        self.assertEqual((s > 2).to_list(), [False, True, True, False])
        self.assertEqual(s[s > 2].to_list(), [5, 3])
        self.assertEqual((s == 5).to_list(), [False, True, False, False])
        mask = (s >= 3) & (s <= 5)
        self.assertEqual(mask.to_list(), [False, True, True, False])
        self.assertEqual((~(s > 2)).to_list(), [True, False, False, True])

    def test_statistics(self):
        s = Series([1, 2, 3, 4, None])
        self.assertEqual(s.sum(), 10)
        self.assertEqual(s.mean(), 2.5)
        self.assertEqual(s.median(), 2.5)
        self.assertEqual(s.min(), 1)
        self.assertEqual(s.max(), 4)
        self.assertEqual(s.count(), 4)
        self.assertEqual(s.null_count(), 1)
        self.assertAlmostEqual(s.std(), math.sqrt(1.25))
        self.assertEqual(s.quantile(0.5), 2.5)
        self.assertEqual(s.quantile(0), 1)
        self.assertEqual(s.quantile(1), 4)

    def test_describe_and_value_counts(self):
        s = Series(["a", "b", "a", "a", "b", None])
        self.assertEqual(dict(s.value_counts()), {"a": 3, "b": 2})
        self.assertAlmostEqual(s.value_counts(normalize=True)["a"], 0.6)
        self.assertEqual(s.unique(), ["a", "b"])
        self.assertEqual(s.nunique(), 2)
        d = Series([1, 2, 3]).describe()
        self.assertEqual(d["count"], 3)
        self.assertEqual(d["50%"], 2)

    def test_missing_handling(self):
        s = Series([1, None, 3, None, 5])
        self.assertEqual(s.fillna(0).to_list(), [1, 0, 3, 0, 5])
        self.assertEqual(s.fillna(method="ffill").to_list(), [1, 1, 3, 3, 5])
        self.assertEqual(s.fillna(method="bfill").to_list(), [1, 3, 3, 5, 5])
        self.assertEqual(s.fillna(method="mean").to_list(), [1, 3, 3, 3, 5])
        self.assertEqual(s.dropna().to_list(), [1, 3, 5])
        self.assertEqual(s.isna().to_list(), [False, True, False, True, False])

    def test_apply_map_astype(self):
        s = Series(["1", "2", None])
        self.assertEqual(s.astype("int").to_list(), [1, 2, None])
        self.assertEqual(s.coerce().to_list(), [1, 2, None])
        self.assertEqual(Series([1, 2]).apply(lambda v: v * v).to_list(), [1, 4])
        self.assertEqual(Series(["a", "b"]).map({"a": 1}).to_list(), [1, None])

    def test_sort_and_argsort(self):
        s = Series([3, None, 1, 2])
        self.assertEqual(s.sort_values().to_list(), [1, 2, 3, None])
        self.assertEqual(s.sort_values(ascending=False).to_list(), [3, 2, 1, None])
        self.assertEqual(Series([30, 10, 20]).argsort(), [1, 2, 0])

    def test_rank_methods(self):
        s = Series([10, 20, 20, 40, None])
        self.assertEqual(s.rank("average").to_list(), [1.0, 2.5, 2.5, 4.0, None])
        self.assertEqual(s.rank("min").to_list(), [1, 2, 2, 4, None])
        self.assertEqual(s.rank("max").to_list(), [1, 3, 3, 4, None])
        self.assertEqual(s.rank("dense").to_list(), [1, 2, 2, 3, None])
        self.assertEqual(s.rank("first").to_list(), [1, 2, 3, 4, None])
        self.assertEqual(Series([10, 30, 20]).rank(ascending=False).to_list(),
                         [3.0, 1.0, 2.0])

    def test_shift_lag_lead_diff(self):
        s = Series([10, 20, 30, 40])
        self.assertEqual(s.shift(1).to_list(), [None, 10, 20, 30])
        self.assertEqual(s.lag(2).to_list(), [None, None, 10, 20])
        self.assertEqual(s.lead(1).to_list(), [20, 30, 40, None])
        self.assertEqual(s.diff().to_list(), [None, 10, 10, 10])
        self.assertEqual(s.pct_change().to_list(), [None, 1.0, 0.5, 1 / 3])

    def test_cumulative(self):
        s = Series([1, None, 3, 4])
        self.assertEqual(s.cumsum().to_list(), [1, 1, 4, 8])
        self.assertEqual(Series([2, 3, 4]).cumprod().to_list(), [2, 6, 24])
        self.assertEqual(Series([3, 1, 4, 2]).cummax().to_list(), [3, 3, 4, 4])
        self.assertEqual(Series([3, 1, 4, 2]).cummin().to_list(), [3, 1, 1, 1])

    def test_rolling(self):
        s = Series([1, 2, 3, 4, 5])
        self.assertEqual(s.rolling(3).mean().to_list(), [None, None, 2.0, 3.0, 4.0])
        self.assertEqual(s.rolling(2).sum().to_list(), [None, 3, 5, 7, 9])
        self.assertEqual(s.rolling(3, min_periods=1).max().to_list(),
                         [1, 2, 3, 4, 5])
        self.assertEqual(s.rolling(2).count().to_list(), [1, 2, 2, 2, 2])
        self.assertEqual(s.expanding().sum().to_list(), [1, 3, 6, 10, 15])
        rolled = s.rolling(2).apply(lambda vals: vals[-1] - vals[0])
        self.assertEqual(rolled.to_list(), [None, 1, 1, 1, 1])

    def test_clip_round_isin_between(self):
        s = Series([-5, 0, 5, 15])
        self.assertEqual(s.clip(0, 10).to_list(), [0, 0, 5, 10])
        self.assertEqual(Series([1.234, 2.567]).round(1).to_list(), [1.2, 2.6])
        self.assertEqual(s.isin([0, 5]).to_list(), [False, True, True, False])
        self.assertEqual(s.between(0, 5).to_list(), [False, True, True, False])
        self.assertEqual(Series(["alpha", "beta"]).str_contains("ph").to_list(),
                         [True, False])


class TestDataFrameBuild(unittest.TestCase):
    def test_from_dict(self):
        df = sample()
        self.assertEqual(df.shape, (6, 3))
        self.assertEqual(df.columns, ["city", "sales", "qty"])
        self.assertEqual(df.dtypes["sales"], "int")
        self.assertEqual(df.dtypes["city"], "string")

    def test_from_records(self):
        df = DataFrame([{"a": 1, "b": 2}, {"a": 3}])
        self.assertEqual(df.columns, ["a", "b"])
        self.assertEqual(df["b"].to_list(), [2, None])

    def test_from_rows(self):
        df = DataFrame([[1, "x"], [2, "y"]], columns=["n", "s"])
        self.assertEqual(df["s"].to_list(), ["x", "y"])
        auto = DataFrame([[1, 2], [3, 4]])
        self.assertEqual(auto.columns, ["col_0", "col_1"])

    def test_unequal_lengths_rejected(self):
        with self.assertRaises(ValueError):
            DataFrame({"a": [1, 2], "b": [1]})

    def test_getitem_setitem(self):
        df = sample()
        self.assertIsInstance(df["sales"], Series)
        sub = df[["city", "qty"]]
        self.assertEqual(sub.columns, ["city", "qty"])
        df["double"] = df["qty"] * 2
        self.assertEqual(df["double"].to_list(), [2, 4, 6, 8, 10, 2])
        df["fixed"] = 7
        self.assertEqual(df["fixed"].to_list(), [7] * 6)
        with self.assertRaises(KeyError):
            df["nope"]
        with self.assertRaises(ValueError):
            df["bad"] = [1, 2]

    def test_head_tail_iloc_row(self):
        df = sample()
        self.assertEqual(len(df.head(2)), 2)
        self.assertEqual(df.tail(1)["city"].to_list(), ["luxor"])
        self.assertEqual(df.iloc([0, 2])["sales"].to_list(), [10, 30])
        self.assertEqual(dict(df.row(-1))["city"], "luxor")
        self.assertEqual(df[1:3]["qty"].to_list(), [2, 3])

    def test_select_drop_rename_assign(self):
        df = sample()
        self.assertEqual(df.select("city").columns, ["city"])
        self.assertEqual(df.drop(columns=["qty"]).columns, ["city", "sales"])
        self.assertEqual(len(df.drop(rows=[0, 1])), 4)
        self.assertEqual(df.rename({"sales": "revenue"}).columns[1], "revenue")
        assigned = df.assign(total=lambda f: f["qty"] * 10)
        self.assertEqual(assigned["total"].to_list()[:2], [10, 20])

    def test_to_records_dict_values(self):
        df = DataFrame({"a": [1, 2], "b": ["x", "y"]})
        self.assertEqual(df.to_records(), [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}])
        self.assertEqual(df.to_dict()["a"], [1, 2])
        self.assertEqual(df.values(), [[1, "x"], [2, "y"]])
        self.assertTrue(df.equals(DataFrame({"a": [1, 2], "b": ["x", "y"]})))

    def test_astype_and_coerce_types(self):
        df = DataFrame({"n": ["1", "2"], "d": ["2024-01-01", "2024-01-02"]})
        typed = df.coerce_types()
        self.assertEqual(typed["n"].to_list(), [1, 2])
        self.assertEqual(typed["d"].to_list(), [date(2024, 1, 1), date(2024, 1, 2)])
        self.assertEqual(df.astype({"n": "float"})["n"].to_list(), [1.0, 2.0])


class TestFilterSort(unittest.TestCase):
    def test_boolean_mask_filter(self):
        df = sample()
        out = df[df["qty"] >= 3]
        self.assertEqual(out["qty"].to_list(), [3, 4, 5])
        out2 = df.filter((df["city"] == "cairo") & (df["sales"] > 15))
        self.assertEqual(out2["sales"].to_list(), [30, 50])

    def test_where_operators(self):
        df = sample()
        self.assertEqual(len(df.where("city", "==", "cairo")), 3)
        self.assertEqual(len(df.where("sales", ">", 25)), 2)
        self.assertEqual(len(df.where("city", "in", ["giza", "luxor"])), 3)
        self.assertEqual(len(df.where("sales", "isna", None)), 1)
        self.assertEqual(len(df.where("sales", "notna", None)), 5)
        with self.assertRaises(ValueError):
            df.where("city", "~=", "x")

    def test_query(self):
        df = sample().query(lambda r: r["qty"] % 2 == 1)
        self.assertEqual(df["qty"].to_list(), [1, 3, 5, 1])

    def test_sort_single_and_multi(self):
        df = sample()
        asc = df.sort_values("sales")
        self.assertEqual(asc["sales"].to_list(), [5, 10, 20, 30, 50, None])
        desc = df.sort_values("sales", ascending=False)
        self.assertEqual(desc["sales"].to_list(), [50, 30, 20, 10, 5, None])
        multi = df.sort_values(["city", "qty"], ascending=[True, False])
        self.assertEqual(multi["city"].to_list()[:3], ["cairo"] * 3)
        self.assertEqual(multi["qty"].to_list()[:3], [5, 3, 1])

    def test_missing_data_frame(self):
        df = sample()
        self.assertEqual(df.null_counts()["sales"], 1)
        self.assertEqual(len(df.dropna()), 5)
        self.assertEqual(len(df.dropna(how="all")), 6)
        self.assertEqual(df.fillna({"sales": 0})["sales"].to_list(),
                         [10, 20, 30, 0, 50, 5])
        self.assertEqual(df.fillna(method="ffill")["sales"].to_list(),
                         [10, 20, 30, 30, 50, 5])

    def test_duplicates(self):
        df = DataFrame({"a": [1, 1, 2, 1], "b": ["x", "x", "y", "z"]})
        self.assertEqual(df.duplicated(), [False, True, False, False])
        self.assertEqual(len(df.drop_duplicates()), 3)
        self.assertEqual(len(df.drop_duplicates(subset=["a"])), 2)
        self.assertEqual(df.drop_duplicates(subset=["a"], keep="last")["b"].to_list(),
                         ["y", "z"])

    def test_sample_and_shuffle_deterministic(self):
        df = sample()
        self.assertEqual(len(df.sample(n=2, seed=7)), 2)
        a = df.shuffle(seed=3)["qty"].to_list()
        b = df.shuffle(seed=3)["qty"].to_list()
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), [1, 1, 2, 3, 4, 5])


class TestGroupBy(unittest.TestCase):
    def test_groupby_sum_mean_count(self):
        df = sample()
        grouped = df.groupby("city").sum()
        rows = {r["city"]: r for r in grouped.to_records()}
        self.assertEqual(rows["cairo"]["sales"], 90)
        self.assertEqual(rows["giza"]["sales"], 20)
        self.assertEqual(rows["luxor"]["qty"], 1)
        means = {r["city"]: r for r in df.groupby("city").mean().to_records()}
        self.assertEqual(means["cairo"]["sales"], 30.0)
        sizes = {r["city"]: r["size"] for r in df.groupby("city").size().to_records()}
        self.assertEqual(sizes, {"cairo": 3, "giza": 2, "luxor": 1})

    def test_groupby_agg_multiple(self):
        out = sample().groupby("city").agg({"sales": ["sum", "max", "count"]})
        rows = {r["city"]: r for r in out.to_records()}
        self.assertEqual(rows["cairo"]["sales_sum"], 90)
        self.assertEqual(rows["cairo"]["sales_max"], 50)
        self.assertEqual(rows["giza"]["sales_count"], 1)

    def test_groupby_multi_key(self):
        df = DataFrame({"a": ["x", "x", "x", "y"], "b": [1, 1, 2, 1],
                        "v": [10, 20, 30, 40]})
        out = df.groupby(["a", "b"]).sum()
        self.assertEqual(len(out), 3)
        rows = {(r["a"], r["b"]): r["v"] for r in out.to_records()}
        self.assertEqual(rows[("x", 1)], 30)

    def test_groupby_filter_transform(self):
        df = sample()
        big = df.groupby("city").filter(lambda g: len(g) >= 3)
        self.assertEqual(set(big["city"].to_list()), {"cairo"})
        totals = df.groupby("city").transform("sales", "sum")
        self.assertEqual(totals.to_list(), [90, 20, 90, 20, 90, 5])

    def test_groupby_window_within(self):
        df = DataFrame({"g": ["a", "a", "b", "a", "b"], "v": [1, 2, 10, 3, 20]})
        self.assertEqual(df.groupby("g").cumsum_within("v").to_list(),
                         [1, 3, 10, 6, 30])
        self.assertEqual(df.groupby("g").lag_within("v").to_list(),
                         [None, 1, None, 2, 10])
        ranks = df.groupby("g").rank_within("v")
        self.assertEqual(ranks.to_list(), [1.0, 2.0, 1.0, 3.0, 2.0])
        rolled = df.groupby("g").rolling_within("v", 2, "mean")
        self.assertEqual(rolled.to_list(), [None, 1.5, None, 2.5, 15.0])

    def test_groupby_get_group_and_apply(self):
        df = sample()
        self.assertEqual(len(df.groupby("city").get_group("cairo")), 3)
        self.assertEqual(df.groupby("city").ngroups, 3)
        top = df.groupby("city").apply(lambda g: g.sort_values("qty").tail(1))
        self.assertEqual(len(top), 3)


class TestJoins(unittest.TestCase):
    def setUp(self):
        self.left = DataFrame({"id": [1, 2, 3], "a": ["x", "y", "z"]})
        self.right = DataFrame({"id": [2, 3, 4], "b": [20, 30, 40]})

    def test_inner(self):
        out = merge(self.left, self.right, on="id", how="inner")
        self.assertEqual(out["id"].to_list(), [2, 3])
        self.assertEqual(out["b"].to_list(), [20, 30])

    def test_left(self):
        out = self.left.merge(self.right, on="id", how="left")
        self.assertEqual(out["id"].to_list(), [1, 2, 3])
        self.assertEqual(out["b"].to_list(), [None, 20, 30])

    def test_right(self):
        out = merge(self.left, self.right, on="id", how="right")
        self.assertEqual(out["id"].to_list(), [2, 3, 4])
        self.assertEqual(out["a"].to_list(), ["y", "z", None])

    def test_outer(self):
        out = merge(self.left, self.right, on="id", how="outer")
        self.assertEqual(out["id"].to_list(), [1, 2, 3, 4])
        self.assertEqual(out["a"].to_list(), ["x", "y", "z", None])
        self.assertEqual(out["b"].to_list(), [None, 20, 30, 40])

    def test_cross(self):
        out = merge(DataFrame({"a": [1, 2]}), DataFrame({"b": [3, 4, 5]}),
                    how="cross")
        self.assertEqual(len(out), 6)

    def test_many_to_many_and_suffixes(self):
        left = DataFrame({"id": [1, 1], "v": ["a", "b"]})
        right = DataFrame({"id": [1, 1, 1], "v": [10, 20, 30]})
        out = merge(left, right, on="id")
        self.assertEqual(len(out), 6)
        self.assertIn("v_x", out.columns)
        self.assertIn("v_y", out.columns)

    def test_different_key_names(self):
        left = DataFrame({"lid": [1, 2], "a": ["x", "y"]})
        right = DataFrame({"rid": [2, 3], "b": [20, 30]})
        out = merge(left, right, left_on="lid", right_on="rid", how="left")
        self.assertEqual(out["b"].to_list(), [None, 20])
        self.assertEqual(out.columns, ["lid", "a", "rid", "b"])

    def test_missing_keys_never_match(self):
        left = DataFrame({"id": [None, 1], "a": ["x", "y"]})
        right = DataFrame({"id": [None, 1], "b": [9, 10]})
        inner = merge(left, right, on="id")
        self.assertEqual(inner["id"].to_list(), [1])
        outer = merge(left, right, on="id", how="outer")
        self.assertEqual(len(outer), 3)

    def test_concat_union_columns(self):
        out = concat([DataFrame({"a": [1], "b": [2]}),
                      DataFrame({"a": [3], "c": [4]})])
        self.assertEqual(out.columns, ["a", "b", "c"])
        self.assertEqual(out["b"].to_list(), [2, None])
        self.assertEqual(out["c"].to_list(), [None, 4])


class TestPivotWindow(unittest.TestCase):
    def test_pivot_sum_and_mean(self):
        df = DataFrame({"city": ["cairo", "cairo", "giza", "giza"],
                        "q": ["Q1", "Q2", "Q1", "Q1"],
                        "sales": [10, 30, 20, 40]})
        wide = df.pivot(index="city", columns="q", values="sales")
        rows = {r["city"]: r for r in wide.to_records()}
        self.assertEqual(rows["cairo"]["Q1"], 10)
        self.assertEqual(rows["cairo"]["Q2"], 30)
        self.assertEqual(rows["giza"]["Q1"], 60)
        self.assertIsNone(rows["giza"]["Q2"])
        filled = df.pivot("city", "q", "sales", aggfunc="mean", fill=0)
        rows = {r["city"]: r for r in filled.to_records()}
        self.assertEqual(rows["giza"]["Q1"], 30.0)
        self.assertEqual(rows["giza"]["Q2"], 0)

    def test_melt_round_trip_shape(self):
        df = DataFrame({"id": [1, 2], "a": [10, 20], "b": [30, 40]})
        long = df.melt(id_vars="id")
        self.assertEqual(len(long), 4)
        self.assertEqual(long.columns, ["id", "variable", "value"])

    def test_frame_window_columns(self):
        df = DataFrame({"v": [10, 30, 20, 40]})
        out = df.with_rank("v").with_lag("v").with_lead("v")
        self.assertEqual(out["v_rank"].to_list(), [1.0, 3.0, 2.0, 4.0])
        self.assertEqual(out["v_lag1"].to_list(), [None, 10, 30, 20])
        self.assertEqual(out["v_lead1"].to_list(), [30, 20, 40, None])
        rolled = df.with_rolling("v", 2, "mean").with_cumulative("v")
        self.assertEqual(rolled["v_roll2_mean"].to_list(), [None, 20.0, 25.0, 30.0])
        self.assertEqual(rolled["v_cumsum"].to_list(), [10, 40, 60, 100])


class TestIngestion(unittest.TestCase):
    def test_read_csv_inference(self):
        text = "city,sales,active,day\ncairo,10,true,2024-01-01\ngiza,2.5,false,\n"
        df = read_csv(io.StringIO(text))
        self.assertEqual(df["sales"].to_list(), [10, 2.5])
        self.assertEqual(df["active"].to_list(), [True, False])
        self.assertEqual(df["day"].to_list(), [date(2024, 1, 1), None])
        self.assertEqual(df.dtypes["sales"], "float")

    def test_read_csv_quoted_and_delimiters(self):
        text = 'name;note\n"x";"a;b"\n"y";"plain"\n'
        df = read_csv(io.StringIO(text))
        self.assertEqual(df.columns, ["name", "note"])
        self.assertEqual(df["note"].to_list(), ["a;b", "plain"])
        tsv = read_csv(io.StringIO("a\tb\n1\t2\n"))
        self.assertEqual(tsv["b"].to_list(), [2])

    def test_read_csv_options(self):
        text = "skip me\na,b\n1,NA\n2,3\n4,5\n"
        df = read_csv(io.StringIO(text), skip_rows=1, limit=2)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["b"].to_list(), [None, 3])
        raw = read_csv(io.StringIO("a\n001\n"), infer=False)
        self.assertEqual(raw["a"].to_list(), ["001"])
        no_header = read_csv(io.StringIO("1,2\n3,4\n"), header=False)
        self.assertEqual(no_header.columns, ["col_0", "col_1"])
        dup = read_csv(io.StringIO("a,a\n1,2\n"))
        self.assertEqual(dup.columns, ["a", "a_2"])

    def test_read_json_records_columns_split_lines(self):
        records = read_json(io.StringIO('[{"a": 1, "b": "x"}, {"a": 2}]'))
        self.assertEqual(records["b"].to_list(), ["x", None])
        cols = read_json(io.StringIO('{"a": [1, 2], "b": [3, 4]}'),
                         orient="columns")
        self.assertEqual(cols["b"].to_list(), [3, 4])
        split = read_json(io.StringIO('{"columns": ["a"], "data": [[1], [2]]}'),
                          orient="split")
        self.assertEqual(split["a"].to_list(), [1, 2])
        lines = read_json(io.StringIO('{"a": 1}\n{"a": 2}\n'), orient="lines")
        self.assertEqual(lines["a"].to_list(), [1, 2])

    def test_read_json_infer_dates(self):
        df = read_json(io.StringIO('[{"d": "2024-03-01", "n": "5"}]'), infer=True)
        self.assertEqual(df["d"].to_list(), [date(2024, 3, 1)])
        self.assertEqual(df["n"].to_list(), [5])

    def test_to_csv_round_trip(self):
        df = DataFrame({"city": ["cairo", "giza"], "sales": [10, None],
                        "active": [True, False]})
        text = df.to_csv()
        back = read_csv(io.StringIO(text))
        self.assertEqual(back["city"].to_list(), ["cairo", "giza"])
        self.assertEqual(back["sales"].to_list(), [10, None])
        self.assertEqual(back["active"].to_list(), [True, False])

    def test_to_json_orients(self):
        df = DataFrame({"a": [1, None], "d": [date(2024, 1, 1), None]})
        records = json.loads(df.to_json())
        self.assertEqual(records[0], {"a": 1, "d": "2024-01-01"})
        self.assertEqual(records[1], {"a": None, "d": None})
        cols = json.loads(df.to_json(orient="columns"))
        self.assertEqual(cols["a"], [1, None])
        split = json.loads(df.to_json(orient="split"))
        self.assertEqual(split["columns"], ["a", "d"])

    def test_to_markdown(self):
        md = DataFrame({"a": [1], "b": ["x"]}).to_markdown()
        self.assertIn("| a | b |", md)
        self.assertIn("| 1 | x |", md)


class TestAggDescribe(unittest.TestCase):
    def test_frame_agg(self):
        out = sample().agg({"sales": ["sum", "mean"], "qty": "max"})
        self.assertEqual(out["sales_sum"], 115)
        self.assertEqual(out["qty_max"], 5)

    def test_describe_numeric_only(self):
        desc = sample().describe()
        self.assertIn("sales", desc)
        self.assertNotIn("city", desc)
        self.assertEqual(desc["sales"]["count"], 5)

    def test_apply_and_map_values(self):
        df = sample()
        doubled = df.map_values(lambda v: v * 2, columns=["qty"])
        self.assertEqual(doubled["qty"].to_list()[:2], [2, 4])
        totals = df.apply(lambda s: s.sum() if s.dtype in ("int", "float") else None)
        self.assertEqual(totals["qty"], 16)
        row_sums = df.apply(lambda r: r["qty"] * 2, axis=1)
        self.assertEqual(row_sums[:2], [2, 4])

    def test_empty_frame(self):
        df = DataFrame(columns=["a", "b"])
        self.assertEqual(df.shape, (0, 2))
        self.assertEqual(df.head().shape, (0, 2))
        self.assertEqual(read_csv(io.StringIO("")).shape, (0, 0))

    def test_large_pipeline(self):
        rows = [{"g": "g%d" % (i % 5), "v": i, "w": i % 7} for i in range(200)]
        df = DataFrame(rows)
        out = (df.where("v", ">=", 10)
                 .groupby("g").agg({"v": ["sum", "count"], "w": "mean"})
                 .sort_values("g"))
        self.assertEqual(len(out), 5)
        self.assertEqual(sum(out["v_count"].to_list()), 190)


if __name__ == "__main__":
    unittest.main()
