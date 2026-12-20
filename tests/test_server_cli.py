#!/usr/bin/env python3
"""Tests for Module 8/8: server_cli (HTTP JSON API + CLI) and dashboard.

Run:  python -m pytest tests/test_server_cli.py -q
  or: python -m unittest tests.test_server_cli -v
  or: python tests/test_server_cli.py
"""
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import server_cli as sc  # noqa: E402

ROWS = [
    {"region": "Cairo", "product": "phone", "units": 10, "revenue": 1000.0},
    {"region": "Cairo", "product": "laptop", "units": 4, "revenue": 2000.0},
    {"region": "Giza", "product": "phone", "units": 7, "revenue": 700.0},
    {"region": "Giza", "product": "laptop", "units": 2, "revenue": 1000.0},
    {"region": "Alex", "product": "phone", "units": 12, "revenue": 1200.0},
    {"region": "Alex", "product": "phone", "units": None, "revenue": None},
]


def fresh_rows():
    return [dict(r) for r in ROWS]


class TestParsing(unittest.TestCase):
    def test_coerce_int_float_bool_null(self):
        self.assertEqual(sc.coerce_value("42"), 42)
        self.assertEqual(sc.coerce_value("3.5"), 3.5)
        self.assertIs(sc.coerce_value("true"), True)
        self.assertIsNone(sc.coerce_value(""))
        self.assertIsNone(sc.coerce_value("N/A"))
        self.assertEqual(sc.coerce_value(" Cairo "), "Cairo")

    def test_parse_csv(self):
        rows = sc.parse_csv_text("region,revenue\nCairo,100\nGiza,50.5\n")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {"region": "Cairo", "revenue": 100})
        self.assertEqual(rows[1]["revenue"], 50.5)

    def test_parse_csv_semicolon_and_blank_lines(self):
        rows = sc.parse_csv_text("a;b\n1;2\n\n3;4\n")
        self.assertEqual([r["a"] for r in rows], [1, 3])

    def test_parse_csv_empty_raises(self):
        with self.assertRaises(sc.ApiError):
            sc.parse_csv_text("   ")

    def test_parse_json_rows_and_columnar(self):
        self.assertEqual(len(sc.parse_json_text('[{"a":1},{"a":2}]')), 2)
        rows = sc.rows_from_payload({"a": [1, 2], "b": ["x", "y"]})
        self.assertEqual(rows[1], {"a": 2, "b": "y"})

    def test_parse_dataset_body_variants(self):
        name, rows = sc.parse_dataset_body(
            {"name": "d", "format": "csv", "content": "a\n1\n2"})
        self.assertEqual((name, len(rows)), ("d", 2))
        _, rows = sc.parse_dataset_body({"rows": [{"a": 1}]})
        self.assertEqual(rows, [{"a": 1}])
        _, rows = sc.parse_dataset_body({"content": '[{"a": 9}]'})
        self.assertEqual(rows[0]["a"], 9)
        with self.assertRaises(sc.ApiError):
            sc.parse_dataset_body({"name": "nope"})

    def test_normalize_fills_missing_keys(self):
        rows = sc.normalize_rows([{"a": 1}, {"b": 2}])
        self.assertEqual(rows[0], {"a": 1, "b": None})
        self.assertEqual(rows[1], {"b": 2, "a": None})

    def test_rows_to_csv_roundtrip(self):
        text = sc.rows_to_csv(fresh_rows())
        back = sc.parse_csv_text(text)
        self.assertEqual(len(back), len(ROWS))
        self.assertEqual(back[0]["region"], "Cairo")


class TestProfileAnalyze(unittest.TestCase):
    def test_profile_shape_and_types(self):
        p = sc.profile_dataset(fresh_rows())
        self.assertEqual(p["row_count"], 6)
        self.assertEqual(p["column_count"], 4)
        self.assertIn("revenue", p["numeric_columns"])
        self.assertIn("region", p["categorical_columns"])
        self.assertEqual(p["missing_cells"], 2)

    def test_profile_numeric_stats(self):
        p = sc.profile_dataset(fresh_rows())
        rev = next(c for c in p["column_profiles"] if c["name"] == "revenue")
        self.assertEqual(rev["stats"]["count"], 5)
        self.assertEqual(rev["stats"]["max"], 2000.0)
        self.assertAlmostEqual(rev["stats"]["mean"], 1180.0)
        self.assertEqual(rev["missing"], 1)

    def test_profile_top_values_and_duplicates(self):
        rows = fresh_rows() + [dict(ROWS[0])]
        p = sc.profile_dataset(rows)
        self.assertEqual(p["duplicate_rows"], 1)
        region = next(c for c in p["column_profiles"] if c["name"] == "region")
        self.assertEqual(region["top_values"][0]["value"], "Cairo")
        self.assertEqual(region["top_values"][0]["count"], 3)

    def test_correlation_perfect_and_none(self):
        self.assertEqual(sc.pearson([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertEqual(sc.pearson([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)
        self.assertIsNone(sc.pearson([1, 1, 1], [2, 3, 4]))

    def test_histogram_bins_sum_to_n(self):
        h = sc.histogram(list(range(100)), bins=10)
        self.assertEqual(sum(b["count"] for b in h["bins"]), 100)
        self.assertEqual(len(h["bins"]), 10)

    def test_histogram_constant_values(self):
        h = sc.histogram([5, 5, 5], bins=10)
        self.assertEqual(h["bins"][0]["count"], 3)

    def test_aggregate_functions(self):
        self.assertEqual(sc.aggregate([1, 2, 3], "sum"), 6.0)
        self.assertEqual(sc.aggregate([1, 2, 3], "mean"), 2.0)
        self.assertEqual(sc.aggregate([1, None, 3], "count"), 2.0)
        self.assertIsNone(sc.aggregate([None], "mean"))
        with self.assertRaises(sc.ApiError):
            sc.aggregate([1], "bogus")

    def test_group_by_aggregate_sorted(self):
        groups = sc.group_by_aggregate(fresh_rows(), "region", "revenue", "sum")
        self.assertEqual(groups[0]["group"], "Cairo")
        self.assertEqual(groups[0]["value"], 3000.0)
        with self.assertRaises(sc.ApiError):
            sc.group_by_aggregate(fresh_rows(), "nope", "revenue", "sum")

    def test_analyze_full(self):
        result = sc.analyze_dataset(fresh_rows(), {
            "group_by": "region", "metric": "revenue", "agg": "mean",
            "histogram": "revenue", "bins": 5})
        self.assertIn("profile", result)
        self.assertEqual(len(result["group_by"]["groups"]), 3)
        self.assertEqual(len(result["histogram"]["bins"]), 5)
        self.assertTrue(result["insights"])
        self.assertIn("revenue", result["outliers"])

    def test_analyze_bad_agg_raises(self):
        with self.assertRaises(sc.ApiError):
            sc.analyze_dataset(fresh_rows(),
                               {"group_by": "region", "agg": "bogus"})


class TestQuery(unittest.TestCase):
    def test_filter_gt_and_eq(self):
        out = sc.query_dataset(fresh_rows(), {"filters": [
            {"column": "revenue", "op": "gt", "value": 1000}]})
        self.assertEqual(out["total_matched"], 2)
        out = sc.query_dataset(fresh_rows(), {"filters": [
            {"column": "region", "op": "eq", "value": "Cairo"}]})
        self.assertEqual(out["total_matched"], 2)

    def test_filter_contains_in_null(self):
        out = sc.query_dataset(fresh_rows(), {"filters": [
            {"column": "product", "op": "contains", "value": "PHON"}]})
        self.assertEqual(out["total_matched"], 4)
        out = sc.query_dataset(fresh_rows(), {"filters": [
            {"column": "region", "op": "in", "value": ["Cairo", "Alex"]}]})
        self.assertEqual(out["total_matched"], 4)
        out = sc.query_dataset(fresh_rows(), {"filters": [
            {"column": "revenue", "op": "is_null"}]})
        self.assertEqual(out["total_matched"], 1)

    def test_select_sort_limit_offset(self):
        out = sc.query_dataset(fresh_rows(), {
            "select": ["region", "revenue"], "sort_by": "revenue",
            "descending": True, "limit": 2, "offset": 1})
        self.assertEqual(out["returned"], 2)
        self.assertEqual(out["rows"][0]["revenue"], 1200.0)
        self.assertEqual(set(out["rows"][0]), {"region", "revenue"})

    def test_query_aggregate_mode(self):
        out = sc.query_dataset(fresh_rows(), {
            "group_by": "product", "metric": "revenue", "agg": "sum"})
        self.assertEqual(out["mode"], "aggregate")
        # laptop: 2000+1000=3000 > phone: 1000+700+1200=2900
        self.assertEqual(out["groups"][0]["group"], "laptop")
        self.assertEqual(out["groups"][0]["value"], 3000.0)

    def test_query_unknown_column_and_op(self):
        with self.assertRaises(sc.ApiError):
            sc.query_dataset(fresh_rows(), {"filters": [
                {"column": "nope", "op": "eq", "value": 1}]})
        with self.assertRaises(sc.ApiError):
            sc.query_dataset(fresh_rows(), {"filters": [
                {"column": "region", "op": "approx", "value": "x"}]})

    def test_parse_where_clause(self):
        self.assertEqual(sc.parse_where_clause("revenue>1000"),
                         {"column": "revenue", "op": "gt", "value": 1000})
        self.assertEqual(sc.parse_where_clause("region=Cairo")["op"], "eq")
        self.assertEqual(sc.parse_where_clause("product~phon")["op"], "contains")
        with self.assertRaises(sc.ApiError):
            sc.parse_where_clause("revenue 1000")


class TestForecast(unittest.TestCase):
    def test_linear_forecast_extrapolates(self):
        result = sc.forecast_series([10, 20, 30, 40, 50], periods=3)
        self.assertEqual([p["forecast"] for p in result["forecast"]],
                         [60.0, 70.0, 80.0])
        self.assertEqual(result["trend"]["direction"], "increasing")
        self.assertAlmostEqual(result["trend"]["r_squared"], 1.0)

    def test_forecast_intervals_widen(self):
        result = sc.forecast_series(
            [10, 13, 12, 16, 15, 19, 18, 22], periods=4)
        widths = [p["upper"] - p["lower"] for p in result["forecast"]]
        self.assertEqual(widths, sorted(widths))
        self.assertGreater(widths[0], 0)

    def test_all_methods_produce_periods(self):
        series = [float(50 + i + (i % 7)) for i in range(35)]
        for method in sc.FORECAST_METHODS:
            result = sc.forecast_series(series, periods=7, method=method)
            self.assertEqual(len(result["forecast"]), 7, method)
            self.assertIsNotNone(result["metrics"], method)
            self.assertIn("mae", result["metrics"])

    def test_forecast_errors(self):
        with self.assertRaises(sc.ApiError):
            sc.forecast_series([1, 2], periods=3)
        with self.assertRaises(sc.ApiError):
            sc.forecast_series([1, 2, 3, 4], periods=0)
        with self.assertRaises(sc.ApiError):
            sc.forecast_series([1, 2, 3, 4], method="magic")

    def test_forecast_dataset_defaults_and_column(self):
        rows = sc.generate_demo("users", rows=40, seed=7)
        result = sc.forecast_dataset(rows, {"column": "signups", "periods": 5})
        self.assertEqual(result["column"], "signups")
        self.assertEqual(len(result["forecast"]), 5)
        with self.assertRaises(sc.ApiError):
            sc.forecast_dataset(rows, {"column": "nope"})


class TestDemoAndStore(unittest.TestCase):
    def test_demo_deterministic(self):
        a = sc.generate_demo("sales", rows=30, seed=42)
        b = sc.generate_demo("sales", rows=30, seed=42)
        c = sc.generate_demo("sales", rows=30, seed=43)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_demo_all_scenarios(self):
        for scenario in sc.DEMO_SCENARIOS:
            rows = sc.generate_demo(scenario, rows=25, seed=1)
            self.assertEqual(len(rows), 25, scenario)
            self.assertIn("date", rows[0], scenario)

    def test_demo_sales_consistency(self):
        for row in sc.generate_demo("sales", rows=50, seed=3):
            self.assertAlmostEqual(row["revenue"],
                                   round(row["units"] * row["price"], 2),
                                   places=2)
            self.assertAlmostEqual(row["profit"],
                                   round(row["revenue"] - row["cost"], 2),
                                   places=2)

    def test_demo_invalid_args(self):
        with self.assertRaises(sc.ApiError):
            sc.generate_demo("space", rows=10)
        with self.assertRaises(sc.ApiError):
            sc.generate_demo("sales", rows=0)

    def test_store_crud(self):
        store = sc.DatasetStore()
        record = store.add("d", fresh_rows())
        self.assertEqual(len(store), 1)
        self.assertEqual(store.get(record["id"])["name"], "d")
        self.assertEqual(len(store.list()), 1)
        store.delete(record["id"])
        self.assertEqual(len(store), 0)
        with self.assertRaises(sc.ApiError) as ctx:
            store.get("missing")
        self.assertEqual(ctx.exception.status, 404)


class TestHttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = sc.DatasetStore()
        cls.server = sc.create_server("127.0.0.1", 0, store=cls.store)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, method, path, body=None, raw=None, ctype="application/json"):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = raw if raw is not None else (
            json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": ctype})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8")

    def call_json(self, method, path, body=None, **kw):
        status, text = self.call(method, path, body=body, **kw)
        return status, json.loads(text)

    def test_health_and_docs(self):
        status, payload = self.call_json("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["status"], "ok")
        status, payload = self.call_json("GET", "/api/docs")
        paths = {e["path"] for e in payload["data"]["endpoints"]}
        self.assertIn("/api/forecast", paths)

    def test_dashboard_served_rtl(self):
        status, text = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn('dir="rtl"', text)
        self.assertIn('lang="ar"', text)
        self.assertIn("/api/demo", text)

    def test_upload_csv_via_json_body_then_profile(self):
        status, payload = self.call_json("POST", "/api/datasets", {
            "name": "sales-csv", "format": "csv",
            "content": "region,revenue\nCairo,100\nGiza,80\nCairo,120\n"})
        self.assertEqual(status, 201)
        ds_id = payload["data"]["id"]
        self.assertEqual(payload["data"]["row_count"], 3)
        status, payload = self.call_json("POST", "/api/profile",
                                         {"dataset_id": ds_id})
        self.assertEqual(status, 200)
        self.assertEqual(payload["data"]["row_count"], 3)
        self.assertEqual(payload["data"]["dataset_id"], ds_id)

    def test_upload_json_rows_and_get_preview(self):
        status, payload = self.call_json("POST", "/api/datasets",
                                         {"name": "rows", "rows": fresh_rows()})
        self.assertEqual(status, 201)
        ds_id = payload["data"]["id"]
        status, payload = self.call_json("GET", f"/api/datasets/{ds_id}?limit=2")
        self.assertEqual(len(payload["data"]["preview"]), 2)
        status, payload = self.call_json("GET", "/api/datasets")
        self.assertTrue(any(d["id"] == ds_id
                            for d in payload["data"]["datasets"]))

    def test_demo_endpoint_post_and_get(self):
        status, payload = self.call_json(
            "POST", "/api/demo", {"scenario": "weather", "rows": 30, "seed": 5})
        self.assertEqual(status, 201)
        self.assertEqual(payload["data"]["row_count"], 30)
        self.assertIn("temperature", payload["data"]["columns"])
        status, payload = self.call_json(
            "GET", "/api/demo?scenario=users&rows=20&seed=5")
        self.assertEqual(status, 200)
        self.assertIn("signups", payload["data"]["columns"])

    def test_analyze_query_forecast_endpoints(self):
        _, payload = self.call_json("POST", "/api/demo",
                                    {"scenario": "sales", "rows": 60,
                                     "seed": 11})
        ds_id = payload["data"]["id"]
        status, payload = self.call_json("POST", "/api/analyze", {
            "dataset_id": ds_id, "group_by": "region",
            "metric": "revenue", "agg": "sum", "histogram": "revenue"})
        self.assertEqual(status, 200)
        self.assertTrue(payload["data"]["group_by"]["groups"])
        status, payload = self.call_json("POST", "/api/query", {
            "dataset_id": ds_id,
            "filters": [{"column": "revenue", "op": "gt", "value": 5000}],
            "sort_by": "revenue", "descending": True, "limit": 5})
        self.assertEqual(status, 200)
        self.assertLessEqual(payload["data"]["returned"], 5)
        status, payload = self.call_json("POST", "/api/forecast", {
            "dataset_id": ds_id, "column": "revenue", "periods": 6,
            "method": "seasonal", "date_column": "date"})
        self.assertEqual(status, 200)
        self.assertEqual(len(payload["data"]["forecast"]), 6)

    def test_inline_rows_without_dataset(self):
        status, payload = self.call_json("POST", "/api/profile",
                                         {"rows": fresh_rows()})
        self.assertEqual(status, 200)
        self.assertEqual(payload["data"]["row_count"], 6)

    def test_delete_dataset(self):
        _, payload = self.call_json("POST", "/api/datasets",
                                    {"name": "tmp", "rows": fresh_rows()})
        ds_id = payload["data"]["id"]
        status, _ = self.call_json("DELETE", f"/api/datasets/{ds_id}")
        self.assertEqual(status, 200)
        status, payload = self.call_json("GET", f"/api/datasets/{ds_id}")
        self.assertEqual(status, 404)
        self.assertFalse(payload["ok"])

    def test_errors_are_json_envelope(self):
        status, payload = self.call_json("GET", "/api/nope")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        status, payload = self.call_json("POST", "/api/profile",
                                         {"dataset_id": "missing"})
        self.assertEqual(status, 404)
        status, text = self.call("POST", "/api/datasets", raw=b"{not json")
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(text)["error"]["code"], "invalid_json")

    def test_raw_csv_upload(self):
        status, payload = self.call_json(
            "POST", "/api/datasets", raw=b"a,b\n1,2\n3,4\n",
            ctype="text/csv")
        self.assertEqual(status, 201)
        self.assertEqual(payload["data"]["row_count"], 2)


class TestCli(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = sc.main(argv)
        return code, out.getvalue(), err.getvalue()

    def write_csv(self, tmp):
        path = Path(tmp) / "data.csv"
        path.write_text(sc.rows_to_csv(
            sc.generate_demo("sales", rows=40, seed=9)), encoding="utf-8")
        return str(path)

    def test_cli_demo_json_and_csv(self):
        code, out, _ = self.run_cli(["demo", "--scenario", "users",
                                     "--rows", "10", "--seed", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["rows"]), 10)
        code, out, _ = self.run_cli(["demo", "--rows", "5",
                                     "--format", "csv"])
        self.assertEqual(code, 0)
        self.assertIn("revenue", out.splitlines()[0])

    def test_cli_demo_output_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = str(Path(tmp) / "demo.json")
            code, out, _ = self.run_cli(["demo", "--rows", "8",
                                         "--output", target])
            self.assertEqual(code, 0)
            self.assertEqual(len(json.loads(
                Path(target).read_text(encoding="utf-8"))), 8)

    def test_cli_profile_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_csv(tmp)
            code, out, _ = self.run_cli(["profile", path])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["row_count"], 40)
            code, out, _ = self.run_cli(
                ["analyze", path, "--group-by", "region",
                 "--metric", "revenue", "--agg", "sum",
                 "--histogram", "revenue"])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(out)["group_by"]["groups"])
            code, out, _ = self.run_cli(["profile", path, "--format", "table"])
            self.assertEqual(code, 0)
            self.assertIn("column", out)

    def test_cli_query_with_where(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_csv(tmp)
            code, out, _ = self.run_cli(
                ["query", path, "--where", "revenue>1000",
                 "--select", "region,revenue", "--sort-by", "revenue",
                 "--desc", "--limit", "5"])
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertLessEqual(payload["returned"], 5)
            if payload["rows"]:
                self.assertEqual(set(payload["rows"][0]),
                                 {"region", "revenue"})

    def test_cli_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_csv(tmp)
            code, out, _ = self.run_cli(
                ["forecast", path, "--column", "revenue", "--periods", "6",
                 "--method", "exponential", "--date-column", "date"])
            self.assertEqual(code, 0)
            self.assertEqual(len(json.loads(out)["forecast"]), 6)
            code, out, _ = self.run_cli(
                ["forecast", path, "--column", "revenue",
                 "--format", "table"])
            self.assertIn("forecast", out)

    def test_cli_missing_file_returns_1(self):
        code, _, err = self.run_cli(["profile", "/nonexistent/nope.csv"])
        self.assertEqual(code, 1)
        self.assertIn("file_not_found", err)

    def test_load_file_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text(json.dumps(fresh_rows()), encoding="utf-8")
            self.assertEqual(len(sc.load_file(str(path))), 6)

    def test_format_table(self):
        text = sc.format_table(fresh_rows())
        self.assertIn("region", text)
        self.assertIn("Cairo", text)
        self.assertEqual(sc.format_table([]), "(no rows)")


class TestDashboardFile(unittest.TestCase):
    def test_dashboard_exists_and_calls_api(self):
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('lang="ar"', html)
        self.assertIn('dir="rtl"', html)
        for endpoint in ("/api/health", "/api/datasets", "/api/demo",
                         "/api/profile", "/api/analyze", "/api/query",
                         "/api/forecast"):
            self.assertIn(endpoint, html, endpoint)
        self.assertIn("English", html)          # language toggle
        self.assertIn("fetch(", html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
