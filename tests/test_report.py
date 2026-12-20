#!/usr/bin/env python3
"""Tests for src/report_gen.py -- pure stdlib unittest, no fixtures on disk.

Run from the project root:
    python3 -m unittest tests.test_report -v
or directly:
    python3 tests/test_report.py
"""

import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from report_gen import (  # noqa: E402
    Alert,
    ChartPlaceholder,
    ColumnProfile,
    Correlation,
    DatasetProfile,
    ReportConfig,
    ReportGenerator,
    correlation_matrix,
    detect_alerts,
    escape_html,
    escape_markdown,
    fmt_bytes,
    fmt_int,
    fmt_number,
    fmt_pct,
    generate_html_report,
    generate_json_summary,
    generate_markdown_report,
    generate_placeholder_svg,
    pearson_correlation,
    profile_columns,
    profile_dataset,
    render_table_html,
    render_table_markdown,
    svg_bar_chart,
    translate,
)


def sample_rows():
    return [
        {"age": 30, "salary": 5000, "city": "Cairo", "score": 1.5},
        {"age": 40, "salary": 7000, "city": "Giza", "score": 2.5},
        {"age": 50, "salary": 9000, "city": "Cairo", "score": 3.5},
        {"age": None, "salary": 9000, "city": None, "score": 4.5},
    ]


def sample_profile(language="en"):
    cfg = ReportConfig(title="People Report", language=language,
                       generated_at="2026-01-01 00:00 UTC")
    return profile_dataset(sample_rows(), name="people", config=cfg), cfg


class TestConfigAndI18n(unittest.TestCase):
    def test_default_config_english_ltr(self):
        cfg = ReportConfig()
        self.assertEqual(cfg.language, "en")
        self.assertEqual(cfg.direction, "ltr")

    def test_arabic_config_rtl(self):
        self.assertEqual(ReportConfig(language="ar").direction, "rtl")

    def test_invalid_language_rejected(self):
        with self.assertRaises(ValueError):
            ReportConfig(language="fr")

    def test_invalid_theme_rejected(self):
        with self.assertRaises(ValueError):
            ReportConfig(theme="solarized")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            ReportConfig(high_missing_threshold=1.5)

    def test_negative_decimal_places_rejected(self):
        with self.assertRaises(ValueError):
            ReportConfig(decimal_places=-1)

    def test_translate_english_and_arabic(self):
        self.assertEqual(translate("overview", "en"), "Overview")
        self.assertEqual(translate("overview", "ar"), "نظرة عامة")
        self.assertNotEqual(translate("missing", "ar"), translate("missing", "en"))

    def test_translate_unknown_key_and_language_fallback(self):
        self.assertEqual(translate("no_such_key", "en"), "no_such_key")
        self.assertEqual(translate("overview", "xx"), "Overview")

    def test_translate_formatting(self):
        msg = translate("alert_high_missing", "en", column="age", pct="50.0%")
        self.assertIn("age", msg)
        self.assertIn("50.0%", msg)

    def test_explicit_timestamp_used(self):
        cfg = ReportConfig(generated_at="2026-01-01 00:00 UTC")
        self.assertEqual(cfg.timestamp(), "2026-01-01 00:00 UTC")


class TestFormatting(unittest.TestCase):
    def test_fmt_number_basic_and_trimming(self):
        self.assertEqual(fmt_number(1234.5), "1,234.5")
        self.assertEqual(fmt_number(6100.0), "6,100")
        self.assertEqual(fmt_number(0), "0")
        self.assertEqual(fmt_number(-0.0), "0")

    def test_fmt_number_none_nan_inf(self):
        for bad in (None, float("nan"), float("inf"), float("-inf")):
            self.assertEqual(fmt_number(bad), "—")

    def test_fmt_number_scientific_for_extremes(self):
        self.assertIn("e", fmt_number(1e20))
        self.assertIn("e", fmt_number(0.00001))

    def test_fmt_int_and_pct(self):
        self.assertEqual(fmt_int(1234567), "1,234,567")
        self.assertEqual(fmt_int(None), "—")
        self.assertEqual(fmt_pct(0.25), "25.0%")
        self.assertEqual(fmt_pct(1), "100.0%")
        self.assertEqual(fmt_pct(None), "—")

    def test_fmt_bytes_units(self):
        self.assertEqual(fmt_bytes(512), "512 B")
        self.assertEqual(fmt_bytes(2048), "2.00 KB")
        self.assertEqual(fmt_bytes(5 * 1024 * 1024), "5.00 MB")
        self.assertEqual(fmt_bytes(None), "—")

    def test_escape_html(self):
        self.assertEqual(escape_html('<script>"x"</script>'),
                         "&lt;script&gt;&quot;x&quot;&lt;/script&gt;")
        self.assertEqual(escape_html(None), "")

    def test_escape_markdown(self):
        self.assertEqual(escape_markdown("a|b\nc"), "a\\|b c")
        self.assertEqual(escape_markdown(None), "")


class TestProfiling(unittest.TestCase):
    def test_profile_dataset_shape(self):
        profile, _ = sample_profile()
        self.assertEqual(profile.row_count, 4)
        self.assertEqual(profile.column_count, 4)
        self.assertEqual(profile.total_cells, 16)
        self.assertEqual(profile.missing_cells, 2)
        self.assertAlmostEqual(profile.missing_pct, 0.125)
        self.assertAlmostEqual(profile.completeness, 0.875)

    def test_numeric_column_stats(self):
        profile, _ = sample_profile()
        age = profile.column("age")
        self.assertEqual(age.dtype, "integer")
        self.assertEqual(age.count, 3)
        self.assertEqual(age.missing, 1)
        self.assertAlmostEqual(age.mean, 40.0)
        self.assertAlmostEqual(age.median, 40.0)
        self.assertEqual(age.minimum, 30)
        self.assertEqual(age.maximum, 50)
        self.assertIsNotNone(age.std)
        self.assertAlmostEqual(age.iqr, age.q3 - age.q1)

    def test_string_column_has_no_numeric_stats(self):
        profile, _ = sample_profile()
        city = profile.column("city")
        self.assertEqual(city.dtype, "string")
        self.assertIsNone(city.mean)
        self.assertEqual(city.unique, 2)
        self.assertEqual(city.top_values[0], ("Cairo", 2))

    def test_float_dtype_and_type_breakdown(self):
        profile, _ = sample_profile()
        self.assertEqual(profile.column("score").dtype, "float")
        self.assertEqual(profile.type_breakdown,
                         {"float": 1, "integer": 2, "string": 1})

    def test_missing_string_variants(self):
        cols = profile_columns({"x": [1, None, "", "NA", "null", float("nan"), 2]})
        self.assertEqual(cols[0].count, 2)
        self.assertEqual(cols[0].missing, 5)

    def test_boolean_dtype_not_numeric(self):
        cols = profile_columns({"flag": [True, False, True]})
        self.assertEqual(cols[0].dtype, "boolean")
        self.assertIsNone(cols[0].mean)

    def test_numeric_strings_coerced(self):
        cols = profile_columns({"n": ["10", "20", "1,000"]})
        self.assertEqual(cols[0].dtype, "integer")
        self.assertAlmostEqual(cols[0].maximum, 1000.0)

    def test_empty_and_all_missing_columns(self):
        cols = profile_columns({"empty": [], "blank": [None, None]})
        self.assertEqual(cols[0].dtype, "empty")
        self.assertEqual(cols[0].missing_pct, 0.0)
        self.assertEqual(cols[1].missing_pct, 1.0)
        codes = [a.code for a in cols[1].alerts]
        self.assertIn("ALL_MISSING", codes)

    def test_duplicate_rows_counted(self):
        rows = [{"a": 1}, {"a": 1}, {"a": 2}, {"a": 1}]
        profile = profile_dataset(rows)
        self.assertEqual(profile.duplicate_rows, 2)
        self.assertIn("DUPLICATE_ROWS", [a.code for a in profile.alerts])

    def test_ragged_rows_missing_keys(self):
        profile = profile_dataset([{"a": 1, "b": 2}, {"a": 3}])
        self.assertEqual(profile.column_count, 2)
        self.assertEqual(profile.column("b").missing, 1)

    def test_empty_dataset(self):
        profile = profile_dataset([], name="empty")
        self.assertEqual(profile.row_count, 0)
        self.assertEqual(profile.column_count, 0)
        self.assertIn("EMPTY_DATASET", [a.code for a in profile.alerts])

    def test_skewness_detected_on_skewed_data(self):
        cols = profile_columns({"x": [1] * 20 + [1000]})
        self.assertIsNotNone(cols[0].skewness)
        self.assertGreater(abs(cols[0].skewness), 2.0)


class TestCorrelations(unittest.TestCase):
    def test_perfect_positive_and_negative(self):
        self.assertAlmostEqual(pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8]), 1.0)
        self.assertAlmostEqual(pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2]), -1.0)

    def test_undefined_correlations_return_none(self):
        self.assertIsNone(pearson_correlation([1, 2], [3, 4]))          # too few
        self.assertIsNone(pearson_correlation([5, 5, 5], [1, 2, 3]))    # zero var
        self.assertIsNone(pearson_correlation([None, None], [1, 2]))

    def test_pairwise_complete_with_missing(self):
        r = pearson_correlation([1, 2, None, 4, 5], [2, 4, 6, 8, 10])
        self.assertAlmostEqual(r, 1.0)

    def test_correlation_matrix_skips_text_and_sorts(self):
        corrs = correlation_matrix({
            "a": [1, 2, 3, 4, 5],
            "b": [2, 4, 6, 8, 10],
            "c": [5, 3, 4, 1, 2],
            "label": ["x", "y", "z", "w", "v"],
        })
        pairs = {(c.column_a, c.column_b) for c in corrs}
        self.assertIn(("a", "b"), pairs)
        self.assertFalse(any("label" in p for p in pairs))
        self.assertGreaterEqual(abs(corrs[0].coefficient),
                                abs(corrs[-1].coefficient))

    def test_correlation_strength_labels(self):
        self.assertEqual(Correlation("a", "b", 0.95).strength, "strong")
        self.assertEqual(Correlation("a", "b", -0.5).strength, "moderate")
        self.assertEqual(Correlation("a", "b", 0.2).strength, "weak")
        self.assertEqual(Correlation("a", "b", 0.01).strength, "negligible")
        self.assertEqual(Correlation("a", "b", -0.5).direction_label, "negative")


class TestAlerts(unittest.TestCase):
    def test_invalid_alert_level_rejected(self):
        with self.assertRaises(ValueError):
            Alert("fatal", "X", "boom")

    def test_high_missing_warning_and_critical(self):
        warn = profile_columns({"x": [1, None, None, 2, 3]})[0]   # 40%
        self.assertTrue(any(a.code == "HIGH_MISSING" and a.level == "warning"
                            for a in warn.alerts))
        crit = profile_columns({"x": [1] + [None] * 9})[0]        # 90%
        self.assertTrue(any(a.code == "HIGH_MISSING" and a.level == "critical"
                            for a in crit.alerts))

    def test_constant_column_alert(self):
        col = profile_columns({"x": [7, 7, 7, 7]})[0]
        self.assertTrue(col.is_constant)
        self.assertIn("CONSTANT_COLUMN", [a.code for a in col.alerts])

    def test_strong_correlation_alert(self):
        profile = profile_dataset(
            [{"a": i, "b": i * 3} for i in range(10)])
        self.assertIn("STRONG_CORRELATION", [a.code for a in profile.alerts])

    def test_detect_alerts_recomputes_all(self):
        profile, _ = sample_profile()
        alerts = detect_alerts(profile)
        self.assertIsInstance(alerts, list)
        for alert in alerts:
            self.assertIn(alert.level, ("info", "warning", "critical"))

    def test_arabic_alert_messages(self):
        cfg = ReportConfig(language="ar")
        col = profile_columns({"العمر": [1, None, None, None, 2]}, cfg)[0]
        self.assertTrue(col.alerts)
        self.assertIn("مفقود", col.alerts[0].message)


class TestTables(unittest.TestCase):
    def test_html_table_escapes_and_aligns_numbers(self):
        out = render_table_html(["Name", "Value"], [["<b>x</b>", 1234.5]])
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", out)
        self.assertIn('class="align-right"', out)
        self.assertIn("1,234.5", out)

    def test_html_table_caption_and_empty_rows(self):
        out = render_table_html(["A", "B"], [], caption="Cap")
        self.assertIn("<caption>Cap</caption>", out)
        self.assertIn('colspan="2"', out)

    def test_html_table_explicit_alignments(self):
        out = render_table_html(["A"], [["x"]], alignments=["center"])
        self.assertIn("align-center", out)

    def test_markdown_table_shape_and_escaping(self):
        out = render_table_markdown(["A", "B"], [["x|y", 2], ["only"]],
                                    alignments=["left", "right"])
        lines = out.splitlines()
        self.assertEqual(lines[0], "| A | B |")
        self.assertEqual(lines[1], "| :--- | ---: |")
        self.assertIn("x\\|y", lines[2])
        self.assertEqual(lines[3].count("|"), 3)  # ragged row padded


class TestSvgAndCharts(unittest.TestCase):
    def test_placeholder_svg_is_valid_and_escaped(self):
        svg = generate_placeholder_svg("<Age> chart", 800, 400)
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn('width="800"', svg)
        self.assertIn("&lt;Age&gt; chart", svg)
        self.assertIn("stroke-dasharray", svg)

    def test_bar_chart_renders_bars_and_labels(self):
        svg = svg_bar_chart({"Cairo": 10, "Giza": 5}, title="Cities")
        self.assertIn("<rect", svg)
        self.assertIn("Cairo", svg)
        self.assertIn("Cities", svg)

    def test_bar_chart_negative_and_empty(self):
        svg = svg_bar_chart({"up": 5, "down": -5})
        self.assertIn("down", svg)
        empty = svg_bar_chart({}, title="Nothing")
        self.assertIn("Nothing", empty)
        self.assertIn("stroke-dasharray", empty)  # placeholder fallback

    def test_chart_placeholder_html_without_svg(self):
        chart = ChartPlaceholder("c1", title="Age dist", caption="Fig 1")
        out = chart.render_html()
        self.assertIn('id="chart-c1"', out)
        self.assertIn("<svg", out)
        self.assertIn("Fig 1", out)
        self.assertFalse(chart.has_svg)

    def test_chart_placeholder_embeds_real_svg(self):
        chart = ChartPlaceholder("c2", title="Real",
                                 svg_content=svg_bar_chart({"a": 1}))
        self.assertTrue(chart.has_svg)
        self.assertIn("chart-svg", chart.render_html())
        self.assertIn("<svg", chart.render_markdown())

    def test_chart_placeholder_markdown_placeholder(self):
        out = ChartPlaceholder("c3", title="Later").render_markdown()
        self.assertIn("Later", out)
        self.assertIn("640", out)


class TestHtmlReport(unittest.TestCase):
    def test_full_english_report_sections(self):
        profile, cfg = sample_profile()
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertIn('<html lang="en" dir="ltr">', doc)
        for section in ("overview", "columns", "missing",
                        "correlations", "alerts"):
            self.assertIn(f'id="{section}"', doc)
        self.assertIn("People Report", doc)
        self.assertIn("age", doc)
        self.assertIn("Cairo", doc)

    def test_arabic_report_is_rtl_with_arabic_labels(self):
        profile, cfg = sample_profile(language="ar")
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertIn('<html lang="ar" dir="rtl">', doc)
        self.assertIn("نظرة عامة", doc)
        self.assertIn("إحصائيات الأعمدة", doc)
        self.assertIn("الارتباطات", doc)

    def test_print_css_pdf_ready(self):
        profile, cfg = sample_profile()
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertIn("@media print", doc)
        self.assertIn("@page", doc)
        self.assertIn("counter(page)", doc)
        self.assertIn("page-break-inside:avoid", doc)
        self.assertIn("print-color-adjust:exact", doc)

    def test_print_css_can_be_disabled(self):
        profile, _ = sample_profile()
        cfg = ReportConfig(include_print_css=False)
        self.assertNotIn("@media print",
                         ReportGenerator(cfg).generate_html(profile))

    def test_html_escapes_malicious_column_names(self):
        profile = profile_dataset([{"<script>alert(1)</script>": 1},
                                   {"<script>alert(1)</script>": 2}])
        doc = generate_html_report(profile)
        self.assertNotIn("<script>alert(1)</script>", doc)
        self.assertIn("&lt;script&gt;", doc)

    def test_section_toggles_and_toc(self):
        profile, _ = sample_profile()
        cfg = ReportConfig(show_missing=False, show_alerts=False)
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertNotIn('id="missing"', doc)
        self.assertNotIn('id="alerts"', doc)
        self.assertIn('id="overview"', doc)
        cfg2 = ReportConfig(show_toc=False)
        self.assertNotIn('class="toc"', ReportGenerator(cfg2).generate_html(profile))

    def test_dark_theme_and_custom_css(self):
        profile, _ = sample_profile()
        cfg = ReportConfig(theme="dark", custom_css=".x{color:red}")
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertIn("#0f172a", doc)
        self.assertIn(".x{color:red}", doc)

    def test_charts_section_embedded(self):
        profile, cfg = sample_profile()
        charts = [ChartPlaceholder("age", title="Age",
                                   svg_content=svg_bar_chart({"30s": 3})),
                  ChartPlaceholder("later", title="Coming soon")]
        doc = ReportGenerator(cfg).generate_html(profile, charts)
        self.assertIn('id="charts"', doc)
        self.assertIn('id="chart-age"', doc)
        self.assertIn("Coming soon", doc)

    def test_empty_dataset_report_renders(self):
        doc = generate_html_report(profile_dataset([], name="empty"))
        self.assertIn("empty", doc)
        self.assertIn("EMPTY_DATASET", doc)

    def test_no_missing_message(self):
        profile = profile_dataset([{"a": 1}, {"a": 2}, {"a": 3}])
        self.assertIn("No missing values", generate_html_report(profile))

    def test_correlation_matrix_rendered(self):
        profile, cfg = sample_profile()
        doc = ReportGenerator(cfg).generate_html(profile)
        self.assertIn("corr-cell", doc)
        self.assertIn("rgba(", doc)


class TestMarkdownAndJson(unittest.TestCase):
    def test_markdown_report_sections(self):
        profile, cfg = sample_profile()
        md = ReportGenerator(cfg).generate_markdown(profile)
        self.assertIn("# People Report", md)
        self.assertIn("## Overview", md)
        self.assertIn("## Column Statistics", md)
        self.assertIn("## Missing Values", md)
        self.assertIn("## Correlations", md)
        self.assertIn("## Alerts", md)
        self.assertIn("| age | integer |", md)

    def test_markdown_arabic_rtl_wrapper(self):
        profile, cfg = sample_profile(language="ar")
        md = ReportGenerator(cfg).generate_markdown(profile)
        self.assertIn('<div dir="rtl" lang="ar">', md)
        self.assertIn("نظرة عامة", md)
        self.assertTrue(md.rstrip().endswith("</div>"))

    def test_markdown_escapes_pipes_in_values(self):
        profile = profile_dataset([{"note": "a|b"}, {"note": "a|b"}, {"note": "c"}])
        md = generate_markdown_report(profile)
        self.assertIn("a\\|b", md)

    def test_json_summary_structure(self):
        profile, cfg = sample_profile()
        summary = ReportGenerator(cfg).generate_json(profile)
        self.assertEqual(summary["dataset"]["row_count"], 4)
        self.assertEqual(summary["dataset"]["column_count"], 4)
        self.assertEqual(summary["report"]["language"], "en")
        self.assertEqual(set(summary["alert_counts"]),
                         {"info", "warning", "critical"})
        json.dumps(summary)  # must be serialisable as-is

    def test_json_string_round_trip_and_arabic_unescaped(self):
        profile, cfg = sample_profile(language="ar")
        text = ReportGenerator(cfg).generate_json_string(profile)
        parsed = json.loads(text)
        self.assertEqual(parsed["report"]["direction"], "rtl")
        self.assertNotIn("\\u", text.split('"title"')[0][-50:])

    def test_json_nan_normalised_to_null(self):
        col = ColumnProfile(name="x", dtype="float", count=1,
                            mean=float("nan"), std=float("inf"))
        profile = DatasetProfile(name="d", row_count=1, columns=[col])
        summary = generate_json_summary(profile)
        self.assertIsNone(summary["dataset"]["columns"][0]["mean"])
        self.assertIsNone(summary["dataset"]["columns"][0]["std"])
        json.dumps(summary, allow_nan=False)

    def test_convenience_functions(self):
        profile, cfg = sample_profile()
        self.assertIn("<html", generate_html_report(profile, cfg))
        self.assertIn("# People Report", generate_markdown_report(profile, cfg))
        self.assertEqual(generate_json_summary(profile, cfg)["dataset"]["name"],
                         "people")

    def test_column_and_dataset_to_dict(self):
        profile, _ = sample_profile()
        data = profile.to_dict()
        self.assertEqual(data["type_breakdown"]["integer"], 2)
        age = [c for c in data["columns"] if c["name"] == "age"][0]
        self.assertEqual(age["missing"], 1)
        self.assertAlmostEqual(age["missing_pct"], 0.25)
        self.assertTrue(math.isfinite(age["mean"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
