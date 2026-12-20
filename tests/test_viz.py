"""Tests for src/viz_svg.py -- pure-stdlib SVG chart engine.

Run:  python3 -m unittest discover -s tests -v
  or: python3 tests/test_viz.py
"""
import math
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import viz_svg as v  # noqa: E402


def assert_valid_svg(case, svg):
    case.assertIsInstance(svg, str)
    case.assertTrue(svg.startswith("<svg"), svg[:60])
    case.assertTrue(svg.rstrip().endswith("</svg>"))
    root = ET.fromstring(svg)  # raises if not well-formed XML
    case.assertTrue(root.tag.endswith("svg"))
    case.assertTrue(v.validate_svg(svg))
    return root


class TestColour(unittest.TestCase):
    def test_hex_roundtrip(self):
        self.assertEqual(v.hex_to_rgb("#4e79a7"), (0x4E, 0x79, 0xA7))
        self.assertEqual(v.rgb_to_hex(0x4E, 0x79, 0xA7), "#4e79a7")

    def test_short_hex(self):
        self.assertEqual(v.hex_to_rgb("#f00"), (255, 0, 0))

    def test_bad_hex_raises(self):
        for bad in ("#12345", "red", "#gggggg", 42):
            with self.assertRaises(ValueError):
                v.hex_to_rgb(bad)

    def test_interpolate_endpoints_and_mid(self):
        self.assertEqual(v.interpolate_color("#000000", "#ffffff", 0), "#000000")
        self.assertEqual(v.interpolate_color("#000000", "#ffffff", 1), "#ffffff")
        self.assertEqual(v.interpolate_color("#000000", "#ffffff", 0.5), "#808080")

    def test_interpolate_clamps(self):
        self.assertEqual(v.interpolate_color("#000000", "#ffffff", 5), "#ffffff")
        self.assertEqual(v.interpolate_color("#000000", "#ffffff", -1), "#000000")

    def test_lighten_darken(self):
        self.assertEqual(v.lighten("#000000", 1.0), "#ffffff")
        self.assertEqual(v.darken("#ffffff", 1.0), "#000000")
        self.assertGreater(v.luminance(v.lighten("#336699", 0.4)),
                           v.luminance("#336699"))

    def test_contrast_text(self):
        self.assertEqual(v.contrast_text_color("#ffffff"), "#000000")
        self.assertEqual(v.contrast_text_color("#000000"), "#ffffff")

    def test_sequential_and_diverging(self):
        seq = v.sequential_palette("#000000", "#ffffff", 5)
        self.assertEqual(len(seq), 5)
        self.assertEqual(seq[0], "#000000")
        self.assertEqual(seq[-1], "#ffffff")
        div = v.diverging_palette("#ff0000", "#ffffff", "#0000ff", 5)
        self.assertEqual(div[2], "#ffffff")
        with self.assertRaises(ValueError):
            v.sequential_palette("#000", "#fff", 0)

    def test_color_scale(self):
        self.assertEqual(v.color_scale(0, 0, 10, "#000000", "#ffffff"), "#000000")
        self.assertEqual(v.color_scale(10, 0, 10, "#000000", "#ffffff"), "#ffffff")
        self.assertEqual(v.color_scale(5, 5, 5, "#000000", "#ffffff"), "#808080")
        mid = v.color_scale(0, -10, 10, "#ff0000", "#0000ff", "#ffffff")
        self.assertEqual(mid, "#ffffff")

    def test_palettes(self):
        self.assertIn("default", v.PALETTES)
        pal = v.get_palette("ocean")
        pal.append("#000000")
        self.assertNotIn("#000000", v.get_palette("ocean")[-1:])
        with self.assertRaises(ValueError):
            v.get_palette("nope")


class TestThemesAndFormat(unittest.TestCase):
    def test_themes_exist(self):
        for name in ("light", "dark", "minimal", "colorful", "publication"):
            self.assertEqual(v.get_theme(name).name, name)

    def test_theme_dict_override(self):
        th = v.get_theme({"name": "dark", "title_size": 22})
        self.assertEqual(th.title_size, 22)
        self.assertEqual(th.background, v.THEMES["dark"].background)
        with self.assertRaises(ValueError):
            v.get_theme({"bogus_key": 1})
        with self.assertRaises(ValueError):
            v.get_theme("nope")

    def test_fmt_num(self):
        self.assertEqual(v.fmt_num(0), "0")
        self.assertEqual(v.fmt_num(1234), "1,234")
        self.assertEqual(v.fmt_num(15000), "15k")
        self.assertEqual(v.fmt_num(2_500_000), "2.5M")
        self.assertEqual(v.fmt_num(3_000_000_000), "3B")
        self.assertEqual(v.fmt_num(1.5), "1.5")
        self.assertEqual(v.fmt_num(123.456, decimals=2), "123.46")

    def test_fmt_pct_and_esc(self):
        self.assertEqual(v.fmt_pct(0.25), "25.0%")
        self.assertEqual(v.esc('<a & "b">'), "&lt;a &amp; &quot;b&quot;&gt;")


class TestStatsAndScales(unittest.TestCase):
    def test_mean_median_stdev(self):
        self.assertEqual(v.mean([1, 2, 3, 4]), 2.5)
        self.assertEqual(v.median([3, 1, 2]), 2)
        self.assertAlmostEqual(v.stdev([2, 4, 4, 4, 5, 5, 7, 9], sample=False), 2.0)
        with self.assertRaises(ValueError):
            v.mean([])

    def test_quantile(self):
        data = [1, 2, 3, 4]
        self.assertEqual(v.quantile(data, 0), 1)
        self.assertEqual(v.quantile(data, 1), 4)
        self.assertEqual(v.quantile(data, 0.5), 2.5)
        with self.assertRaises(ValueError):
            v.quantile(data, 1.5)

    def test_five_number_outliers(self):
        s = v.five_number_summary([1, 2, 3, 4, 5, 6, 7, 8, 100])
        self.assertEqual(s["median"], 5)
        self.assertEqual(s["outliers"], [100])
        self.assertEqual(s["whisker_high"], 8)
        self.assertEqual(s["n"], 9)

    def test_regression_perfect_line(self):
        slope, intercept, r2 = v.linear_regression([0, 1, 2, 3], [1, 3, 5, 7])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)
        self.assertAlmostEqual(r2, 1.0)
        with self.assertRaises(ValueError):
            v.linear_regression([1, 1], [2, 3])

    def test_nice_ticks(self):
        ticks = v.nice_ticks(0, 97, 6)
        self.assertLessEqual(ticks[0], 0)
        self.assertGreaterEqual(ticks[-1], 97)
        steps = {round(b - a, 9) for a, b in zip(ticks, ticks[1:])}
        self.assertEqual(len(steps), 1)
        self.assertEqual(v.nice_ticks(5, 5), v.nice_ticks(4, 6))

    def test_linear_scale_invert_clamp(self):
        s = v.LinearScale((0, 10), (100, 200))
        self.assertEqual(s(5), 150)
        self.assertEqual(s.invert(150), 5)
        c = v.LinearScale((0, 10), (0, 100), clamp=True)
        self.assertEqual(c(99), 100)
        const = v.LinearScale((7, 7), (0, 100))  # degenerate domain widened
        self.assertEqual(const(7), 50)

    def test_log_scale(self):
        s = v.LogScale((1, 1000), (0, 300))
        self.assertAlmostEqual(s(10), 100)
        self.assertAlmostEqual(s.invert(200), 100)
        self.assertEqual(s.ticks(), [1.0, 10.0, 100.0, 1000.0])
        with self.assertRaises(ValueError):
            v.LogScale((0, 10), (0, 1))
        with self.assertRaises(ValueError):
            s(0)

    def test_band_scale(self):
        b = v.BandScale(["a", "b", "c"], (0, 300), padding=0.25)
        self.assertEqual(b.step, 100)
        self.assertEqual(b.bandwidth, 75)
        self.assertEqual(b.center("b"), 150)
        self.assertEqual(b.center_at(0), 50)
        with self.assertRaises(ValueError):
            b("zzz")

    def test_histogram_bins_rules(self):
        data = list(range(100))
        for rule in ("auto", "sturges", "sqrt", "scott", "fd", 10):
            bins = v.histogram_bins(data, rule)
            self.assertEqual(sum(c for _, _, c in bins), 100, rule)
            self.assertEqual(bins[0][0], 0)
            self.assertAlmostEqual(bins[-1][1], 99)
        self.assertEqual(len(v.histogram_bins(data, 10)), 10)
        self.assertEqual(v.histogram_bins([5, 5, 5]), [(4.5, 5.5, 3)])
        with self.assertRaises(ValueError):
            v.histogram_bins(data, "bogus")


class TestBar(unittest.TestCase):
    def test_grouped_bar_valid_with_tooltips_legend(self):
        svg = v.bar_chart({"A": [3, 5, 2], "B": [4, 2, 6]}, ["x", "y", "z"],
                          title="Sales", x_label="Q", y_label="Units")
        assert_valid_svg(self, svg)
        self.assertIn("Sales", svg)
        self.assertIn('class="legend"', svg)
        self.assertIn("data-series=", svg)
        self.assertIn("<title>A · x: 3</title>", svg)
        self.assertEqual(svg.count("<rect"), 1 + 1 + 1 + 6 + 2)  # bg, plot, clip, bars, legend

    def test_stacked_and_horizontal_and_negative(self):
        assert_valid_svg(self, v.bar_chart([[3, 5], [2, 4]], stacked=True))
        svg = v.bar_chart([3, -5, 2], ["a", "b", "c"], horizontal=True,
                          show_values=True)
        assert_valid_svg(self, svg)
        self.assertIn("-5", svg)

    def test_bar_errors(self):
        with self.assertRaises(ValueError):
            v.bar_chart({"A": [1, 2], "B": [1]})
        with self.assertRaises(ValueError):
            v.bar_chart([1, 2], labels=["only"])
        with self.assertRaises(ValueError):
            v.bar_chart([])
        with self.assertRaises(ValueError):
            v.bar_chart([1, float("nan")])

    def test_bar_escaping_and_long_labels(self):
        svg = v.bar_chart([1, 2, 3, 4, 5, 6],
                          ["<script>"] + ["a very long category label"] * 5,
                          title='T <&> "q"', width=480)
        assert_valid_svg(self, svg)
        self.assertNotIn("<script>", svg)
        self.assertIn("&lt;script&gt;", svg)
        self.assertIn("rotate(-35", svg)


class TestLineArea(unittest.TestCase):
    def test_multi_line_smooth_fill_markers(self):
        svg = v.line_chart({"a": [1, 4, 9], "b": [2, 3, 5]},
                           smooth=True, fill=True, title="Growth")
        assert_valid_svg(self, svg)
        self.assertIn(" C", svg)          # bezier smoothing
        self.assertIn('opacity="0.25"', svg)  # area fill
        self.assertIn("data-y=", svg)

    def test_line_custom_x_and_log(self):
        assert_valid_svg(self, v.line_chart([2, 4, 8], x=[10, 20, 40]))
        svg = v.line_chart([1, 10, 100, 1000], log_y=True)
        assert_valid_svg(self, svg)
        self.assertIn(">1,000<", svg)
        with self.assertRaises(ValueError):
            v.line_chart([1, 0, 5], log_y=True)
        with self.assertRaises(ValueError):
            v.line_chart([{"name": "a", "values": [1, 2], "x": [1]}])

    def test_area_stacked(self):
        svg = v.area_chart([[1, 2, 3], [2, 2, 2]], stacked=True)
        assert_valid_svg(self, svg)
        with self.assertRaises(ValueError):
            v.area_chart([[1, -2], [1, 1]], stacked=True)
        assert_valid_svg(self, v.area_chart([1, 3, 2]))

    def test_sparkline(self):
        svg = v.sparkline([1, 5, 3, 8])
        assert_valid_svg(self, svg)
        self.assertIn('width="160"', svg)
        with self.assertRaises(ValueError):
            v.sparkline([1])


class TestScatter(unittest.TestCase):
    def test_groups_size_colour_trend(self):
        svg = v.scatter_chart(
            {"g1": [(1, 2), (2, 3, 40)],
             "g2": [{"x": 3, "y": 9, "size": 10, "label": "peak",
                     "color_value": 7}]},
            trend_line=True, x_label="x", y_label="y")
        assert_valid_svg(self, svg)
        self.assertIn("trend:", svg)
        self.assertIn("R²", svg)
        self.assertIn("peak", svg)
        self.assertIn('data-size=', svg)

    def test_scatter_errors_and_single_point(self):
        assert_valid_svg(self, v.scatter_chart([(5, 5)]))
        with self.assertRaises(ValueError):
            v.scatter_chart([])
        with self.assertRaises(ValueError):
            v.scatter_chart([(1,)])
        with self.assertRaises(ValueError):
            v.scatter_chart([{"x": 1}])


class TestHistogramBox(unittest.TestCase):
    def test_histogram_variants(self):
        data = [1, 2, 2, 3, 3, 3, 4, 5, 9, 10, 10, 12]
        for kw in ({}, {"bins": 5}, {"density": True},
                   {"cumulative": True}, {"show_median": True},
                   {"bins": "sqrt"}):
            svg = v.histogram(data, title="Dist", **kw)
            assert_valid_svg(self, svg)
        svg = v.histogram(data)
        self.assertIn("mean", svg)
        self.assertIn("data-count=", svg)
        with self.assertRaises(ValueError):
            v.histogram([])

    def test_boxplot_vertical_horizontal_points(self):
        svg = v.boxplot({"A": [1, 2, 3, 4, 100], "B": [5, 6, 7, 8]},
                        show_points=True, title="Spread")
        assert_valid_svg(self, svg)
        self.assertIn("outlier 100", svg)
        self.assertIn("median=", svg)
        assert_valid_svg(self, v.boxplot({"A": [1, 2, 3, 4, 100]},
                                         horizontal=True))
        assert_valid_svg(self, v.boxplot([1, 2, 3, 4]))
        with self.assertRaises(ValueError):
            v.boxplot({"A": []})


class TestHeatmapPie(unittest.TestCase):
    def test_heatmap_annotations_colorbar(self):
        svg = v.heatmap([[1, 2], [3, 100]], row_labels=["r1", "r2"],
                        col_labels=["c1", "c2"], title="Matrix")
        assert_valid_svg(self, svg)
        self.assertIn("r2 × c2: 100", svg)
        self.assertIn('data-value="100', svg)
        # colour-bar max label present
        self.assertIn(">100<", svg)

    def test_heatmap_diverging_and_errors(self):
        svg = v.heatmap([[-5, 0, 5]], mid_color="#ffffff",
                        low_color="#ff0000", high_color="#0000ff",
                        annotate=False, show_colorbar=False)
        assert_valid_svg(self, svg)
        with self.assertRaises(ValueError):
            v.heatmap([[1, 2], [3]])
        with self.assertRaises(ValueError):
            v.heatmap([[1]], row_labels=["a", "b"])
        with self.assertRaises(ValueError):
            v.heatmap([])

    def test_pie_and_donut(self):
        svg = v.pie_chart([30, 50, 20], ["a", "b", "c"], title="Share")
        assert_valid_svg(self, svg)
        self.assertIn("b 50.0%", svg)
        self.assertIn('data-percent=', svg)
        donut = v.donut_chart([30, 50, 20], ["a", "b", "c"])
        assert_valid_svg(self, donut)
        self.assertIn(">100<", donut)   # centre total
        self.assertIn("total", donut)

    def test_pie_single_slice_and_errors(self):
        assert_valid_svg(self, v.pie_chart([5], ["only"]))
        assert_valid_svg(self, v.donut_chart([5], ["only"]))
        assert_valid_svg(self, v.pie_chart([0, 5], ["zero", "all"]))
        with self.assertRaises(ValueError):
            v.pie_chart([1, -1])
        with self.assertRaises(ValueError):
            v.pie_chart([0, 0])
        with self.assertRaises(ValueError):
            v.pie_chart([1, 2], donut=1.5)


class TestDualFacet(unittest.TestCase):
    def test_dual_axis_bar_line(self):
        svg = v.dual_axis_chart(
            {"name": "Revenue", "values": [10, 20, 15]},
            {"name": "Margin %", "values": [5, 9, 7]},
            labels=["Q1", "Q2", "Q3"], y_label="Revenue",
            y2_label="Margin %", title="Dual")
        assert_valid_svg(self, svg)
        self.assertIn("Revenue", svg)
        self.assertIn("Margin %", svg)
        self.assertIn("rotate(90", svg)   # right axis label
        self.assertIn('class="legend"', svg)

    def test_dual_axis_line_line_and_errors(self):
        assert_valid_svg(self, v.dual_axis_chart(
            [1, 2, 3], [100, 200, 150],
            left_type="line", right_type="line"))
        with self.assertRaises(ValueError):
            v.dual_axis_chart([1, 2], [1])
        with self.assertRaises(ValueError):
            v.dual_axis_chart([1], [2], left_type="pie")

    def test_facet_bar_shared_y(self):
        svg = v.facet_chart({"A": [1, 2, 3], "B": [30, 20, 10],
                             "C": [2, 2, 2], "D": [5, 1, 4]},
                            cols=2, labels=["x", "y", "z"], title="Panels",
                            y_label="value")
        assert_valid_svg(self, svg)
        for name in ("A", "B", "C", "D"):
            self.assertIn(f">{name}<", svg)
        self.assertIn('data-facet="B"', svg)

    def test_facet_line_scatter_alias(self):
        assert_valid_svg(self, v.facet_chart(
            {"A": [1, 2], "B": [2, 1]}, chart_type="line", share_y=False))
        assert_valid_svg(self, v.small_multiples(
            {"A": [(1, 2), (2, 3)], "B": [(1, 1), (3, 2)]},
            chart_type="scatter"))
        with self.assertRaises(ValueError):
            v.facet_chart({})
        with self.assertRaises(ValueError):
            v.facet_chart({"A": [1]}, chart_type="pie")


class TestPlumbing(unittest.TestCase):
    def test_all_chart_types_render(self):
        cases = {
            "bar": v.bar_chart([1, 2, 3]),
            "line": v.line_chart([1, 2, 3]),
            "scatter": v.scatter_chart([(1, 2), (3, 4)]),
            "histogram": v.histogram([1, 2, 2, 3, 5]),
            "boxplot": v.boxplot({"A": [1, 2, 3, 4]}),
            "heatmap": v.heatmap([[1, 2], [3, 4]]),
            "pie": v.pie_chart([1, 2]),
            "donut": v.donut_chart([1, 2]),
            "area": v.area_chart([1, 2, 3]),
            "dual": v.dual_axis_chart([1, 2], [3, 4]),
            "facet": v.facet_chart({"A": [1, 2]}),
            "spark": v.sparkline([1, 2, 3]),
        }
        self.assertEqual(len(cases), 12)
        for name, svg in cases.items():
            with self.subTest(chart=name):
                assert_valid_svg(self, svg)

    def test_themes_and_custom_palette(self):
        for theme in v.THEMES:
            assert_valid_svg(self, v.bar_chart([1, 2], theme=theme))
        svg = v.bar_chart([[1], [2]], palette=["#ff0000", "#00ff00"])
        self.assertIn("#ff0000", svg)
        self.assertIn("#00ff00", svg)
        svg = v.bar_chart([1, 2], palette="ocean")
        self.assertIn("#08306b", svg)
        with self.assertRaises(ValueError):
            v.bar_chart([1], palette=["not-a-colour"])

    def test_legend_positions(self):
        data = {"A": [1, 2], "B": [2, 1]}
        for pos in ("right", "bottom", "top", "none"):
            svg = v.bar_chart(data, legend=pos)
            assert_valid_svg(self, svg)
            if pos == "none":
                self.assertNotIn('class="legend"', svg)
            else:
                self.assertIn('class="legend"', svg)
        with self.assertRaises(ValueError):
            v.bar_chart(data, legend="diagonal")

    def test_degenerate_data(self):
        assert_valid_svg(self, v.line_chart([7, 7, 7]))       # constant
        assert_valid_svg(self, v.bar_chart([0, 0]))           # all zero
        assert_valid_svg(self, v.histogram([4, 4, 4]))        # one bin
        assert_valid_svg(self, v.boxplot({"A": [3, 3, 3]}))   # zero IQR
        assert_valid_svg(self, v.heatmap([[2, 2], [2, 2]]))   # flat matrix

    def test_save_and_validate(self):
        svg = v.bar_chart([1, 2, 3], title="Saved")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "chart.svg")
            self.assertEqual(v.save_svg(svg, path), path)
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), svg)
        with self.assertRaises(ValueError):
            v.validate_svg("<svg><unclosed>")
        with self.assertRaises(ValueError):
            v.validate_svg("not svg at all")
        with self.assertRaises(ValueError):
            v.save_svg("<div/>", os.path.join(tempfile.gettempdir(), "x.svg"))

    def test_chart_builder(self):
        svg = (v.Chart("bar", [1, 2, 3]).title("Built", "sub")
               .size(600, 400).theme("dark").labels("x", "y").render())
        assert_valid_svg(self, svg)
        self.assertIn("Built", svg)
        self.assertIn('width="600"', svg)
        self.assertIn(v.THEMES["dark"].background, svg)
        with self.assertRaises(ValueError):
            v.Chart("waffle", [1])
        with tempfile.TemporaryDirectory() as tmp:
            path = v.Chart("pie", [1, 3]).save(os.path.join(tmp, "p.svg"))
            self.assertTrue(os.path.exists(path))

    def test_size_guard(self):
        with self.assertRaises(ValueError):
            v.bar_chart([1, 2], width=50, height=50)

    def test_no_nan_or_inf_in_output(self):
        for svg in (v.line_chart([1e9, 2e9, 1.5e9]),
                    v.scatter_chart([(0, 0), (1e-6, 1e6)]),
                    v.histogram([0.001, 0.002, 1000])):
            assert_valid_svg(self, svg)
            self.assertNotIn("nan", svg.lower().replace("finance", ""))
            self.assertNotIn(">inf<", svg.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
