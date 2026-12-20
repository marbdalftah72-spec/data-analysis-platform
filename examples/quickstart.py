#!/usr/bin/env python3
"""Runnable tour of every engine in the platform.

Run from the repository root:

    python3 examples/quickstart.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import stats_engine as st  # noqa: E402
import timeseries as ts  # noqa: E402
from df_core import DataFrame, read_csv_string  # noqa: E402
from ml_prep import StandardScaler, train_test_split  # noqa: E402
from query_sql import QueryEngine  # noqa: E402
from report_gen import generate_html_report, profile_dataset  # noqa: E402
from viz_svg import bar_chart, validate_svg  # noqa: E402

ROWS = [
    {"city": "Cairo", "sales": 120},
    {"city": "Giza", "sales": 80},
    {"city": "Cairo", "sales": 150},
    {"city": "Luxor", "sales": 40},
]


def main() -> None:
    # 1. DataFrame engine: group-by aggregation.
    df = DataFrame(ROWS)
    print("shape:", df.shape, "columns:", df.columns)
    print("sales by city:", df.groupby("city").agg({"sales": "sum"}).to_records())
    print("from CSV:", read_csv_string("city,sales\nCairo,120\nGiza,80\n").to_records())

    # 2. SQL engine over in-memory tables.
    engine = QueryEngine({"sales": ROWS})
    print(
        "SQL:",
        engine.execute(
            "SELECT city, SUM(sales) AS total FROM sales "
            "GROUP BY city ORDER BY total DESC"
        ),
    )

    # 3. Statistics engine.
    print("mean:", st.describe([120, 80, 150, 40])["mean"])
    print("one-sample t-test p-value:",
          round(st.t_test_one_sample([120, 80, 150, 40], 100)["p_value"], 4))

    # 4. Time-series engine: Holt-Winters forecast + autocorrelation.
    series = [100, 110, 105, 120, 130, 125, 140,
              150, 145, 160, 170, 165, 180, 190]
    forecast = ts.holt_winters(series, period=7).forecast(3)
    print("forecast:", [round(x, 1) for x in forecast])
    print("acf:", [round(x, 3) for x in ts.acf(series, max_lag=3)])

    # 5. SVG chart engine (returns a standalone SVG string).
    svg = bar_chart([270, 80, 40], labels=["Cairo", "Giza", "Luxor"],
                    title="Sales by city")
    print("svg valid:", validate_svg(svg), "bytes:", len(svg))

    # 6. ML preparation: scaling + reproducible split.
    scaled = StandardScaler().fit_transform([[120.0], [80.0], [150.0]])
    print("scaled:", [[round(v, 3) for v in row] for row in scaled])
    x_train, x_test, y_train, y_test = train_test_split(
        [[1], [2], [3], [4], [5], [6]], [0, 0, 1, 1, 0, 1],
        test_size=2, random_state=42,
    )
    print("split:", x_train, x_test, y_train, y_test)

    # 7. Profile report: one self-contained HTML document.
    profile = profile_dataset(ROWS, "sales")
    print("html report bytes:", len(generate_html_report(profile)))


if __name__ == "__main__":
    main()
