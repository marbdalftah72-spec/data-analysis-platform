# Data Analysis Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)](#installation)
[![Tests](https://img.shields.io/badge/tests-504%20passing-brightgreen)](#tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-active-success)](#roadmap)

A complete data analysis platform written **from scratch in pure Python
standard library** — no pandas, no NumPy, no SciPy, no third-party packages
at all. Eight independent engines cover the full workflow: tabular data,
statistics, time series, SVG charts, ML data preparation, a SQL query
engine, profile reports, and an HTTP JSON API with a CLI and a bilingual
(Arabic RTL / English) dashboard.

**~21,700 lines** of source, tests and web UI · **504 unit tests** ·
runs anywhere Python 3.10+ runs.

Built by **Ammar Studio**.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Command-line interface](#command-line-interface)
- [HTTP API and dashboard](#http-api-and-dashboard)
- [Benchmark](#benchmark)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Design principles](#design-principles)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why this exists

Most data stacks hide the interesting parts inside compiled libraries.
This project rebuilds those parts in readable, dependency-free Python so
every algorithm — group-by aggregation, a t-test, Holt-Winters smoothing,
SQL parsing, SMOTE, SVG layout — can be read, tested and modified line by
line. It is both a working tool and a reference implementation.

## Features

| Engine | Module | What it does |
|---|---|---|
| **DataFrame** | [`src/df_core.py`](src/df_core.py) | `Series` / `DataFrame` with column-oriented storage, CSV & JSON ingestion, type inference, explicit missing-value semantics, filtering, group-by, joins (`merge`), `concat`, pivot-style reshaping and rolling windows |
| **Statistics** | [`src/stats_engine.py`](src/stats_engine.py) | Descriptive statistics; normal / t / chi-square / F / binomial / Poisson / exponential / uniform / beta / gamma distributions (pdf, cdf, ppf); z, t, chi-square, ANOVA, Kruskal-Wallis, Mann-Whitney, Wilcoxon, Levene, Jarque-Bera and more; Pearson / Spearman / Kendall correlation; linear & multiple regression with diagnostics (VIF, Cook's distance, Durbin-Watson, Breusch-Pagan); confidence intervals, effect sizes, bootstrap, permutation tests, power / sample-size |
| **Time series** | [`src/timeseries.py`](src/timeseries.py) | Differencing, moving averages, classical decomposition, SES / Holt / damped Holt / Holt-Winters, AR(p) via OLS with order selection, ACF / PACF, Ljung-Box, anomaly detection (z-score, IQR, MAD, residual, rolling), CUSUM & changepoint detection, forecast metrics and rolling-origin backtesting |
| **Charts** | [`src/viz_svg.py`](src/viz_svg.py) | Standalone SVG generation, 12 chart types (bar, line, area, scatter, histogram, boxplot, heatmap, pie, donut, dual-axis, facet, sparkline), themes, palettes, scales, legends, tooltips, validation |
| **ML preparation** | [`src/ml_prep.py`](src/ml_prep.py) | scikit-learn-style `fit` / `transform` contract: scalers, encoders (one-hot, ordinal, label, target, frequency, binary), imputers (simple, KNN), outlier clipping / winsorizing, polynomial & interaction features, binning, date parts, train/test splits, K-fold family, pipelines, feature selection, class weighting, SMOTE / Tomek links / resampling |
| **SQL** | [`src/query_sql.py`](src/query_sql.py) | Tokenizer + recursive-descent parser + executor over in-memory `list[dict]` tables: `SELECT DISTINCT`, joins, `WHERE`, `GROUP BY` / `HAVING`, aggregates, subqueries, `CASE`, `CAST`, `IN` / `BETWEEN` / `LIKE` / `EXISTS`, set operations, and `INSERT` / `UPDATE` / `DELETE` / `CREATE TABLE` / `DROP TABLE` — no `sqlite3` |
| **Reports** | [`src/report_gen.py`](src/report_gen.py) | Dataset profiling (types, missing, duplicates, correlations, alerts) rendered as one self-contained HTML file, Markdown, or a JSON summary — English and Arabic RTL, print CSS, no external assets |
| **API + CLI** | [`src/server_cli.py`](src/server_cli.py) + [`web/index.html`](web/index.html) | HTTP JSON API (datasets, demo data, profile, analyze, query, forecast), six CLI subcommands, and an Arabic RTL / English dashboard served at `/` |

## Architecture

Each engine is a single self-contained module with a public `__all__`
surface and its own test file. Engines compose through plain Python data
(`list[dict]` rows, lists of numbers, matrices as list-of-rows), so any
engine can be used alone or chained into a pipeline.

```mermaid
flowchart LR
    CSV[CSV / JSON files] --> DF[df_core<br/>DataFrame]
    DF --> SQL[query_sql<br/>SQL engine]
    DF --> STATS[stats_engine]
    DF --> TS[timeseries]
    DF --> ML[ml_prep]
    DF --> VIZ[viz_svg<br/>SVG charts]
    DF --> REP[report_gen<br/>HTML / MD / JSON]
    API[server_cli<br/>HTTP API + CLI] --> DF
    API --> WEB[web/index.html<br/>dashboard]
    BENCH[run_benchmark.py] --> DF
    BENCH --> SQL
    BENCH --> STATS
    BENCH --> TS
    BENCH --> REP
```

## Installation

There is nothing to install — the platform uses only the Python standard
library (Python **3.10+**).

```bash
git clone https://github.com/marbdalftah72-spec/data-analysis-platform.git
cd data-analysis-platform
python3 -m unittest discover -s tests   # 504 tests, all green
```

To import the engines from your own script, put `src/` on the path:

```python
import sys
sys.path.insert(0, "src")
from df_core import DataFrame
```

## Quickstart

A runnable tour of every engine lives in
[`examples/quickstart.py`](examples/quickstart.py):

```bash
python3 examples/quickstart.py
```

```text
shape: (4, 2) columns: ['city', 'sales']
sales by city: [{'city': 'Cairo', 'sales': 270}, {'city': 'Giza', 'sales': 80}, {'city': 'Luxor', 'sales': 40}]
from CSV: [{'city': 'Cairo', 'sales': 120}, {'city': 'Giza', 'sales': 80}]
SQL: [{'city': 'Cairo', 'total': 270}, {'city': 'Giza', 'total': 80}, {'city': 'Luxor', 'total': 40}]
mean: 97.5
one-sample t-test p-value: 0.9234
forecast: [165.8, 177.3, 178.4]
acf: [1.0, 0.736, 0.548, 0.391]
svg valid: True bytes: 2508
scaled: [[0.116], [-1.279], [1.162]]
split: [[3], [5], [1], [6]] [[4], [2]] [1, 0, 0, 1] [1, 0]
html report bytes: 13466
```

The same operations in code:

```python
import sys
sys.path.insert(0, "src")

import stats_engine as st
import timeseries as ts
from df_core import DataFrame, read_csv_string
from ml_prep import StandardScaler, train_test_split
from query_sql import QueryEngine
from report_gen import generate_html_report, profile_dataset
from viz_svg import bar_chart, validate_svg

rows = [
    {"city": "Cairo", "sales": 120},
    {"city": "Giza", "sales": 80},
    {"city": "Cairo", "sales": 150},
    {"city": "Luxor", "sales": 40},
]

# DataFrame: group-by aggregation
df = DataFrame(rows)
df.groupby("city").agg({"sales": "sum"}).to_records()
# [{'city': 'Cairo', 'sales': 270}, {'city': 'Giza', 'sales': 80},
#  {'city': 'Luxor', 'sales': 40}]

# CSV ingestion with type inference and missing-value handling
read_csv_string("city,sales\nCairo,120\nGiza,80\n").to_records()

# SQL over in-memory tables
engine = QueryEngine({"sales": rows})
engine.execute(
    "SELECT city, SUM(sales) AS total FROM sales "
    "GROUP BY city ORDER BY total DESC"
)

# Statistics: descriptive summary and a hypothesis test
st.describe([120, 80, 150, 40])["mean"]                 # 97.5
st.t_test_one_sample([120, 80, 150, 40], 100)["p_value"]  # 0.9234...

# Time series: Holt-Winters forecast and autocorrelation
series = [100, 110, 105, 120, 130, 125, 140,
          150, 145, 160, 170, 165, 180, 190]
ts.holt_winters(series, period=7).forecast(3)   # [165.8, 177.3, 178.4]
ts.acf(series, max_lag=3)                       # [1.0, 0.736, 0.548, 0.391]

# Charts: a standalone, validated SVG string
svg = bar_chart([270, 80, 40], labels=["Cairo", "Giza", "Luxor"],
                title="Sales by city")
assert validate_svg(svg)

# ML preparation: scaling and a reproducible split
StandardScaler().fit_transform([[120.0], [80.0], [150.0]])
train_test_split([[1], [2], [3], [4], [5], [6]], [0, 0, 1, 1, 0, 1],
                 test_size=2, random_state=42)

# Reports: profile a dataset, render one self-contained HTML file
profile = profile_dataset(rows, "sales")
html = generate_html_report(profile)   # Arabic: ReportConfig(language="ar")
```

## Command-line interface

`src/server_cli.py` exposes six subcommands. Generate a synthetic dataset,
then profile, query and forecast it — no code required:

```bash
# Synthetic demo data (scenarios: sales, finance, weather, users)
python3 src/server_cli.py demo --rows 120 --output demo_sales.csv
python3 src/server_cli.py demo --rows 5 --format table

# Profile a CSV/JSON file
python3 src/server_cli.py profile demo_sales.csv

# Analyze: group-by aggregation + histogram
python3 src/server_cli.py analyze demo_sales.csv \
    --group-by region --metric revenue --agg sum --histogram revenue

# Query: filter / select / sort / aggregate
python3 src/server_cli.py query demo_sales.csv \
    --where "revenue>5000" --select region,revenue --sort-by revenue --desc --limit 10

# Forecast a numeric column
python3 src/server_cli.py forecast demo_sales.csv \
    --column revenue --periods 12 --method seasonal --season 7
```

Run `python3 src/server_cli.py <command> --help` for every option.
Output formats: `json`, `table`, and (where relevant) `csv`.

## HTTP API and dashboard

```bash
python3 src/server_cli.py serve --host 127.0.0.1 --port 8765
# Dashboard : http://127.0.0.1:8765/
# API docs  : http://127.0.0.1:8765/api/docs
```

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Arabic RTL / English dashboard |
| `GET` | `/api/health` | Liveness, version, dataset count |
| `GET` | `/api/docs` | Machine-readable endpoint catalogue |
| `GET` | `/api/datasets` | List stored datasets |
| `POST` | `/api/datasets` | Upload a dataset (`csv` content, `json` rows, or bare rows) |
| `GET` | `/api/datasets/<id>?limit=N` | Metadata + row preview |
| `DELETE` | `/api/datasets/<id>` | Remove a dataset |
| `POST` / `GET` | `/api/demo` | Generate and store a synthetic dataset |
| `POST` | `/api/profile` | Profile a stored dataset or inline rows |
| `POST` | `/api/analyze` | Profile + group-by / histogram / correlation / outliers |
| `POST` | `/api/query` | Filter / select / sort / aggregate rows |
| `POST` | `/api/forecast` | Forecast a numeric column |

Every JSON response uses one envelope: `{"ok": true, "data": ...}` on
success and `{"ok": false, "error": {"code": ..., "message": ...}}` on
failure. Full details: [`docs/api.md`](docs/api.md).

## Benchmark

`run_benchmark.py` generates 100,000 synthetic sales rows (seeded, so runs
are comparable) and times group-by, a SQL aggregation, descriptive
statistics + correlation, Holt-Winters with backtesting, and report
generation:

```bash
python3 run_benchmark.py   # prints JSON, writes results/benchmark.json
```

## Project structure

```text
data-analysis-platform/
├── src/
│   ├── df_core.py        # DataFrame / Series engine
│   ├── stats_engine.py   # Distributions, tests, regression
│   ├── timeseries.py     # Decomposition, smoothing, AR, anomalies
│   ├── viz_svg.py        # SVG chart engine (12 chart types)
│   ├── ml_prep.py        # Scalers, encoders, pipelines, SMOTE
│   ├── query_sql.py      # SQL tokenizer / parser / executor
│   ├── report_gen.py     # HTML / Markdown / JSON profile reports
│   └── server_cli.py     # HTTP JSON API + CLI
├── web/
│   └── index.html        # Arabic RTL / English dashboard
├── examples/
│   └── quickstart.py     # Runnable tour of every engine
├── docs/
│   └── api.md            # HTTP API + CLI reference
├── tests/                # 504 unit tests, one file per engine
├── run_benchmark.py      # 100k-row end-to-end benchmark
├── CONTRIBUTING.md
└── LICENSE               # MIT
```

## Tests

```bash
python3 -m unittest discover -s tests        # everything
python3 -m unittest tests.test_query -v      # one engine
```

| Test file | Tests | Covers |
|---|---:|---|
| `tests/test_df_core.py` | 65 | Coercion, Series/DataFrame ops, group-by, joins, IO |
| `tests/test_stats.py` | 69 | Distributions, hypothesis tests, regression |
| `tests/test_timeseries.py` | 64 | Decomposition, smoothing, AR, anomalies, backtesting |
| `tests/test_viz.py` | 51 | Chart types, themes, scales, SVG validity |
| `tests/test_ml_prep.py` | 61 | Transformers, splits, pipelines, resampling |
| `tests/test_query.py` | 72 | Tokenizer, parser, executor, DML |
| `tests/test_report.py` | 69 | Profiling, alerts, HTML/Markdown/JSON rendering |
| `tests/test_server_cli.py` | 53 | API handlers, CLI commands, demo data |
| **Total** | **504** | |

## Design principles

- **Zero dependencies.** Standard library only, so the code runs anywhere
  and every algorithm is auditable.
- **Explicit missing-value semantics.** `None`, `NaN` and recognised
  tokens (`"NA"`, `"null"`, `"-"`, …) are handled consistently, never
  silently coerced to zero.
- **Deterministic ordering.** Group-by, value counts and query results
  have stable, documented order; random operations take a seed.
- **Plain-data interfaces.** Rows are `list[dict]`, matrices are
  list-of-rows, charts and reports are strings — engines compose without
  adapter layers.
- **Bilingual by design.** Reports and the dashboard support English and
  Arabic RTL out of the box.
- **Tested per engine.** Every module ships with a dedicated test file;
  examples in this README are executed, not aspirational.

## Limitations

- In-memory, single-process design: datasets must fit in RAM, and the
  HTTP API keeps datasets in process memory (no persistence, no auth) —
  it is a local analysis tool, not a hosted service.
- Pure Python is slower than compiled stacks on very large data; the
  benchmark script shows the practical scale (100k rows).
- The SQL engine implements a broad but deliberate subset of SQL — see
  the module docstring in `src/query_sql.py` for the exact surface.

## Roadmap

- [ ] Package layout (`pyproject.toml`) so engines install as one importable package
- [ ] Parquet / Excel ingestion in `df_core`
- [ ] ARIMA and state-space models in `timeseries`
- [ ] Interactive (JS-enhanced) chart output alongside static SVG
- [ ] Dataset persistence and optional API-key auth for `server_cli`
- [ ] Property-based tests for the SQL parser and DataFrame joins

## Contributing

Issues and pull requests are welcome — see
[`CONTRIBUTING.md`](CONTRIBUTING.md). Please keep the zero-dependency rule
and add tests for new behaviour.

## License

[MIT](LICENSE) © 2026 Ammar Studio


---

## 🖼️ Project Snapshot

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:134e5e,100:71b280&height=160&section=header&text=Data%20Analysis%20Platform&fontSize=36&fontColor=ffffff&animation=fadeIn" alt="Data Analysis Platform cover" width="100%" />

<a href="https://github.com/marbdalftah72-spec/data-analysis-platform"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=data-analysis-platform&theme=tokyonight&hide_border=true" alt="Data Analysis Platform card" /></a>

**[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfttah-4279b0325/)**

</div>
