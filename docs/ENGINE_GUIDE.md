<div align="center">

<img src="../assets/logo.svg" alt="Data Analysis Platform logo" width="120" />

# Engine Guide

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Tests](https://img.shields.io/badge/tests-504%20passing-brightgreen)

</div>

A guided map of the eight engines in this platform. Each engine below
carries its own mark, its module, and the first thing to try in it.
Everything here is additive documentation: it describes the existing
code exactly as the README presents it, and changes no behaviour.

## The eight engines

| Mark | Engine | Module | Start here |
|---|---|---|---|
| ![DataFrame](https://img.shields.io/badge/DataFrame-tables-134e5e?logo=databricks&logoColor=white) | **DataFrame** | [`src/df_core.py`](../src/df_core.py) | Load a CSV, then run a group-by aggregation |
| ![Statistics](https://img.shields.io/badge/Statistics-tests-2a9d8f?logo=scipy&logoColor=white) | **Statistics** | [`src/stats_engine.py`](../src/stats_engine.py) | Descriptive summary, then a hypothesis test |
| ![Time series](https://img.shields.io/badge/Time%20series-forecast-457b9d?logo=plotly&logoColor=white) | **Time series** | [`src/timeseries.py`](../src/timeseries.py) | Holt-Winters forecast and autocorrelation |
| ![Charts](https://img.shields.io/badge/Charts-SVG-e76f51?logo=svg&logoColor=white) | **Charts** | [`src/viz_svg.py`](../src/viz_svg.py) | Render one standalone, validated SVG string |
| ![ML prep](https://img.shields.io/badge/ML%20prep-scaling-6a4c93?logo=scikitlearn&logoColor=white) | **ML preparation** | [`src/ml_prep.py`](../src/ml_prep.py) | Scaling plus a reproducible train/test split |
| ![SQL](https://img.shields.io/badge/SQL-engine-264653?logo=sqlite&logoColor=white) | **SQL engine** | [`src/query_sql.py`](../src/query_sql.py) | Query in-memory tables with plain SQL |
| ![Reports](https://img.shields.io/badge/Reports-profile-f4a261?logo=html5&logoColor=white) | **Reports** | [`src/report_gen.py`](../src/report_gen.py) | Profile a dataset into one self-contained HTML file |
| ![API](https://img.shields.io/badge/API%20%26%20CLI-HTTP-1d3557?logo=fastapi&logoColor=white) | **HTTP API and CLI** | [`src/server_cli.py`](../src/server_cli.py) | Generate synthetic demo data, then profile it |

## Reading order

1. **DataFrame** first: every other engine consumes the same plain-data
   rows (`list[dict]`) and column-oriented tables.
2. **Statistics** and **Time series** next: they read columns and return
   plain numbers, so their outputs compose with reports and charts.
3. **SQL engine** when a declarative query is clearer than chained calls.
4. **ML preparation** before modelling: scaling, encoding, splitting and
   resampling with a fixed seed for reproducibility.
5. **Charts** and **Reports** last: both render strings (SVG, HTML,
   Markdown, JSON), so results drop into any page or file unchanged.
6. **HTTP API and CLI** to drive the same engines from a terminal or a
   local dashboard, in English or Arabic RTL.

## Verification

```bash
python3 -m unittest discover -s tests        # all 504 tests
python3 -m unittest tests.test_query -v      # one engine, verbosely
```

Test counts per engine are listed in the README Tests table and sum to
504 (65 + 69 + 64 + 51 + 61 + 72 + 69 + 53).

## Design notes

- Zero third-party dependencies: Python 3.10+ standard library only.
- Missing values are explicit (`None`, `NaN`, recognised tokens) and are
  never silently coerced to zero.
- Group-by, value counts and query results have stable, documented order;
  random operations take a seed.
- The HTTP API is a local analysis tool: in-memory datasets, no
  persistence and no authentication, as the README Limitations state.
