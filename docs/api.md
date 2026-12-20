# HTTP API and CLI reference

The platform ships one entry point, `src/server_cli.py`, which provides
both a CLI for files and an HTTP JSON API with a dashboard. Everything is
pure Python standard library; datasets live in process memory.

## Starting the server

```bash
python3 src/server_cli.py serve --host 127.0.0.1 --port 8765
```

- Dashboard: `http://127.0.0.1:8765/` (Arabic RTL / English, `web/index.html`)
- Machine-readable catalogue: `GET /api/docs`
- Liveness: `GET /api/health`

## Response envelope

Every JSON response uses the same shape:

```json
{"ok": true,  "data":  { "...": "..." }}
{"ok": false, "error": {"code": "...", "message": "..."}}
```

## Endpoints

### `GET /api/health`
Liveness check. Returns the service version and the number of stored
datasets.

### `GET /api/docs`
Machine-readable catalogue of every endpoint (method, path, description).

### `GET /api/datasets`
List stored datasets with their metadata.

### `POST /api/datasets`
Upload a dataset. Three body shapes are accepted:

```json
{"name": "sales", "format": "csv",  "content": "city,sales\nCairo,120\nGiza,80"}
{"name": "sales", "format": "json", "rows": [{"city": "Cairo", "sales": 120}]}
{"name": "sales", "rows": [{"city": "Cairo", "sales": 120}]}
```

Values are type-coerced on ingestion (numbers, dates, booleans, missing
tokens). The response contains the new dataset id.

### `GET /api/datasets/<id>?limit=N`
Dataset metadata plus a preview of the first `N` rows (default limit
applies when omitted).

### `DELETE /api/datasets/<id>`
Remove a stored dataset.

### `POST /api/demo` · `GET /api/demo?scenario=sales&rows=120&seed=42`
Generate and store a synthetic dataset.

| Parameter | Values | Default |
|---|---|---|
| `scenario` | `sales`, `finance`, `weather`, `users` | `sales` |
| `rows` | integer | `120` |
| `seed` | integer | `42` |
| `name` | string | scenario-derived |

Demo data is bilingual (Arabic region/product names with English column
names), which makes it a good fixture for RTL report and dashboard work.

### `POST /api/profile`
Profile a dataset: row/column counts, per-column type, missing cells,
duplicates, numeric summaries, top values, correlations and alerts.

```json
{"dataset_id": "<id>"}
{"rows": [{"city": "Cairo", "sales": 120}, {"city": "Giza", "sales": 80}]}
```

### `POST /api/analyze`
Profile plus optional group-by aggregation, histogram, strongest
correlations and outlier summary. Aggregations: `count`, `sum`, `mean`,
`median`, `min`, `max`, `std`.

### `POST /api/query`
Filter / select / sort / aggregate rows without writing SQL: `where`
clauses, column selection, sorting, `limit` / `offset`, and optional
group-by aggregation.

### `POST /api/forecast`
Forecast a numeric column.

```json
{"dataset_id": "<id>", "column": "revenue", "periods": 12,
 "method": "seasonal", "season": 7}
```

Methods: `linear`, `moving_average`, `exponential`, `seasonal`.

## CLI reference

```text
python3 src/server_cli.py serve    [--host 127.0.0.1] [--port 8765]
python3 src/server_cli.py demo     [--scenario sales|finance|weather|users]
                                   [--rows 120] [--seed 42]
                                   [--format json|csv|table] [--output FILE]
python3 src/server_cli.py profile  FILE.csv|FILE.json [--format json|table]
python3 src/server_cli.py analyze  FILE [--group-by COL] [--metric COL]
                                   [--agg mean] [--histogram COL] [--bins 10]
                                   [--format json|table]
python3 src/server_cli.py query    FILE [--where "revenue>1000"]...
                                   [--select a,b] [--sort-by COL] [--desc]
                                   [--limit 100] [--offset 0]
                                   [--group-by COL] [--metric COL] [--agg count]
                                   [--format json|table|csv]
python3 src/server_cli.py forecast FILE --column COL [--periods 12]
                                   [--method linear|moving_average|exponential|seasonal]
                                   [--window 3] [--alpha 0.3] [--season 7]
                                   [--date-column COL] [--format json|table]
```

`--where` may be repeated; clauses combine with AND. Example session:

```bash
python3 src/server_cli.py demo --rows 120 --output demo_sales.csv
python3 src/server_cli.py profile demo_sales.csv
python3 src/server_cli.py query demo_sales.csv \
    --where "revenue>5000" --select region,revenue \
    --sort-by revenue --desc --limit 10
python3 src/server_cli.py forecast demo_sales.csv \
    --column revenue --periods 12 --method seasonal --season 7
```

## Notes and limits

- Datasets are stored in process memory only — restarting the server
  clears them. There is no authentication; bind to `127.0.0.1` (the
  default) for local use.
- For programmatic analysis beyond the API surface, import the engines
  directly from `src/` — see the Quickstart in the
  [README](../README.md#quickstart) and `examples/quickstart.py`.
