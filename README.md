# Personal Finance Agent

An agentic AI project that turns a raw bank CSV into answers: it categorizes expenses with an
ML classifier, forecasts next month's spending, flags suspicious and duplicate charges, and
answers plain-language questions through a tool-calling agent that shows its work.

Built with Streamlit + Plotly on top of SQLite, with scikit-learn / XGBoost / Prophet for the
ML side and a LangGraph-style plan-act-reflect agent loop (Claude API optional and off by
default, with a fully rule-based fallback so demos always work offline).

> **This is a single-user, local demo.** One SQLite file, no authentication, no concurrency
> hardening. It is not production-ready and not multi-user safe - do not point it at real
> production bank data.

## Features

- **Auto-categorization** - TF-IDF + Logistic Regression baseline (optional DistilBERT upgrade),
  with confidence scores. Low-confidence rows (< 70%) are routed to the user for confirmation.
  Corrections are append-only history; training uses only the *active* (newest) correction per
  transaction/description, so contradictory corrections never fight each other.
- **Idempotent imports** - re-uploading the same statement never duplicates rows (file
  fingerprint + per-row overlap check). Two legitimate identical purchases inside one file are
  kept and flagged for review instead of being silently dropped.
- **Spending forecast** - Prophet vs XGBoost (lag features) compared with walk-forward
  validation against a naive "repeat last month" baseline; per-series model selection, honest
  engine naming (`sklearn-gbr` when xgboost is not installed), explicit short-history caveats.
- **Anomaly detection** - Isolation Forest + per-category z-score + duplicate-charge detection,
  each flag with a human-readable reason. Flags are review signals, not proof of fraud.
  Money-in rows (salary, refunds) are never scanned.
- **Read-only affordability** - "Can I afford ...?" is a pure calculation; budgets change only
  when you explicitly ask to set or update one.
- **Conversational agent** - Plan -> Act -> Reflect loop over seven tools (read-only SQL,
  categorize, forecast, anomalies, affordability, budget, ask-user). The agent may only quote
  numbers that came from a tool observation and uses at most 5 tool calls per question.
- **Dashboard UI** - period-labelled metrics (a multi-month total never masquerades as a
  monthly number), income/refund split, monthly trend, budget bars, editable transaction
  table and a low-confidence review flow.
- **Four synthetic demo datasets** - distinct spending profiles, reproducible seeds, a
  validation manifest, and an explicit opt-in flag for training on them.

## Amount sign convention

| amount     | meaning                                              |
| ---------- | ---------------------------------------------------- |
| `> 0`      | money out - an expense (the normal case)             |
| `< 0`      | money in - a salary credit or a refund of a purchase |

Spending totals, forecasts and anomaly scans cover expenses only (`amount > 0`). Salary-like
rows use the special category `Income`; refund rows keep the merchant's category with a
negative amount. A refund does not reduce the forecast base - it is reported as money-in.

## Project structure

```
finance-agent/
├── data/
│   ├── raw_transactions.csv   # committed sample data (expense-only, legacy format)
│   ├── synthetic_generator.py # 18-month generator for the raw CSV (`make data`)
│   ├── demo_generator.py      # four-profile generator + manifest (`make demo`)
│   └── demo_datasets/         # 4 reproducible CSVs + manifest.json (committed)
├── models/                    # saved .joblib files (gitignored)
├── ml/                        # categorizer.py, forecaster.py, anomaly.py, evaluation.py
├── tools/                     # sql guard, finance tools, importer, confirmation
├── agent/                     # graph.py, rule_agent.py, prompts.py, memory.py
├── ui/                        # dashboard.py, forecast.py, anomalies.py, chat.py
├── tests/                     # pytest suite + standalone 20-question agent evaluation
├── docs/                      # architecture documentation
├── app.py                     # Streamlit entry point
├── analytics.py               # pure pandas helpers (signs, periods, totals)
├── config.py                  # central configuration
├── db.py                      # SQLite layer (schema, active-DB context for tests)
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
make demo                  # generate the four demo datasets + manifest
streamlit run app.py
```

Then in the sidebar pick a **demo dataset** and click *Load demo dataset*, or upload your own
CSV with columns `date, description, amount` (negative amounts = money in).

Without make:

```bash
python data/demo_generator.py            # all four datasets + manifest.json
python data/synthetic_generator.py --months 18 --seed 42   # legacy raw CSV
```

## Demo datasets (`data/demo_datasets/`)

All synthetic. Deterministic: same seed -> byte-identical CSV (validated by tests).

| dataset              | seed | period               | profile                                  |
| -------------------- | ---- | -------------------- | ---------------------------------------- |
| `student_campus`     | 1101 | 2025-01 .. 2025-12   | small amounts, food/entertainment heavy  |
| `young_professional` | 2202 | 2024-07 .. 2025-12   | mid-range, travel + shopping heavy       |
| `family_household`   | 3303 | 2024-01 .. 2025-12   | groceries/bills/rent heavy, steady       |
| `small_business_owner` | 4404 | 2024-10 .. 2025-12 | irregular large amounts, high variance   |

`manifest.json` records row counts, date ranges, category coverage, amount ranges, duplicate
rates and the cross-dataset merchant overlap (validated to be **zero**). Regenerate with
`python data/demo_generator.py` (one command, all four) and verify with
`python data/demo_generator.py --check`.

Training integration is **explicit**: `load_training_frame(include_demo=True)` (and the
sidebar checkbox) fold the demo CSVs into training. The default training run never includes
them, and the leakage-safe evaluation split keeps them out of the training side by merchant.

## Database schema (SQLite)

| Table            | Columns                                                                              |
| ---------------- | ------------------------------------------------------------------------------------ |
| `transactions`   | id, date, description, amount, category, confidence, is_confirmed, import_batch_id   |
| `import_batches` | id, fingerprint (unique), filename, row_count, rows_inserted, rows_skipped, imported_at |
| `corrections`    | id, description, correct_category, date, transaction_id (append-only history)         |
| `budgets`        | id, category (unique), monthly_limit                                                  |
| `agent_logs`     | id, question, tools_used, answer, timestamp                                           |

Schema changes are additive only (new tables / new nullable columns via `CREATE TABLE IF NOT
EXISTS` / `ALTER TABLE`); existing rows are never rewritten. Tests and headless runs redirect
the database with `FINANCE_AGENT_DB_PATH` (models with `FINANCE_AGENT_MODELS_DIR`) so the
user's `data/finance.db` and saved models are untouched.

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full diagram and data flow:

```mermaid
flowchart LR
    Q[User question] --> P[Plan: Claude or rules]
    P --> T[Act: one tool call]
    T --> R{Reflect: enough evidence?}
    R -- more info --> P
    R -- done / max 5 calls --> AN[Answer from tool outputs only]
    T --> TOOLS[run_sql_query / categorize / forecast / anomalies / affordability / budget / ask_user]
    TOOLS --> ML[TF-IDF+LogReg, Prophet vs XGB, Isolation Forest]
    TOOLS --> DB[(SQLite)]
    AN --> U[Streamlit UI]
```

## Agent design

- **Tools**: `run_sql_query` (SELECT-only), `categorize_transactions`,
  `forecast_spending`, `detect_anomalies`, `estimate_affordability` (read-only),
  `create_budget` (explicit requests only), `ask_user_confirmation`.
- **Loop**: Question -> Plan -> Tool call -> Reflect -> (more tools or) Answer.
- **Rules**: numbers only from tool outputs, max 5 tool calls per question, never re-call a
  tool that just failed, ask the user when confidence < 70%, corrections + budget memory.
- **Planner**: Claude API only when *both* `ANTHROPIC_API_KEY` is set and
  `FINANCE_AGENT_ENABLE_LLM=1` is opted in; deterministic rule-based planner otherwise.

## Privacy

- The app runs fully offline by default. No transaction description or amount leaves the
  machine unless you explicitly enable Claude mode (both environment variables above).
- When enabled, the question text and tool observations (which can include transaction
  descriptions, amounts and summaries) are sent to the Anthropic API; the app displays a
  disclosure in the sidebar and chat tab.
- Everything is stored locally in `data/finance.db`; keep that file (and any backup copies)
  out of version control (`.gitignore` already excludes `data/*.db`).

## Evaluation

Run `python -m ml.evaluation` (committed CSV) or `python -m ml.evaluation --demo` (all four
demo datasets), `--db` to read the live database. The harness reports:

| Component  | Metric                                                                     |
| ---------- | -------------------------------------------------------------------------- |
| Categorizer| merchant-grouped holdout (zero shared descriptions) + time-based split, accuracy / macro F1 / per-category precision-recall-F1, dataset sizes |
| Forecaster | walk-forward MAPE/RMSE per category vs naive baseline, zero-month handling, honest engine name |
| Anomaly    | oversized-amount and duplicate anomalies scored separately with FP and FN counts |

Worked numbers on the committed synthetic CSV (17 usable months): grouped-holdout
categorization accuracy is **0.468** while the leakage-prone time split shows **0.986** -
the gap is exactly why merchant-grouped evaluation exists. Total-spend forecast: XGBoost
walk-forward MAPE 35.3% vs naive baseline 20.1% (the baseline wins; the UI says so). Anomaly
injection study: amount anomalies recall 1.0 with 7 false positives; duplicate recall 0.4
with 3 false positives on 25 planted duplicates.

These are **synthetic benchmarks describing the pipeline, not guarantees for real bank data.**

## Demo script (presentation)

1. CSV upload (or demo dataset) -> idempotent import summary + auto-categorization.
2. Dashboard -> period-labelled metrics, income/refund split, donut, monthly trend, budget bars.
3. Forecast tab -> actual vs predicted line, model comparison incl. naive baseline.
4. Anomalies tab -> red dots + reason table + "review signal" disclaimer.
5. Chat: "Why did I overspend in March?" -> open the Agent steps expander.
6. Low-confidence popup -> confirm -> "Retrain with my corrections" -> model version shown.
7. Chat: "Can I afford a 20000 Tk trip next month?" -> read-only affordability verdict.

## Testing

```bash
pytest -q tests/               # 65 tests: imports, corrections, affordability, agent DB
                               # safety, analytics, evaluation, demo datasets, AppTest smoke
python tests/test_questions.py # 20-question agent evaluation + answer checks, temp DB only
python -m ml.evaluation        # offline ML evaluation harness
```

All tests run against temporary databases in the system temp dir; the user's
`data/finance.db`, backups and `models/*.joblib` are never touched.

## Limitations and risks

- **No real bank data** - everything ships with synthetic data; the generators inject
  anomalies and duplicates so the detectors have something to find.
- **Unfamiliar merchants are hard** - TF-IDF + LogReg on small catalogs scores ~47% on
  merchant-grouped holdouts (vs ~99% when merchants leak across the split). Expect to
  confirm many categories for genuinely new merchants; that is what the review flow is for.
- **Forecast quality varies by category** - sparse/irregular categories can be worse than the
  naive baseline; the app reports when that happens instead of hiding it.
- **Anomaly precision** - Isolation Forest with contamination=0.03 produces false positives;
  every flag needs human review. Duplicate detection misses copies that are more than 24h
  apart or have different amounts.
- **Optional heavy deps** - Prophet, XGBoost, transformers, langgraph and the Claude API are
  all optional; graceful fallbacks keep the app running and the reports honest about which
  engine actually ran.
- **Single-user demo** - SQLite, no auth; not production hardening. Do not expose it to a
  network or share it between users.
- **Currency** - formatted with the Taka sign; change `CURRENCY` in `config.py` for
  rupees/dollars.

## License

Educational project - free to use and modify for coursework and demos.
