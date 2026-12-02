# Personal Finance Agent

An agentic AI project that turns a raw bank CSV into answers: it categorizes expenses with an
ML classifier, forecasts next month's spending, flags suspicious and duplicate charges, and
answers plain-language questions through a tool-calling agent that shows its work.

Built with Streamlit + Plotly on top of SQLite, with scikit-learn / XGBoost / Prophet for the
ML side and a LangGraph-style plan-act-reflect agent loop (Claude API optional, with a fully
rule-based fallback so demos always work offline).

## Features

- **Auto-categorization** - TF-IDF + Logistic Regression baseline (optional DistilBERT upgrade),
  with confidence scores. Low-confidence rows (< 70%) are routed to the user for confirmation,
  and every user correction is stored and used for retraining.
- **Spending forecast** - Prophet vs XGBoost (lag features) compared with walk-forward
  validation (MAPE / RMSE); the better model per series is picked automatically.
- **Anomaly detection** - Isolation Forest + per-category z-score baseline + duplicate charge
  detection (same merchant and amount within 24 hours), each flag with a human-readable reason.
- **Conversational agent** - Plan -> Act -> Reflect loop over six tools (read-only SQL,
  categorize, forecast, anomalies, budget, ask-user). The agent may only quote numbers that
  came from a tool observation (anti-hallucination rule) and uses at most 5 tool calls per
  question.
- **Dashboard UI** - metric cards, donut chart, monthly trend, budget progress bars,
  editable transaction table and a low-confidence review flow.

## Tech stack

| Layer      | Technology                                              |
| ---------- | ------------------------------------------------------- |
| Language   | Python 3.10 / 3.11 / 3.12                               |
| UI         | Streamlit + Plotly                                      |
| ML         | scikit-learn, XGBoost, Prophet (optional), DistilBERT (optional) |
| Agent      | LangGraph-style loop, Claude API (optional), rule-based fallback |
| Storage    | SQLite                                                  |

## Project structure

```
finance-agent/
├── data/           # raw CSV, synthetic generator, finance.db (gitignored)
├── models/         # saved .joblib files (gitignored)
├── ml/             # categorizer.py, forecaster.py, anomaly.py, evaluation.py
├── tools/          # agent tool wrappers (SQL guard, finance tools, confirmation)
├── agent/          # graph.py, rule_agent.py, prompts.py, memory.py
├── ui/             # dashboard.py, forecast.py, anomalies.py, chat.py
├── notebooks/      # training + experiments
├── tests/          # 20 agent test questions + SQL guard unit tests
├── docs/           # architecture documentation
├── app.py          # Streamlit entry point
├── config.py       # central configuration
├── db.py           # SQLite layer
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
make data                  # generate 18 months of synthetic bank transactions
streamlit run app.py
```

Or without make:

```bash
python data/synthetic_generator.py --months 18 --seed 42
streamlit run app.py
```

Then in the sidebar click **Load demo dataset** (or upload your own CSV with columns
`date, description, amount`).

## Database schema (SQLite)

| Table          | Columns                                                                  |
| -------------- | ------------------------------------------------------------------------ |
| `transactions` | id, date, description, amount, category, confidence, is_confirmed        |
| `corrections`  | id, description, correct_category, date (user feedback for retraining)   |
| `budgets`      | id, category (unique), monthly_limit                                     |
| `agent_logs`   | id, question, tools_used, answer, timestamp                              |

## Architecture

See [docs/architecture.md](docs/architecture.md) for the full diagram and data flow:

```mermaid
flowchart LR
    Q[User question] --> P[Plan: Claude or rules]
    P --> T[Act: one tool call]
    T --> R{Reflect: enough evidence?}
    R -- more info --> P
    R -- done / max 5 calls --> AN[Answer from tool outputs only]
    T --> TOOLS[run_sql_query / categorize / forecast / anomalies / budget / ask_user]
    TOOLS --> ML[TF-IDF+LogReg, Prophet vs XGBoost, Isolation Forest]
    TOOLS --> DB[(SQLite)]
    AN --> U[Streamlit UI]
```

## Agent design

- **Tools**: `run_sql_query` (SELECT-only), `categorize_transactions`,
  `forecast_spending`, `detect_anomalies`, `create_budget`,
  `ask_user_confirmation`.
- **Loop**: Question -> Plan -> Tool call -> Reflect -> (more tools or) Answer.
- **Rules**: numbers only from tool outputs, max 5 tool calls per question,
  ask the user when confidence < 70%, memory of corrections and budget goals.
- **Planner**: Claude API when `ANTHROPIC_API_KEY` is set, deterministic
  rule-based planner otherwise (so demos never fail offline).

## Evaluation

| Component  | Metric                                   | Where                              |
| ---------- | ---------------------------------------- | ---------------------------------- |
| Categorizer| accuracy, macro F1, confusion matrix     | `python -m ml.evaluation` (part 1) |
| Forecaster | walk-forward MAPE, RMSE (Prophet vs XGB) | `python -m ml.evaluation` (part 2) |
| Anomaly    | precision, recall on injected charges    | `python -m ml.evaluation` (part 3) |
| Agent      | tool-selection accuracy on 20 questions  | `python tests/test_questions.py`   |

Key experiment for the report: "Only ML" vs "Agent + ML", and answer accuracy
"before vs after" user confirmations.

## Demo script (presentation)

1. CSV upload (or demo dataset) -> auto-categorization summary.
2. Dashboard -> metrics, donut, monthly trend, budget bars.
3. Forecast tab -> actual vs predicted line, model comparison table.
4. Anomalies tab -> red dots + reason table (planted outliers show up).
5. Chat: "Why did I overspend in March?" -> open the Agent steps expander.
6. Low-confidence popup -> confirm -> "Retrain with my corrections" -> model update.
7. Chat: "Can I afford a 20000 Tk trip next month?" -> forecast + budget answer.

## Testing

```bash
pytest -q tests/            # SQL guard unit tests
python tests/test_questions.py   # 20-question agent evaluation
```

## Limitations and risks

- **No real bank data** - everything ships with synthetic data; the generator
  injects anomalies and duplicates so the detector has something to find.
- **Optional heavy deps** - Prophet, XGBoost, transformers, langgraph and the
  Claude API are all optional; graceful fallbacks keep the app running.
- **Single-user demo** - SQLite, no auth; not production hardening.
- **Currency** - formatted with the Taka sign; change `CURRENCY` in
  `config.py` for rupees/dollars.

## License

Educational project - free to use and modify for coursework and demos.
