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

## Status

Work in progress - architecture, agent design and evaluation sections are being added under
`docs/` while the modules land commit by commit.
