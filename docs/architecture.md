# Architecture

## System diagram

```mermaid
flowchart LR
    subgraph UI["Streamlit UI"]
        S["Sidebar: upload / filters / income / retrain"]
        D["Dashboard"]
        F["Forecast"]
        A["Anomalies"]
        C["Chat"]
    end

    subgraph Agent["Agent loop (LangGraph or plain loop)"]
        P["Plan<br/>(Claude or rules)"] --> T["Act: one tool call"]
        T --> R["Reflect: enough evidence?"]
        R -->|more info needed| P
        R -->|done / max 5 calls| AN["Answer<br/>(numbers from tools only)"]
    end

    subgraph Tools
        SQL["run_sql_query<br/>(SELECT-only guard)"]
        CAT["categorize_transactions"]
        FC["forecast_spending"]
        ANO["detect_anomalies"]
        BUD["create_budget"]
        CONF["ask_user_confirmation"]
    end

    subgraph ML
        CLF["TF-IDF + LogReg<br/>(DistilBERT optional)"]
        FOR["Prophet vs XGBoost<br/>(walk-forward pick)"]
        ISO["Isolation Forest<br/>+ z-score + duplicates"]
    end

    DB[("SQLite:<br/>transactions, corrections,<br/>budgets, agent_logs")]

    UI --> Agent --> Tools --> ML
    Tools --> DB
    ML --> DB
    C -.low confidence.-> CONF
    CONF -.user answer = correction.-> DB
    DB -.retrain.-> CLF
```

## Data flow

1. **Ingest** - a bank CSV (or the synthetic generator) is loaded into the
   `transactions` table with `category = NULL`.
2. **Categorize** - the TF-IDF + Logistic Regression pipeline predicts a
   category and confidence for every row. Confidence >= 70% is stored as
   confirmed; lower rows surface in the "Needs your confirmation" panel.
3. **Human-in-the-loop** - each confirmation writes to `corrections` and
   flips the row to confirmed. The next retrain folds corrections into the
   training set ("confirmation before vs after" is a report experiment).
4. **Forecast** - monthly totals per category feed both Prophet and XGBoost;
   walk-forward MAPE/RMSE on the last 3 months selects the winner, which
   produces the next-month point estimate and interval.
5. **Anomalies** - Isolation Forest over (amount, per-category z-score,
   weekday, merchant frequency) plus a z-score baseline and a 24-hour
   duplicate check. Every flag carries a plain-language reason.
6. **Chat** - questions enter the plan-act-reflect loop. The planner picks at
   most 5 tool calls; the composer may only use numbers that appear in tool
   observations (anti-hallucination rule). Every interaction is logged to
   `agent_logs` for the evaluation report.

## Safety and failure modes

| Risk                         | Mitigation                                                   |
| ---------------------------- | ------------------------------------------------------------ |
| LLM invents numbers          | Answers composed from tool payloads; rules agent as fallback |
| SQL injection / writes       | SELECT-only guard: keyword blocklist, allow-listed tables, row cap |
| DistilBERT slow / unavailable| Optional import with automatic TF-IDF fallback               |
| Prophet / xgboost heavy deps | Optional imports; sklearn GBR and naive-mean fallbacks       |
| Agent loops forever          | Hard cap of 5 tool calls per question                        |
| Real bank data unavailable   | Synthetic generator with seasonality + injected anomalies    |
