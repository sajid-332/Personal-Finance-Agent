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
   duplicate check. Every flag carries a plain-language reason. Flags are
   review signals, not proof of fraud; money-in rows are never scanned.
6. **Chat** - questions enter the plan-act-reflect loop. The planner picks at
   most 5 tool calls and never re-calls a tool that just failed; the composer
   may only use numbers that appear in tool observations
   (anti-hallucination rule). Every interaction is logged to `agent_logs`.
7. **Affordability** - "Can I afford ...?" runs the read-only
   `estimate_affordability` tool (forecast + income - purchase). Budgets are
   only written by the explicit `create_budget` request.
8. **Import** - uploads go through the idempotent importer: a file
   fingerprint rejects exact re-uploads and a per-row overlap check
   (`date, description, amount` + in-file occurrence index) makes partial
   re-downloads safe. Identical rows repeated inside one file are stored and
   flagged for review, never silently dropped.

## Amount sign convention

`amount > 0` is money out (expense); `amount < 0` is money in (salary
credit or refund). Spending totals, forecasts and anomaly scans use expenses
only; salary-like rows carry the special `Income` category. All dashboard
totals carry an explicit period label so multi-month and single-month
numbers are never compared silently.

## Evaluation honesty

- Categorization is evaluated with a **merchant-grouped holdout** (no
  description appears in both train and test) plus a time-based split;
  per-category precision/recall/F1 and dataset sizes are printed with the
  number of shared merchants (0 for the grouped split).
- Forecast evaluation uses the **same anomaly filter as production**, is
  compared against a naive baseline per category, excludes zero-actual
  months from MAPE (noted), and names the actual engine (`sklearn-gbr`
  when xgboost is missing).
- Anomaly evaluation reports **false positives and false negatives
  separately** for oversized-amount and duplicate anomalies.
- Every report carries the caveat: synthetic benchmarks, not guarantees for
  real bank data.

## Privacy and deployment posture

- Claude mode is doubly opt-in (`ANTHROPIC_API_KEY` **and**
  `FINANCE_AGENT_ENABLE_LLM=1`); without it the agent is fully offline. When
  enabled the UI discloses that questions and observations (descriptions,
  amounts) are sent to Anthropic.
- The app is a single-user local demo: one SQLite file, no auth, no
  concurrency hardening. Tests redirect the database and models directory
  with `FINANCE_AGENT_DB_PATH` / `FINANCE_AGENT_MODELS_DIR`.

## Safety and failure modes

| Risk                         | Mitigation                                                   |
| ---------------------------- | ------------------------------------------------------------ |
| LLM invents numbers          | Answers composed from tool payloads; rules agent as fallback |
| LLM sends private data       | Claude off unless both env flags are set; UI disclosure      |
| SQL injection / writes       | SELECT-only guard: keyword blocklist, allow-listed tables, row cap |
| Import duplicates            | Fingerprint + row-overlap idempotent importer                |
| Affordability mutating budgets| Read-only estimate tool; budgets only via explicit request   |
| Conflicting corrections      | Append-only history; training uses the newest label per key  |
| DistilBERT slow / unavailable| Optional import with automatic TF-IDF fallback               |
| Prophet / xgboost heavy deps | Optional imports; sklearn GBR and naive-mean fallbacks       |
| Agent loops forever          | Hard cap of 5 tool calls per question                        |
| Real bank data unavailable   | Synthetic generator + four reproducible demo datasets        |
| Tests touching user data     | Temp databases via FINANCE_AGENT_DB_PATH / use_db context    |
