# Architecture

```mermaid
flowchart TB
    subgraph Ingestion["1 · Data Engineering"]
        A[Public dataset / synthetic fallback] -->|ingest + Pandera validation + quality checks| B[Raw parquet]
        A --> D[(SQLite / PostgreSQL)]
    end

    subgraph Features["2 · Feature Engineering"]
        B --> E[Elo · Form · Goals<br/>Rest days · Home advantage]
        E --> F[features.parquet]
    end

    subgraph Training["3 · ML + MLOps"]
        F --> G[Baselines -> XGBoost + Dixon-Coles Poisson]
        G -->|params/metrics| H[(MLflow)]
        G --> J{Beats Elo, and at most 0.002<br/>worse than production?}
        J -->|yes| I[Production model]
    end

    subgraph Serving["4 · Serving"]
        I --> K[FastAPI<br/>/predict /simulate /explain]
        K -->|log match predictions| D
        K --> L[AI Match Analyst<br/>RAG + Claude]
    end

    subgraph Product["5 · Product + Observability"]
        I --> M[Streamlit Dashboard]
        F --> N[PSI drift]
        D --> P[Predicted vs actual]
        N --> M
        P --> M
    end

    O[GitHub Actions: lint · test · scheduled retrain] -.-> Training
```

**Data flow:** `download → validated raw parquet → features → model → bundle → API / dashboard`.
Predictions from `/predict/match` are logged to the database. Monitoring can score them
against real results once those are filled in, but nothing fills them in automatically yet.
