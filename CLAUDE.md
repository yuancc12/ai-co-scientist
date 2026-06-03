# Open AI Co-Scientist — Codebase Overview

> Read this file first before touching any code. It covers architecture, data flow, key design decisions, and the feature roadmap.

---

## What This Project Is

An open-source implementation of Google's AI Co-Scientist system. Given a research goal, it iteratively generates, reviews, ranks, and evolves research hypotheses using a **multi-agent pipeline** backed by LLMs via the **OpenRouter API**. The UI is a **Gradio web app** (`app.py`). A live HF Spaces demo exists at `https://huggingface.co/spaces/liaoch/open-ai-co-scientist`.

---

## File Map

```
open-ai-co-scientist-main/
├── app.py                    # Gradio UI entry point — wires UI to agents
├── config.yaml               # Default runtime config (model, temperatures, k-factors)
├── requirements.txt          # Python deps
├── app/
│   ├── config.py             # Loads config.yaml into a dict at import time
│   ├── models.py             # Data classes: Hypothesis, ResearchGoal, ContextMemory + Pydantic schemas
│   ├── agents.py             # All agent classes + SupervisorAgent.run_cycle()
│   ├── utils.py              # call_llm(), similarity_score(), ID gen, env detection
│   └── tools/
│       ├── arxiv_search.py   # ArxivSearchTool — wraps arxiv Python client
│       ├── neo4j_graphrag.py # Neo4jGraphRAG — Neo4j connector for GraphRAG (built, NOT yet wired)
│       ├── sqlserver_db.py   # SQLServerDB — SQL Server CRUD connector (built, NOT yet wired)
│       └── db_sync.py        # sync_pending_hypotheses() — SQL Server → Neo4j sync (built, NOT yet wired)
├── docs/
│   ├── TODO.md               # Prioritized feature roadmap (10 items)
│   ├── sql_schema.sql        # SQL Server DDL — all 13 tables, run once in SSMS to create schema
│   └── *.md                  # Planning docs, SOTA notes, deployment guides
├── results/                  # Auto-created; timestamped run logs written here
└── graph_visualizer.py       # Standalone vis.js graph helper (not called by main flow)
```

---

## Core Data Models (`app/models.py`)

| Class | Purpose |
|---|---|
| `Hypothesis` | Single hypothesis: `hypothesis_id`, `title`, `text`, `novelty_review`, `feasibility_review`, `elo_score` (init 1200), `is_active`, `parent_ids` |
| `ResearchGoal` | Carries user settings: `description`, `llm_model`, `num_hypotheses`, `generation_temperature`, `reflection_temperature`, `elo_k_factor`, `top_k_hypotheses`. Falls back to `config.yaml` defaults if not set. |
| `ContextMemory` | In-memory session store: `hypotheses` dict, `tournament_results` list, `meta_review_feedback` list, `iteration_number` |

---

## Agent Pipeline — One Cycle (`SupervisorAgent.run_cycle`)

Each button click runs **one full cycle** in this order:

```
1. GenerationAgent      → LLM produces N new hypotheses (JSON array with title+text)
2. ReflectionAgent      → LLM reviews each hypothesis → novelty/feasibility (HIGH/MEDIUM/LOW) + references
3. RankingAgent         → Round-robin pairwise Elo tournament (ranking1)
4. EvolutionAgent       → Combines top-K by Elo into a new "Combined" hypothesis
   4a. ReflectionAgent  → Reviews evolved hypothesis (reflection_evolved)
5. RankingAgent         → Second tournament including evolved hypothesis (ranking2)
6. ProximityAgent       → Cosine similarity graph between all active hypotheses (sentence-transformers)
7. MetaReviewAgent      → Summarises top-3, generates critique + next-step suggestions
```

`cycle_details` dict returned has `steps` key with per-step data and `meta_review`.

---

## LLM Integration (`app/utils.py`)

- **Provider:** OpenRouter (`https://openrouter.ai/api/v1`)
- **Auth:** `OPENROUTER_API_KEY` env variable — **required**
- **Client:** `openai.OpenAI` with `base_url` pointing to OpenRouter
- **Model source:** `config.yaml → llm_model` (default: `google/gemini-2.0-flash-exp:free`)
- **Retry logic:** 3 attempts with exponential backoff; 401 → immediate hard error
- **Temperature:** passed per-call; generation uses 0.7, reflection uses 0.5 by default

### Similarity Scoring
Uses `sentence-transformers` (`all-MiniLM-L6-v2`) for embedding-based cosine similarity. Model is a lazy singleton loaded on first call. Edges shown in vis.js only when similarity > 0.2.

---

## Gradio UI (`app.py`)

- **Single button** "Run Cycle" calls `run_full_cycle()` which calls `set_research_goal()` then `run_cycle()` sequentially.
- `fetch_available_models()` hits OpenRouter REST API on startup; filters to `:free` models if running on HF Spaces (detected via `SPACE_ID` env var).
- Results rendered as raw HTML with `<details>` collapsible sections per step.
- arXiv search runs after each cycle via `ArxivSearchTool` (5 papers, sorted by relevance).
- Run logs saved to `results/app_log_<timestamp>.txt`.

### Global state (module-level in app.py)
```python
global_context = ContextMemory()   # reset on each new research goal
supervisor = SupervisorAgent()
current_research_goal: Optional[ResearchGoal]
available_models: List[str]
```

---

## Configuration (`config.yaml`)

```yaml
openrouter_base_url: "https://openrouter.ai/api/v1"
llm_model: "google/gemini-2.0-flash-exp:free"
num_hypotheses: 6
elo_k_factor: 32
top_k_hypotheses: 2
step_temperatures:
  generation: 0.7
  reflection: 0.5
```

All values are UI-overridable via Advanced Settings sliders.

---

## Elo Ranking Details

- Initial score: **1200** for all hypotheses
- Winner determined by `novelty_review` + `feasibility_review` score (HIGH=3, MEDIUM=2, LOW=1); ties broken randomly
- Elo update formula: standard chess formula with configurable K-factor (default 32)

---

## ArXiv Tool (`app/tools/arxiv_search.py`)

`ArxivSearchTool` wraps the `arxiv` Python client. Key methods:
- `search_papers(query, max_results, categories, sort_by)`
- `search_recent_papers(query, days_back)` — date-filtered
- `search_by_author(author_name)`
- `get_paper_details(arxiv_id)`
- `analyze_research_trends(query, days_back)` — category/author frequency analysis

---

## Persistence Layer (built, not yet integrated)

Three modules exist under `app/tools/` but are **not yet called from `app.py`**. Next integration point is `set_research_goal()` and `run_full_cycle()`.

### Architecture
```
SQL Server (source of truth) ──► db_sync.py ──► Neo4j GraphRAG (search layer)
                                                       ↓
                                          retrieve_context_for_goal()
                                                       ↓
                                             GenerationAgent prompt
```

### SQL Server (`sqlserver_db.py`)
- 13 tables defined in `docs/sql_schema.sql` — run once in SSMS
- Singleton via `get_db()`; call `db.connect()` after `load_dotenv()`
- Key methods: `save_research_goal()`, `save_hypothesis()`, `save_all_hypotheses()`, `start_cycle()`, `complete_cycle()`, `save_meta_review()`
- `synced_to_neo4j` flag on `Hypotheses` table tracks what hasn't been pushed to Neo4j yet

### Neo4j GraphRAG (`neo4j_graphrag.py`)
- Singleton via `get_graphrag()`
- Key method: `retrieve_context_for_goal(research_goal, top_k=5)` → returns `{similar_hypotheses, related_concepts}`
- Vector index name: `hypothesis_embeddings` (384 dims, cosine) — create once in Neo4j Browser (see file header)
- Falls back to keyword search if vector index is absent

### Sync (`db_sync.py`)
- `sync_pending_hypotheses()` — pulls `synced_to_neo4j=0` rows from SQL Server, pushes to Neo4j, marks as synced
- `sync_status()` — health check for both databases combined

### Required `.env` variables
```
# SQL Server
SQLSERVER_SERVER=localhost\SQLEXPRESS
SQLSERVER_DATABASE=co_scientist
SQLSERVER_USERNAME=co_scientist_user
SQLSERVER_PASSWORD=your_password
SQLSERVER_DRIVER=ODBC Driver 18 for SQL Server

# Neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

---

## Deployment

- **Local:** `python app.py` or `make run`; needs `OPENROUTER_API_KEY`
- **HF Spaces:** Gradio SDK; set `OPENROUTER_API_KEY` as a Space secret; model list auto-filtered to free tier
- Listens on `0.0.0.0:7860`

---

## Feature Roadmap (from `docs/TODO.md`)

Priority order:
1. **Persistent storage** — ⚠️ modules built (`sqlserver_db.py`, `neo4j_graphrag.py`, `db_sync.py`), schema deployed; **next step: wire into `set_research_goal()` and `run_full_cycle()` in `app.py`**
2. **MCP integration** — standardised tool use for external APIs
3. **Enhanced validation** — PubMed, patent DBs via MCP
4. **Market/impact assessment agent**
5. **User feedback & weighted ranking**
6. **Experimental design agent**
7. **RAG over user-supplied literature corpus**
8. **Advanced visualisation** (graph clustering, metric trends)
9. **Structured input / constraints**
10. **Advanced evolution strategies** (LLM-driven mutation, varied crossover)

---

## Known Quirks / Gotchas

- `call_llm()` in `utils.py` always reads `llm_model` from `config.yaml` — the per-request model from `ResearchGoal.llm_model` is **not forwarded** to `call_llm`. The UI model selector currently has no effect unless you change `config.yaml`.
- `combine_hypotheses()` in `agents.py` does simple string concatenation, not an LLM call. Evolution is deterministic.
- `MetaReviewAgent` does **not** call the LLM — it generates critique and next-steps from hard-coded logic based on review scores.
- `format_cycle_results` in `app.py` contains `assert` statements that will crash production on malformed LLM responses.
- HF Spaces free-tier rate limits can cause cycles to return zero hypotheses; users are warned to retry.
- `sqlserver_db.py`, `neo4j_graphrag.py`, `db_sync.py` are **fully built but not called anywhere** — they are standalone modules waiting to be wired into `app.py`. Do not assume they are active.
- Both DB connectors use lazy singletons (`get_db()`, `get_graphrag()`). `load_dotenv()` must be called before the first `connect()` or env vars won't be read.

---

## Claude Code Usage (for AI assistants)

- Run the app with `/run` or `python app.py`; UI is at `http://localhost:7860`
- Use `/code-review` after each change to catch regressions
- Use `/security-review` before any commit touching `.env` handling or LLM calls
- The key entry points to modify are `app.py` (UI wiring) and `app/agents.py` (pipeline logic)
- See `Skill.md` for a full list of available slash commands and the recommended dev workflow
- **Next priority task**: wire `sqlserver_db.py` / `neo4j_graphrag.py` / `db_sync.py` into `set_research_goal()` and `run_full_cycle()` in `app.py`
