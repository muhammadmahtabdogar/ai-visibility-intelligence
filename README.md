# AI Visibility Intelligence API

RESTful Flask API that registers a business profile, runs a **3-agent AI pipeline** to discover high-value AI-assistant queries in a competitive space, scores them with **real DataForSEO** search-volume / SERP visibility data, and produces actionable content recommendations.

Built for the *Python Developer Technical Assessment — Senior Engineer* (AI Visibility & Search Intelligence API).

---

## Quick start (< 5 minutes)

### No API keys? Use mock mode

This is a take-home — you can run and demo everything **without** OpenAI, Anthropic, or DataForSEO keys:

```bash
cp .env.example .env
# MOCK_EXTERNAL_APIS=true is already the default in .env.example

chmod +x setup.sh && ./setup.sh
source .venv/bin/activate
python run.py
```

Mock mode returns schema-valid agent outputs and deterministic SEO metrics so
`POST /profiles/{uuid}/run` works end-to-end. The response includes `"mock_mode": true`.

When you obtain keys later:

1. Set `MOCK_EXTERNAL_APIS=false`
2. Fill `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY`
3. Fill `DATAFORSEO_LOGIN` / `DATAFORSEO_PASSWORD` (free trial at [app.dataforseo.com](https://app.dataforseo.com/api-access))
4. If you only have OpenAI, set `RECOMMENDATION_MODEL=gpt-4o`

Mock mode also auto-enables if keys are left blank.

### Option A — Local setup script

```bash
cp .env.example .env
# Edit .env as needed

chmod +x setup.sh
./setup.sh
source .venv/bin/activate
python run.py
```

API listens on `http://localhost:5000`. Health check: `GET /health`.

### Option B — Docker Compose

```bash
cp .env.example .env   # MOCK_EXTERNAL_APIS=true works out of the box
docker compose up --build
```

---

## Required environment variables

See [`.env.example`](.env.example).

| Variable | Purpose |
|---|---|
| `MOCK_EXTERNAL_APIS` | `true` = no external keys needed (recommended for local demo) |
| `OPENAI_API_KEY` | Discovery + scoring (when not mocking) |
| `ANTHROPIC_API_KEY` | Recommendations via Claude (optional if using GPT for Agent 3) |
| `DATAFORSEO_LOGIN` / `DATAFORSEO_PASSWORD` | Real keyword volume + SERP visibility |
| `DATABASE_URL` | Defaults to SQLite `sqlite:///dev.db` |
| `SECRET_KEY` | Flask secret |

Defaults when not mocking:

- Discovery → `gpt-4o` (OpenAI)
- Scoring intent → `gpt-4o-mini` (OpenAI)
- Recommendations → `claude-sonnet-4-20250514` (Anthropic)

### DataForSEO notes

- Sign up at [app.dataforseo.com](https://app.dataforseo.com/api-access) (free trial credit available).
- For zero-cost structural testing without mocks, point `DATAFORSEO_BASE_URL` at the sandbox: `https://sandbox.dataforseo.com`.
- Live pipeline uses:
  - `POST /v3/dataforseo_labs/google/keyword_overview/live` — search volume, competition, keyword difficulty, search intent
  - `POST /v3/serp/google/organic/live/advanced` — live SERP to detect whether the target domain appears

---

## API endpoints

All responses are JSON. Auth is out of scope.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/profiles` | Register a business profile |
| `GET` | `/api/v1/profiles/{uuid}` | Profile + summary stats |
| `POST` | `/api/v1/profiles/{uuid}/run` | Run full 3-agent pipeline (sync, rate-limited) |
| `GET` | `/api/v1/profiles/{uuid}/runs/{run_uuid}` | Fetch pipeline run status (bonus) |
| `GET` | `/api/v1/profiles/{uuid}/queries` | List queries (`min_score`, `status`, pagination) |
| `GET` | `/api/v1/profiles/{uuid}/recommendations` | Content recommendations |
| `POST` | `/api/v1/queries/{uuid}/recheck` | Re-run Agent 2 on one query |

### Example flow

```bash
# 1. Register
curl -s -X POST http://localhost:5000/api/v1/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "Frase",
    "domain": "frase.io",
    "industry": "SEO Content Tools",
    "description": "AI-powered content briefs and SEO research",
    "competitors": ["surferseo.com", "marketmuse.com", "clearscope.io"]
  }'

# 2. Run pipeline (10–60s depending on providers)
curl -s -X POST http://localhost:5000/api/v1/profiles/<profile_uuid>/run

# 3. Inspect results
curl -s 'http://localhost:5000/api/v1/profiles/<profile_uuid>/queries?min_score=0.5'
curl -s http://localhost:5000/api/v1/profiles/<profile_uuid>/recommendations
```

Error responses are consistent:

```json
{ "error": { "code": "validation_error", "message": "...", "details": {} } }
```

---

## Architecture

```
POST /profiles/{uuid}/run
        │
        ▼
 PipelineOrchestrator
        │
        ├─► Agent 1  QueryDiscoveryAgent      (LLM → 12–18 queries)
        ├─► Agent 2  VisibilityScoringAgent   (DataForSEO + LLM intent)
        └─► Agent 3  ContentRecommendationAgent (LLM → 3–5 recs)
```

### Agent design rationale

| Agent | Responsibility | Model choice |
|---|---|---|
| **1 — Discovery** | Creative generation of commercially relevant AI-assistant questions | **GPT-4o** — strong at diverse, natural phrasing; JSON mode keeps output parseable |
| **2 — Scoring** | Real metrics + visibility; light intent enrichment | **DataForSEO** for volume/difficulty/SERP; **gpt-4o-mini** only for commercial-intent classification (cheap, structured) |
| **3 — Recommendations** | Actionable content briefs tied to gap queries | **Claude Sonnet** — typically stronger at careful, grounded writing advice; swap to GPT-4o via env if preferred |

Agents are independent classes in `app/agents/`. The orchestrator owns sequencing, persistence, token aggregation, and **partial-failure isolation** (Agent 2 continues if a single query’s SERP call fails).

### Prompt engineering

Each agent has:

1. A **system prompt** defining persona, constraints, and an explicit JSON schema
2. A **user prompt** with profile / query variable substitution
3. **Parse → Pydantic validate → retry once** with a repair instruction if JSON is malformed

Prompts live next to each agent (`SYSTEM_PROMPT` constants) so they are easy to review.

### Opportunity score formula

Score ∈ `[0.0, 1.0]`:

```
opportunity =
    0.35 * volume_norm
  + 0.25 * difficulty_gap
  + 0.30 * visibility_gap
  + 0.10 * commercial_intent
```

Where:

- `volume_norm = min(log10(volume+1) / log10(100001), 1)` — log-scaled so head terms don’t dominate
- `difficulty_gap = 1 - difficulty/100` — easier keywords score higher
- `visibility_gap = 1.0` if not visible; otherwise position-based residual gap (top-3 ≈ 0.05)
- `commercial_intent ∈ [0,1]` from LLM / DataForSEO intent / phrase heuristics

**Why these weights:** the product’s job is closing *gaps*, so absence (visibility) is weighted heavily; volume still matters but is compressed; difficulty keeps “impossible” keywords from looking like easy wins; commercial intent lightly boosts comparison / best-of queries that convert.

Implementation: `app/utils/scoring.py`.

### Schema decisions

| Model | Notes |
|---|---|
| `BusinessProfile` | UUID PK; competitors stored as JSON array (variable length, no join table needed at this scale) |
| `PipelineRun` | Tracks status, counts, tokens, `correlation_id` for structured logs |
| `DiscoveredQuery` | Denormalizes scoring fields onto the query row (one row per discovered query per run) + `visibility_status` for filtering |
| `ContentRecommendation` | FK to both profile and target query; keywords as JSON |

Migrations via Flask-Migrate / Alembic (`flask db upgrade`).

---

## Project layout

```
ai-visibility-api/
├── app/
│   ├── __init__.py          # create_app()
│   ├── config.py
│   ├── extensions.py
│   ├── models/
│   ├── agents/              # discovery, scoring, recommendation
│   ├── api/                 # Flask blueprints
│   ├── services/            # pipeline orchestrator + DataForSEO client
│   ├── schemas/             # Pydantic validation
│   └── utils/               # scoring formula, JSON parse, errors, logging
├── tests/
├── migrations/
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── setup.sh
└── README.md
```

---

## Testing

```bash
source .venv/bin/activate
pytest -q
```

Tests mock LLM and DataForSEO clients — no live API keys required for CI.

---

## Bonus features included

- Rate limiting on `POST .../run` (`PIPELINE_RATELIMIT`, default `5 per minute`)
- Pydantic request + LLM-output validation
- Structured JSON logging with `correlation_id` per pipeline run
- Docker Compose setup
- Unit tests for agents + opportunity score
- Pipeline run status endpoint (ready for async polling if you later add Celery)

**Not implemented (intentionally):** full async/Celery background jobs — sync is acceptable per the brief; the run-status endpoint is in place so async is a small follow-up.

---

## Tradeoffs

1. **SERP as AI-visibility proxy.** True ChatGPT/Claude citation APIs are limited/expensive. Live Google organic SERP (+ AI Overview when present) via DataForSEO is the most practical *real* visibility signal that meets the “no fake metrics” requirement.
2. **Synchronous pipeline.** Simpler to operate and review; long-running requests may hit proxies — raise gunicorn `--timeout` (set to 180s in Docker).
3. **SQLite by default.** Fine for assessment / local demo; swap `DATABASE_URL` to Postgres for concurrent production use.
4. **Keyword overview truncation.** Long natural-language questions are mapped to shorter `seed_keyword`s for Google Ads volume lookup; volume for conversational queries will often be approximate.

---

## AI tooling note

This project was implemented with **Cursor** (AI coding assistant) for scaffolding, boilerplate, and iterative refinement. Architecture choices (agent separation, DataForSEO integration, opportunity formula, model selection) were made deliberately against the assessment rubric.

---

## License

Confidential assessment submission — internal use only.
