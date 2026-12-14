<div align="center">

# 🧩 RAG Business Model Canvas Generator

**Generate, analyze, and validate Business Model Canvases anchored in a curated model base — with deterministic grounding validation and auditable traceability.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)](https://github.com/facebookresearch/faiss)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek%20%2B%20OpenAI%20Embeddings-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tests](https://img.shields.io/badge/tests-pytest-2ea44f)](#-tests)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**Author:** [Andrés Lage](https://github.com/tshapedconsultant) · **GitHub:** [@tshapedconsultant](https://github.com/tshapedconsultant) · **License:** [Apache-2.0](LICENSE)

</div>

---

A **RAG (Retrieval-Augmented Generation)** system that answers questions about business models, generates new **Business Model Canvas (BMC)** drafts from the most similar curated models, and **flags and identifies items with insufficient grounding evidence, enabling review before approval and persistence**.

> 🎯 **DB-first:** generation is always anchored in the knowledge base (**34 BMC models** + **FAISS**). Web search is a **safety net** for unanchored items and company-existence checks — never the primary generation source.
>
> This README does **not** claim the system is free of hallucinations. It claims grounding validation that flags and identifies items with insufficient grounding evidence, enabling review before approval and persistence.

Spanish copy: [README.es.md](README.es.md).

---

## 📑 Table of contents

- [Features](#-features)
- [Screenshots](#-screenshots)
- [Quick demo](#-quick-demo)
- [Architecture](#-architecture)
- [Project structure](#-project-structure)
- [Query flow](#-query-flow)
- [Grounding validation layers](#-grounding-validation-layers)
- [Install](#-install)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [REST API](#-rest-api)
- [Tests](#-tests)
- [Docker / Cloud Run](#-docker--cloud-run)
- [Query types](#-query-types)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

| Capability | Description |
|-----------|-------------|
| 🗄️ **DB-first RAG** | Generation anchored in the top-k most similar curated models (FAISS, deduplicated) |
| 🧭 **Intent classification** | Information / Advisory / Generation via `query_classifier.py` |
| 📦 **Structured JSON context** | The LLM receives BMC blocks per model, not a flat blob |
| 🔬 **Block-aware semantic validation** | Embedding cosine similarity, preferring the **same block** in context |
| 🌐 **Web verification (safety net)** | Company existence pre-check + `verify_claim()` for `[NO SOURCE]` items |
| 🎨 **Interactive canvas** | 9 editable BMC blocks with ✅ 🌐 🔶 ⚠️ ❓ markers and a dynamic header |
| 👥 **Per-session state** | `gr.State()` in the browser + `session_id` persisted in SQLite |
| 💾 **Anti-duplicate persistence** | Saves approved models to JSONL + FAISS; rejects duplicate `instruction` |
| 📦 **Evidence pack** | `GET /export-evidence/{session_id}` — integrity-checkable pack (grounding score + sources + SHA-256). The hash checks integrity; it is not a digital signature |
| 🔗 **Hash-chained audit log** | SQLite (`audit_events`) with SHA-256 + Jira (dry-run) / Rekor / S3 anchors |
| 🛡️ **Rate limit + API key** | REST and Gradio: `X-API-Key` / Bearer if `API_ACCESS_TOKEN` is set; cap per IP/key |

---

## 📸 Screenshots

<div align="center">

| Information query (McDonald's) | BMC generation (AI consulting) |
|:---:|:---:|
| <img src="docs/images/bmc2.png" alt="RAG Q&A — McDonald's business model analysis" width="420"> | <img src="docs/images/bmc1.png" alt="Business Model Canvas generation for a boutique AI consulting firm" width="420"> |

*Gradio UI: provider selection (DeepSeek / OpenAI), top-k context, grounded answer, interactive BMC canvas.*

</div>

---

## 🚀 Quick demo

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
python -m venv venv && venv\Scripts\activate     # Windows
pip install -r requirements.txt
copy .env.example .env                            # add your API keys
python app.py                                     # http://127.0.0.1:8080
```

In the UI:

```
What is Deloitte's business model?      → analysis anchored in the DB
How can I monetize a fintech app?       → recommendations (advisory)
Create a BMC for an AI fitness coach    → creative BMC (generation)
```

---

## 🏗️ Architecture

```
┌───────────────────────────────────────────────────────────────────┐
│            app.py → uvicorn → FastAPI (api.py) + Gradio on "/"     │
└──────────────┬─────────────────────────────────┬──────────────────┘
               │ REST                            │ UI
               ▼                                 ▼
       ┌────────────────┐               ┌────────────────┐
       │     api.py     │               │  gradio_ui.py  │
       │ search/save/   │               │ gr.State() +   │
       │ evidence/audit │               │ BMC canvas     │
       └───────┬────────┘               └───────┬────────┘
               │                                │
               └────────────┬───────────────────┘
                            ▼
                   ┌────────────────┐
                   │ rag_service.py │
                   │  (RAG logic)   │
                   └───────┬────────┘
                           ├── audit_store.py / audit_anchor.py  (SQLite + Jira/Rekor/S3)
                           ├── evidence_pack.py                  (integrity-checkable JSON + SHA-256)
                           ├── security.py / settings.py         (token, rate limit, env)
                           ├── persist_lock.py                   (JSONL/FAISS write lock)
                           ├── api_config.py                     (DeepSeek + OpenAI)
                           ├── context_builder.py                (JSON context)
                           ├── prompt_config.py                  (prompts by intent)
                           ├── query_classifier.py               (information/advisory/generation)
                           ├── web_search_service.py             (verify_claim + company)
                           ├── bmc_parser.py                     (parse/normalize)
                           └── bmc_validator.py                  (flags items with weak grounding)
```

### DB-first principle

| Phase | Source |
|------|--------|
| **Generation** | Only `business-models-json.txt` (top-k similar models) |
| **Validation** | Semantic similarity item ↔ DB context (block-aware) |
| **Web verification** | Safety net: company existence + unanchored items |

### Layering

| Layer | Module | Responsibility |
|------|--------|----------------|
| **Entry** | `app.py` | Boot: services + uvicorn + FastAPI + optional Gradio |
| **API** | `api.py` | `/search_and_answer`, `/save-canvas`, `/export-evidence`, `/audit`, `/health` |
| **Audit** | `audit_store.py` + `audit_anchor.py` | SQLite sessions, hash-chain, Jira/Rekor/S3 anchors |
| **Evidence** | `evidence_pack.py` | Integrity-checkable pack: canonical JSON + SHA-256 |
| **Security** | `security.py` + `settings.py` | API key, Gradio gate, rate limit, env |
| **UI** | `gradio_ui.py` | Gradio components, handlers, `gr.State()` |
| **Application** | `RAGApplication` | Orchestration: search → LLM → validation → SQLite |
| **Services** | `RAGService`, `LLMService`, `VectorStoreService` | LLM, embeddings, FAISS |
| **BMC domain** | `bmc_parser.py` | Parse, 2–5 item normalize, documents |
| **Validation** | `bmc_validator.py` | Semantic grounding score + optional web re-check |
| **Context** | `context_builder.py` | JSON serialization of retrieved models |
| **Prompts** | `prompt_config.py` | System instructions + templates by query type |
| **Classification** | `query_classifier.py` | Intent detection |
| **Config** | `api_config.py` + `settings.py` | LLM/embeddings + env (token, store, anchors) |

---

## 📁 Project structure

```
ragbmc_space/
├── app.py                    # Entry (FastAPI + optional Gradio)
├── api.py                    # REST: search, evidence export, canvas save, audit
├── audit_store.py            # SQLite sessions + hash-chain
├── audit_anchor.py           # External Jira / Rekor / S3 anchors
├── evidence_pack.py          # Integrity-checkable evidence pack (JSON + SHA-256)
├── security.py               # Rate limit per IP/API key + REST/Gradio token
├── settings.py               # Environment variables
├── persist_lock.py           # Thread + file lock for JSONL/FAISS writes
├── gradio_ui.py              # Gradio UI + interactive canvas
├── rag_service.py            # RAG logic, semantic scorer, RAGApplication
├── bmc_parser.py             # BMC parser (no LangChain dependency)
├── bmc_validator.py          # Grounding validation + grounding score
├── context_builder.py        # Structured JSON context for prompts
├── prompt_config.py          # Prompts by query type
├── query_classifier.py       # Intent classifier
├── api_config.py             # LLM/embedding provider config
├── web_search_service.py     # Company check + verify_claim (DuckDuckGo)
├── business-models-json.txt  # JSONL database — 34 models (tracked)
├── faiss_index/              # Vector index (built at startup, gitignored)
├── data/                     # Audit SQLite (gitignored)
├── tests/                    # pytest suite (incl. test_e2e.py)
├── docs/
│   ├── ARCHITECTURE.md       # Module-level technical reference
│   └── images/               # Screenshots (README)
├── .env.example              # Environment template
├── Dockerfile                # Cloud Run / Docker image
├── LICENSE                   # Apache-2.0 — Andrés Lage
└── requirements.txt
```

---

## 🔄 Query flow

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI / Gradio
    participant R as RAGApplication
    participant W as WebSearch
    participant F as FAISS
    participant L as LLM
    participant E as Embeddings
    participant V as bmc_validator
    participant S as audit_store

    U->>A: Query (UI or POST /search_and_answer)
    A->>R: search_and_answer()
    R->>W: company-existence pre-check
    R->>F: similarity_search_unique (top-k DB, deduped)
    R->>R: build_structured_bmc_context (JSON)
    R->>L: anchored prompt + JSON context
    L-->>R: markdown response
    R->>E: embed batch (context + generated items)
    R->>V: validate_bmc_output (block-aware scorer)
    opt Item [NO SOURCE]
        V->>W: verify_claim
    end
    R->>S: save_query_session (hash-chain + anchors)
    R-->>A: answer + session_id
    A-->>U: Answer + Canvas / REST JSON
```

1. **Sanitize** user input.
2. **Company pre-check** — if a name is detected and not in the DB, existence is verified on the web.
3. **Classify** the query (information / advisory / generation).
4. **Retrieve** the **top-k unique** most similar models (default: 5), with an enriched query (`company_name` + industry hints).
5. **JSON context** with BMC blocks per reference model.
6. **Generate** by adapting patterns from retrieved models (block-by-block).
7. **Block-aware semantic validation** of each item (cosine similarity vs. the same block in context).
8. Optional **web re-check** of items tagged `[NO SOURCE]`.
9. **Persist** in SQLite (`query.answered`) + `session_id`. Gradio paints the canvas via `gr.State()`; REST returns JSON.

---

## 🛡️ Grounding validation layers

These layers reduce unanchored invention and leave an audit trail. They do **not** certify that output is hallucination-free.

### Layer 1 — Anchored prompts (`prompt_config.py`)

`GROUNDING_INSTRUCTION` is injected into all three prompt types:

- Each item must be traceable to the **same BMC block** of the reference models.
- Reuse the models' own wording; avoid vague marketing language.
- Short, specific items (noun phrases); use `[INFERRED]` sparingly **and cite the closest model**.
- **Do not** invent unsourced figures.
- After each item, `[Model #X]` with the `model_id` from the context JSON.

### `[Model #N]` citations

Extra layer (does not replace semantic similarity or filler/number checks):

- Context JSON exposes 1-based `model_id` and `citation_format`.
- The RAG path calls `validate_bmc_output(..., require_citations=True, reference_model_count=k)`.
- Missing citation (including on `[INFERRED]`) → `[NO_CITATION]`. Out-of-range citation → `[INVALID_CITATION]`. One count per item (does not also add `[NO SOURCE]`).
- Older unit tests keep `require_citations=False`. The canvas and JSONL strip `[Model #N]` when displaying/saving.

### Constraint-based generation

Generation (and predictions for unknown companies) receives an **AVAILABLE ITEMS BY BLOCK** list from retrieved context. The LLM may only recombine 2–5 items from those lists; any new item must be tagged `[INFERRED]`. `GENERIC_FILLER` phrases are injected as a negative constraint and the validator still tags them `[GENERIC]`.

### Layer 2 — Post-LLM validation (`bmc_validator.py`)

| Check | What it detects |
|-------|-----------------|
| **`[Model #N]` citations** (RAG path, `require_citations=True`) | Item without a citation or with an id outside top-k |
| **Block-aware semantic similarity** (embeddings) | Item not anchored to retrieved DB context |
| `GENERIC_FILLER` | "innovative solutions", "world-class service", "competitive pricing", … |
| `FABRICATED_NUMBER_RE` | "$500M", "50+ countries", "25% market share", "10 million users" |

**Confidence thresholds:**

| Result | Confidence | Marker |
|-----------|-----------|--------|
| Grounded | `≥ 0.48` | ✅ |
| Inferred | `0.32 – 0.48` | 🔶 |
| No source | `< 0.32` | ⚠️ `[NO SOURCE]` |

> A canvas is `is_reliable` when **grounding score ≥ 60 %** *and* the validator counts **0 unanchored items** (`hallucination_count == 0`). That field is a validator metric, not a claim that the system cannot invent.

### Layer 3 — Visual feedback (`gradio_ui.py`)

| Icon | Meaning |
|-------|---------|
| ✅ | Grounded in DB context |
| 🌐 | Confirmed via web search |
| 🔶 | Inferred (partial confidence) |
| ⚠️ | No verifiable source |
| ❓ | Unknown state |

---

## 📦 Install

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env       # edit with your API keys (`copy` on Windows)
python app.py              # builds faiss_index/ on first start
```

> 📖 Step-by-step: [QUICK_START.md](QUICK_START.md).

---

## ⚙️ Configuration

### Environment variables (`.env`)

| Variable | Required | Default | Description |
|----------|-----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | — | Embeddings (`text-embedding-3-small`) + fallback LLM |
| `DEEPSEEK_API_KEY` | ⭐ Recommended | — | Primary generation LLM (cheaper) |
| `PORT` | No | `8080` | HTTP port (Cloud Run injects it) |
| `GRADIO_SERVER_NAME` | No | `127.0.0.1` | Bind host. `Dockerfile` sets `0.0.0.0` |
| `API_ACCESS_TOKEN` | ⭐ In public | — | If set, REST **and Gradio** require `X-API-Key`, `X-API-Token`, `Authorization: Bearer`, or HTTP Basic. Empty = local demo |
| `ENABLE_GRADIO_UI` | No | `true` | Set `false` for API-only Cloud Run (`/` is then 404) |
| `GRADIO_USERNAME` | If UI + token | `api` | HTTP Basic user for Gradio |
| `GRADIO_PASSWORD` | If UI + token | token | HTTP Basic password; defaults to `API_ACCESS_TOKEN` |
| `ALLOW_CANVAS_PERSISTENCE` | No | `true` | `false` on public/multi-instance hosts blocks canvas save to JSONL/FAISS (403). Queries still write sessions and audit events to SQLite |
| `API_RATE_LIMIT_PER_MINUTE` | No | `60` | Cap per IP (and per API key if sent). REST and Gradio search/save |
| `TRUSTED_PROXIES` | No | — | Comma-separated CIDRs; only then is `X-Forwarded-For` trusted (e.g. Cloud Run) |
| `DATA_STORE` | No | `data/ragbmc.sqlite` | SQLite sessions + hash-chain. `:memory:` in tests |
| `AUDIT_ANCHOR_SINKS` | No | `jira` | `jira`, `rekor`, `s3` (comma-separated). Jira is dry-run by default |

Optional anchors (see [`.env.example`](.env.example)): `JIRA_AUDIT_DRY_RUN`, `JIRA_BASE_URL`, `JIRA_AUDIT_ISSUE_KEY`, `JIRA_EMAIL`, `JIRA_API_TOKEN`, `AUDIT_REKOR_ENABLED`, `AUDIT_REKOR_URL`, `AUDIT_ANCHOR_S3_BUCKET`, `AUDIT_ANCHOR_S3_PREFIX`, `AUDIT_ANCHOR_S3_OBJECT_LOCK_MODE`, `AWS_*`.

> 🔒 **Never** commit `.env` or `variables.env`. Use `.env.example` as the template.
>
> 🌐 **Safe bind by default:** locally the server listens on `127.0.0.1` only. In containers, `Dockerfile` sets `GRADIO_SERVER_NAME=0.0.0.0` so Docker / Cloud Run can route traffic.

If both keys are present, the app prefers **DeepSeek + OpenAI Embeddings**. If only `OPENAI_API_KEY` is set, it uses **gpt-5-mini** as the LLM and **text-embedding-3-small** for embeddings (`api_config.py`).

### Canvas persistence lock

`persist_lock.py` serializes JSONL and FAISS canvas writes with an in-process lock plus an exclusive lock file. The lock is not a transaction, and it does not make those two stores consistent across processes:

- Each process holds its own in-memory FAISS index.
- A process can wait on the lock, then save an index built from a stale in-memory copy.
- JSONL and FAISS are not one atomic transaction. The FAISS save can succeed and the JSONL write can still fail.
- Tests cover threads that share one application instance, and exclusion on the lock file. They do not cover two processes with independent FAISS indexes.
- A public or multi-instance Cloud Run deploy must set `ALLOW_CANVAS_PERSISTENCE=false`.
- `ALLOW_CANVAS_PERSISTENCE=false` blocks canvas save to JSONL/FAISS (`/save-canvas` returns 403). Queries still write sessions and audit events to SQLite. The flag does not disable all disk writes.

---

## 💻 Usage

```bash
python app.py
```

Open `http://127.0.0.1:8080` (Gradio UI at `/` when enabled). REST lives on the same port — see [REST API](#-rest-api).

### UI controls

| Control | Description |
|---------|-------------|
| **Reference Models (top-k)** | Number of unique similar DB models to use as base (default: 5) |
| **Web item verification** | Re-checks canvas items without a DB anchor. Company existence is **always** checked before RAG |

### Interactive canvas

After a search that generates or predicts a BMC:

1. The header shows the detected **company / idea** name.
2. Review the 9 blocks on the **Business Model Canvas** tab.
3. Edit items marked ⚠️ or 🔶 (each block allows 2–5 items, one per line).
4. Click **Save Approved BMC to Database** to persist (duplicates blocked; no-op if persistence is disabled).

---

## 🔌 REST API

The Gradio UI stays at `/` when `ENABLE_GRADIO_UI` is true. FastAPI exposes the same RAG pipeline over HTTP.

**Auth:** if `API_ACCESS_TOKEN` is empty, REST is open (local demo). If it is set, every endpoint except `/health` requires `X-API-Key`, `X-API-Token`, or `Authorization: Bearer`. When the token is set **and** Gradio is enabled, the UI is not anonymous: send the same token header or HTTP Basic (`GRADIO_USERNAME` / `GRADIO_PASSWORD`). Set `ENABLE_GRADIO_UI=false` for API-only Cloud Run.

**Rate limit:** 60 s window, cap `API_RATE_LIMIT_PER_MINUTE`. Key = `bucket:IP` and, if a token is sent, also `:key:<sha256>`. Buckets: `search`, `save`, `export`, `audit`. Response `429`. Gradio search/save use the same buckets.

| Method | Path | Auth | What it does |
|--------|------|------|----------|
| `POST` | `/search_and_answer` | Yes | Query → answer + `session_id` + grounding + canvas |
| `POST` | `/save-canvas/{session_id}` | Yes | Persist the canvas; rejects duplicate `instruction`; **403** if `ALLOW_CANVAS_PERSISTENCE=false` |
| `GET` | `/export-evidence/{session_id}` | Yes | Integrity-checkable evidence pack (JSON + SHA-256); `evidence.exported` event |
| `GET` | `/audit/{session_id}` | Yes | Verify the SHA-256 chain and anchor summary |
| `GET` | `/health` | No | Liveness: `status`, model count, store mode |

Search body: `{"query": "...", "top_k": 5, "use_web_verification": true}`.

```bash
curl -X POST http://127.0.0.1:8080/search_and_answer \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $API_ACCESS_TOKEN" \
  -d '{"query":"Create a BMC for an AI fitness coach","top_k":5}'

curl http://127.0.0.1:8080/export-evidence/$SESSION_ID \
  -H "X-API-Key: $API_ACCESS_TOKEN"

curl http://127.0.0.1:8080/audit/$SESSION_ID \
  -H "X-API-Key: $API_ACCESS_TOKEN"

curl http://127.0.0.1:8080/health
```

Evidence pack (`evidence_pack.py`):

```json
{
  "session_id": "...",
  "query": "...",
  "grounding_score": 0.85,
  "hallucination_count": 0,
  "reference_models": [{"title": "Business Model Canvas of Peloton", "distance": 0.12}],
  "timestamp": "2026-05-29T10:13:29Z",
  "sha256": "..."
}
```

`sha256` covers every field except itself (canonical JSON, `sort_keys`). If someone edits the grounding score or the sources, the hash no longer matches. SHA-256 is an integrity check. It is not a digital signature, and this project does not add a signing key.

Per-session audit events (chain `previous_hash` → `event_hash`): `query.answered`, `canvas.saved`, `canvas.duplicate_rejected`, `canvas.save_failed`, `evidence.exported`. The local chain is *tamper-evident*, not WORM; external anchors (Jira dry-run by default, Rekor, or S3) copy the head hash off the SQLite file.

---

## ✅ Tests

```bash
python -m pytest tests/ -q
```

CI (GitHub Actions) runs the suite on Python 3.11 and 3.12. LLM, embeddings, FAISS, and web search are stubbed in `test_e2e.py`: no API keys required.

**Verified offline count:** **208** tests passed with `python -m pytest tests/ -q` (no network providers).

### What tests prove without calling OpenAI

| Check | Where | Calls OpenAI / DeepSeek? |
|-------|--------|---------------------------|
| BMC parse, JSONL load, `gpt-5-mini` fallback config | `test_app.py` | No |
| Intent classification | `test_classification.py` | No |
| Grounding, filler, fabricated numbers, session serialize | `test_bmc_validator.py` | No (scorer is injected/stubbed) |
| Block-aware scorer + cross-block penalty | `test_block_aware_grounding.py` | No |
| `[Model #N]` citation forcing | `test_citation_forcing.py` | No |
| Constraint generation / AVAILABLE ITEMS | `test_constraint_generation.py` | No |
| Context JSON serialization | `test_context_builder.py` | No |
| Company existence + `inconclusive` | `test_company_verification.py` | No (web stubbed) |
| FAISS result dedupe | `test_retrieval_dedupe.py` | No (FAISS stubbed) |
| Canvas header from session | `test_canvas_header.py` | No |
| REST query, grounding ≥ 0.6, save + dedupe, evidence, audit chain | `test_e2e.py` | No (LLM / embeddings / FAISS / web stubbed) |
| Hash-chain + tamper detect + Jira dry-run | `test_audit_store.py` | No |
| Jira / Rekor / S3 sinks with HTTP faked | `test_audit_anchor.py` | No |
| Query gate, trusted company, canvas write decisions | `test_rag_service_decisions.py` | No |
| Auth open vs 401 / Bearer / 429 | `test_security.py` | No |
| Gradio unmounted (`ENABLE_GRADIO_UI=false`) and 401 when token set | `test_gradio_gate.py` | No |
| Persist lock + `ALLOW_CANVAS_PERSISTENCE=false` → 403 | `test_persistence.py` | No |
| Canonical SHA-256 of the evidence pack | `test_evidence_pack.py` | No |

A canvas item with no source in the base is still flagged by the validator in these tests (`hallucination_count` and tags such as `[NO SOURCE]`). Flagging identifies the item for review. It does not guarantee the item disappears from the answer, and it does not block a user-approved save.

---

## 🐳 Docker / Cloud Run

```bash
docker build -t ragbmc .
docker run -p 8080:8080 --env-file .env ragbmc
```

Compatible with **Google Cloud Run** (`PORT` is injected; `Dockerfile` sets `GRADIO_SERVER_NAME=0.0.0.0` and `DATA_STORE=/app/data/ragbmc.sqlite`).

On a **public** deploy:

- Set `API_ACCESS_TOKEN` and `API_RATE_LIMIT_PER_MINUTE` so OpenAI/DeepSeek quota cannot be burned anonymously.
- Set `ENABLE_GRADIO_UI=false` for API-only (Gradio at `/` is otherwise a quota sink even when REST is gated).
- A public or multi-instance Cloud Run deploy must set `ALLOW_CANVAS_PERSISTENCE=false`. `/save-canvas` then returns 403. Queries still write sessions and audit events to SQLite; the flag does not disable all disk writes.
- **SQLite, FAISS, and `business-models-json.txt` are local files.** They are lost on Cloud Run restart. Each process holds its own in-memory FAISS index, and the write lock does not make JSONL and FAISS one atomic transaction or consistent across processes. They are not a multi-instance durable store. Mount `/app/data` only if you accept single-instance local audit logs.
- If there is a load balancer, add its CIDR to `TRUSTED_PROXIES` so rate limit uses the client IP.
- Jira stays dry-run unless you set `JIRA_BASE_URL` + `JIRA_AUDIT_ISSUE_KEY` and `JIRA_AUDIT_DRY_RUN=false`.

> On first start inside the container, `faiss_index/` is built from `business-models-json.txt`. That requires `OPENAI_API_KEY` for embeddings.

---

## 🧭 Query types

| Type | Example triggers | Behavior |
|------|---------------------|----------------|
| **Information** | "What is…", "Tell me about…" | Anchored analysis + prediction if the company is not in the DB |
| **Advisory** | "How can I…", "Should I…" | Recommendations from reference models |
| **Generation** | "Create a BMC…", "Business model for…" | Full BMC for a new idea |

Classification lives in `query_classifier.py` (pattern scoring + heuristics).

### BMC format

Each block allows **2–5 items** (quality over quantity):

`Value Propositions` · `Customer Segments` · `Channels` · `Customer Relationships` · `Revenue Streams` · `Key Resources` · `Key Activities` · `Key Partnerships` · `Cost Structure`

The parser (`bmc_parser.py`) supports semicolon-delimited format and LLM markdown.

---

## 🤝 Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/my-change`
3. Run tests: `python -m pytest tests/ -v`
4. Open a Pull Request describing the change.

---

## 📄 License

Copyright © 2026 **[Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

Licensed under the [Apache License 2.0](LICENSE). You may use, modify, and distribute the software, including in proprietary works, provided you include the license and copyright notice. See [`LICENSE`](LICENSE) for the full text.

---

## AI-assisted development

`AGENTS.md` and `.cursor/rules/00-project-guardrails.mdc` fix the limit: the curated base is the source, the validator flags and identifies items with insufficient grounding evidence, and web search does not generate the canvas.

An evaluator can check:

- `.github/workflows/ci.yml` runs `python -m pytest tests/ -v` on Python 3.11 and 3.12.
- `tests/test_e2e.py` stubs LLM, embeddings, FAISS, and web search. CI does not use real keys.
- This README does not claim absence of hallucinations. It claims grounding validation, which is what the code does.

## 📚 Further docs

- [QUICK_START.md](QUICK_START.md) — step-by-step install
- [BUSINESS_MODELS.md](BUSINESS_MODELS.md) — BMC database format
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — module-level code reference
- [README.es.md](README.es.md) — Spanish copy

<div align="center">

**Built with 🧩 by [Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

</div>
