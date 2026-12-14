# 🚀 Quick Start Guide

Get up and running with the RAG Business Model Canvas Generator in minutes.

The app is **FastAPI + Gradio**: `python app.py` starts uvicorn. Gradio lives at `/`; REST (`/search_and_answer`, `/export-evidence`, `/audit`, `/health`) shares the same port.

## 📋 Prerequisites

- **Python 3.11+** (CI runs 3.11 and 3.12)
- **API Keys** from:
  - [OpenAI](https://platform.openai.com/) — embeddings (required)
  - [DeepSeek](https://platform.deepseek.com/) — LLM (recommended; cheaper). If omitted, the app falls back to OpenAI (`gpt-5-mini`)

## ⚡ Installation Steps

### Step 1: Clone the Repository

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
```

### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Keys

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and replace placeholder keys with your actual API keys.

For a **public** deploy, set `API_ACCESS_TOKEN` and (optionally) `API_RATE_LIMIT_PER_MINUTE`. Leave the token empty for local demo — REST stays open. If the token is set, Gradio is also gated (same token or HTTP Basic). For API-only Cloud Run set `ENABLE_GRADIO_UI=false` and `ALLOW_CANVAS_PERSISTENCE=false`: container disk is ephemeral and JSONL/FAISS/SQLite are not multi-instance stores. `ALLOW_CANVAS_PERSISTENCE=false` blocks canvas save to JSONL/FAISS (403). Queries still write sessions and audit events to SQLite. The JSONL/FAISS lock is not an atomic transaction, and each process keeps its own in-memory FAISS index.

### Step 5: Run the Application

```bash
python app.py
```

You should see output like:
```
Configured: DeepSeek + OpenAI Embeddings
Loaded 34 business models
Prepared 34/34 documents for RAG
FAISS ready
Starting RAG Q&A system...
Uvicorn running on http://127.0.0.1:8080
```

Local bind defaults to `127.0.0.1` (not the LAN). The `Dockerfile` sets `GRADIO_SERVER_NAME=0.0.0.0` for Cloud Run / Docker.

### Step 6: Open in Browser

Navigate to: **http://127.0.0.1:8080**

## 🎯 First Query

In the Gradio UI, try:

**Information Query:**
```
What is Deloitte's business model?
```

**Generation Query:**
```
Create a BMC for an AI fitness coach
```

**Advisory Query:**
```
How can I monetize a fintech app?
```

### Same query via REST

```bash
curl -X POST http://127.0.0.1:8080/search_and_answer \
  -H "Content-Type: application/json" \
  -d '{"query":"Create a BMC for an AI fitness coach","top_k":5}'
```

If `API_ACCESS_TOKEN` is set, add `-H "X-API-Key: $API_ACCESS_TOKEN"` (or `Authorization: Bearer …`).

The JSON includes `session_id`, `grounding_score`, `hallucination_count`, and `canvas`. Then:

```bash
curl http://127.0.0.1:8080/export-evidence/$SESSION_ID
curl http://127.0.0.1:8080/audit/$SESSION_ID
curl http://127.0.0.1:8080/health
```

`/health` never requires a token.

## ✅ Verify Installation

```bash
python -m pytest tests/ -v
```

No API keys needed: e2e stubs LLM / embeddings / FAISS / web search. Tests use a temporary SQLite file (`DATA_STORE`) and reset the in-memory rate limiter.

## 🔧 Configuration Options

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | Embeddings (+ fallback LLM) |
| `DEEPSEEK_API_KEY` | Recommended | — | Primary LLM |
| `PORT` | No | `8080` | HTTP port |
| `GRADIO_SERVER_NAME` | No | `127.0.0.1` | Bind host (`0.0.0.0` in Docker) |
| `API_ACCESS_TOKEN` | Public deploys | — | Gates REST and Gradio when the UI is enabled |
| `ENABLE_GRADIO_UI` | No | `true` | Set `false` for API-only Cloud Run |
| `GRADIO_USERNAME` / `GRADIO_PASSWORD` | If UI + token | `api` / token | HTTP Basic for Gradio; password defaults to `API_ACCESS_TOKEN` |
| `ALLOW_CANVAS_PERSISTENCE` | No | `true` | `false` on public/multi-instance hosts blocks canvas save to JSONL/FAISS (403). Queries still write sessions and audit events to SQLite |
| `API_RATE_LIMIT_PER_MINUTE` | No | `60` | REST + Gradio search/save cap per IP / key |
| `TRUSTED_PROXIES` | Behind LB | — | CIDR list so `X-Forwarded-For` is trusted |
| `DATA_STORE` | No | `data/ragbmc.sqlite` | Sessions + hash-chained audit log (local file, not multi-instance) |
| `AUDIT_ANCHOR_SINKS` | No | `jira` | `jira`, `rekor`, `s3` (comma-separated) |

Jira anchors are **dry-run** unless you set `JIRA_BASE_URL`, `JIRA_AUDIT_ISSUE_KEY`, and `JIRA_AUDIT_DRY_RUN=false`. Full list in [`.env.example`](.env.example).

### API Configuration

The system automatically:
- Prefers DeepSeek + OpenAI (cost-effective)
- Falls back to OpenAI-only (`gpt-5-mini` + `text-embedding-3-small`) if DeepSeek is missing
- Validates API keys on startup

## 🐛 Troubleshooting

### Issue: "No API keys found"

**Solution:**
- Check that `.env` file exists in project root
- Verify API keys are correctly formatted (no quotes, no spaces)
- Restart the application after creating/editing `.env`

### Issue: "Module not found"

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: "Port already in use"

**Solution:**
- Change port in `.env`: `PORT=8081`
- Or stop the process using port 8080

### Issue: REST returns 401

**Solution:**
- You set `API_ACCESS_TOKEN`. Send `X-API-Key` or `Authorization: Bearer`.
- `/health` should still work without a token.

### Issue: REST / Gradio search returns 429

**Solution:**
- Wait a minute or raise `API_RATE_LIMIT_PER_MINUTE`.

### Issue: "No similar business models found"

**Solution:**
- Try more specific queries
- Increase the top-k slider (number of retrieved models)
- Check that `business-models-json.txt` exists and has data

## 📚 Next Steps

- Read the main [README.md](README.md) for the REST table, audit chain, and Cloud Run notes
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module-level code reference
- Explore query types in the web UI or via `POST /search_and_answer`

## 🎉 You're Ready!

Start generating Business Model Canvases. If you encounter any issues, check the troubleshooting section above.

---

**Need help?** Check the logs in your terminal for detailed error messages.
