<div align="center">

# 🧩 RAG Business Model Canvas Generator

**Genera, analiza y valida Business Model Canvas anclados en una base de modelos curados — sin alucinaciones.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)](https://github.com/facebookresearch/faiss)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek%20%2B%20OpenAI%20Embeddings-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tests](https://img.shields.io/badge/tests-pytest-2ea44f)](#-tests)
[![License](https://img.shields.io/badge/license-GPL%20v3.0-blue.svg)](LICENSE)

**Autor:** [Andrés Lage](https://github.com/tshapedconsultant) · **GitHub:** [@tshapedconsultant](https://github.com/tshapedconsultant) · **Licencia:** [GNU GPL v3.0](LICENSE)

</div>

---

Sistema **RAG (Retrieval-Augmented Generation)** que responde preguntas sobre modelos de negocio, genera **Business Model Canvas (BMC)** nuevos a partir de los modelos curados más similares, y **valida que el LLM no invente bloques sin anclaje verificable**.

> 🎯 **Filosofía DB-first:** la generación se ancla *siempre* en la base de conocimiento (**34 modelos BMC** + índice **FAISS**). La búsqueda web es solo una **red de seguridad** para verificar items sin fuente y comprobar la existencia de empresas — nunca la fuente primaria de generación.

---

## 📑 Tabla de contenidos

- [Características](#-características)
- [Capturas de pantalla](#-capturas-de-pantalla)
- [Demo rápida](#-demo-rápida)
- [Arquitectura](#-arquitectura)
- [Estructura del proyecto](#-estructura-del-proyecto)
- [Flujo de una consulta](#-flujo-de-una-consulta)
- [Capas anti-alucinación](#-capas-anti-alucinación)
- [Instalación](#-instalación)
- [Configuración](#-configuración)
- [Uso](#-uso)
- [API REST](#-api-rest)
- [Tests](#-tests)
- [Despliegue Docker / Cloud Run](#-despliegue-docker--cloud-run)
- [Tipos de consulta](#-tipos-de-consulta)
- [Contribuir](#-contribuir)
- [Licencia](#-licencia)

---

## ✨ Características

| Capacidad | Descripción |
|-----------|-------------|
| 🗄️ **RAG DB-first** | Generación anclada en los top-k modelos curados más similares (FAISS, deduplicados) |
| 🧭 **Clasificación de intención** | Information / Advisory / Generation vía `query_classifier.py` |
| 📦 **Contexto JSON estructurado** | El LLM recibe bloques BMC por modelo, no texto plano |
| 🔬 **Validación semántica block-aware** | Cosine similarity de embeddings, priorizando el **mismo bloque** del contexto |
| 🌐 **Verificación web (safety net)** | Pre-check de existencia de empresa + `verify_claim()` para items `[NO SOURCE]` |
| 🎨 **Canvas interactivo** | 9 bloques BMC editables con indicadores ✅ 🌐 🔶 ⚠️ ❓ y cabecera dinámica |
| 👥 **Estado por sesión** | `gr.State()` en el navegador + `session_id` persistido en SQLite |
| 💾 **Persistencia anti-duplicados** | Guarda modelos aprobados en JSONL + FAISS; rechaza `instruction` duplicada |
| 📦 **Evidence pack** | `GET /export-evidence/{session_id}` — grounding score + fuentes + SHA-256 |
| 🔗 **Audit log hash-chained** | SQLite (`audit_events`) con SHA-256 + anclas Jira (dry-run) / Rekor / S3 |
| 🛡️ **Rate limit + API key** | REST: `X-API-Key` / Bearer si `API_ACCESS_TOKEN` está definida; tope por IP/key |

---

## 📸 Capturas de pantalla

<div align="center">

| Consulta informativa (McDonald's) | Generación de BMC (consultoría IA) |
|:---:|:---:|
| <img src="docs/images/bmc2.png" alt="RAG Q&A — análisis del business model de McDonald's" width="420"> | <img src="docs/images/bmc1.png" alt="Generación de Business Model Canvas para boutique AI consulting firm" width="420"> |

*Interfaz Gradio: selección de modelo (DeepSeek / OpenAI), contexto top-k, respuesta anclada y canvas BMC interactivo.*

</div>

---

## 🚀 Demo rápida

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
python -m venv venv && venv\Scripts\activate     # Windows
pip install -r requirements.txt
copy .env.example .env                            # añade tus API keys
python app.py                                     # http://127.0.0.1:8080
```

Escribe en la UI:

```
What is Deloitte's business model?      → análisis anclado en BD
How can I monetize a fintech app?       → recomendaciones (advisory)
Create a BMC for an AI fitness coach    → BMC creativo (generation)
```

---

## 🏗️ Arquitectura

```
┌───────────────────────────────────────────────────────────────────┐
│            app.py → uvicorn → FastAPI (api.py) + Gradio en "/"     │
└──────────────┬─────────────────────────────────┬──────────────────┘
               │ REST                            │ UI
               ▼                                 ▼
       ┌────────────────┐               ┌────────────────┐
       │     api.py     │               │  gradio_ui.py  │
       │ search/save/   │               │ gr.State() +   │
       │ evidence/audit │               │ canvas BMC     │
       └───────┬────────┘               └───────┬────────┘
               │                                │
               └────────────┬───────────────────┘
                            ▼
                   ┌────────────────┐
                   │ rag_service.py │
                   │  (lógica RAG)  │
                   └───────┬────────┘
                           ├── audit_store.py / audit_anchor.py  (SQLite + Jira/Rekor/S3)
                           ├── evidence_pack.py                  (JSON + SHA-256)
                           ├── security.py / settings.py         (token, rate limit, env)
                           ├── api_config.py                     (DeepSeek + OpenAI)
                           ├── context_builder.py                (JSON del contexto)
                           ├── prompt_config.py                  (prompts por intención)
                           ├── query_classifier.py               (information/advisory/generation)
                           ├── web_search_service.py             (verify_claim + empresa)
                           ├── bmc_parser.py                     (parseo/normalización)
                           └── bmc_validator.py                  (grounding + anti-alucinación)
```

### Principio DB-first

| Fase | Fuente |
|------|--------|
| **Generación** | Solo `business-models-json.txt` (top-k modelos similares) |
| **Validación** | Similitud semántica item ↔ contexto BD (block-aware) |
| **Verificación web** | Red de seguridad: existencia de empresa + items sin anclaje |

### Separación de capas

| Capa | Módulo | Responsabilidad |
|------|--------|-----------------|
| **Entry** | `app.py` | Arranque: servicios + uvicorn + FastAPI + Gradio |
| **API** | `api.py` | `/search_and_answer`, `/save-canvas`, `/export-evidence`, `/audit`, `/health` |
| **Audit** | `audit_store.py` + `audit_anchor.py` | Sesiones SQLite, hash-chain, anclas Jira/Rekor/S3 |
| **Evidence** | `evidence_pack.py` | JSON canónico + SHA-256 de la sesión |
| **Security** | `security.py` + `settings.py` | API key, rate limit, env |
| **UI** | `gradio_ui.py` | Componentes Gradio, event handlers, `gr.State()` |
| **Aplicación** | `RAGApplication` | Orquestación: búsqueda → LLM → validación → SQLite |
| **Servicios** | `RAGService`, `LLMService`, `VectorStoreService` | LLM, embeddings, FAISS |
| **Dominio BMC** | `bmc_parser.py` | Parseo, normalización 2–5 items, documentos |
| **Validación** | `bmc_validator.py` | Grounding score semántico + re-verificación web |
| **Contexto** | `context_builder.py` | Serialización JSON de modelos recuperados |
| **Prompts** | `prompt_config.py` | System instructions + templates por tipo de query |
| **Clasificación** | `query_classifier.py` | Detección de intención |
| **Config** | `api_config.py` + `settings.py` | LLM/embeddings + env (token, store, anclas) |

---

## 📁 Estructura del proyecto

```
ragbmc_space/
├── app.py                    # Punto de entrada (FastAPI + Gradio)
├── api.py                    # REST: search, evidence export, canvas save, audit
├── audit_store.py            # Sesiones SQLite + hash-chain
├── audit_anchor.py           # Anclaje externo Jira / Rekor / S3
├── evidence_pack.py          # JSON de evidencia + SHA-256
├── security.py               # Rate limit por IP/API key + token
├── settings.py               # Variables de entorno
├── app_enhanced.py           # Wrapper legacy → app.main()
├── gradio_ui.py              # Interfaz Gradio + canvas interactivo
├── rag_service.py            # Lógica RAG, scorer semántico, RAGApplication
├── bmc_parser.py             # Parser BMC (sin dependencia de LangChain)
├── bmc_validator.py          # Validación anti-alucinación + grounding score
├── context_builder.py        # Contexto JSON estructurado para prompts
├── prompt_config.py          # Prompts por tipo de consulta
├── query_classifier.py       # Clasificador de intención
├── api_config.py             # Configuración de proveedores LLM/embeddings
├── web_search_service.py     # Verificación de empresa + verify_claim (DuckDuckGo)
├── business-models-json.txt  # Base de datos JSONL — 34 modelos (tracked)
├── faiss_index/              # Índice vectorial (generado al arrancar, gitignored)
├── data/                     # SQLite de auditoría (gitignored)
├── tests/                    # Suite pytest (incl. test_e2e.py)
├── docs/
│   ├── ARCHITECTURE.md       # Referencia técnica de módulos
│   └── images/               # Capturas de pantalla (README)
├── .env.example              # Plantilla de variables de entorno
├── Dockerfile                # Imagen para Cloud Run / Docker
├── LICENSE                   # GNU GPL v3.0 — Andrés Lage
└── requirements.txt
```

---

## 🔄 Flujo de una consulta

```mermaid
sequenceDiagram
    participant U as Usuario
    participant A as FastAPI / Gradio
    participant R as RAGApplication
    participant W as WebSearch
    participant F as FAISS
    participant L as LLM
    participant E as Embeddings
    participant V as bmc_validator
    participant S as audit_store

    U->>A: Query (UI o POST /search_and_answer)
    A->>R: search_and_answer()
    R->>W: pre-check existencia de empresa
    R->>F: similarity_search_unique (top-k BD, deduplicado)
    R->>R: build_structured_bmc_context (JSON)
    R->>L: prompt anclado + contexto JSON
    L-->>R: respuesta markdown
    R->>E: embed batch (contexto + items generados)
    R->>V: validate_bmc_output (scorer block-aware)
    opt Item [NO SOURCE]
        V->>W: verify_claim
    end
    R->>S: save_query_session (hash-chain + anclas)
    R-->>A: respuesta + session_id
    A-->>U: Answer + Canvas / JSON REST
```

1. **Sanitización** del input del usuario.
2. **Pre-check de empresa** — si se detecta un nombre y no está en BD, se verifica su existencia vía web.
3. **Clasificación** de la query (information / advisory / generation).
4. **Recuperación** de los **top-k modelos únicos** más similares (default: 5), con query enriquecida (`company_name` + industry hints).
5. **Contexto JSON** con bloques BMC estructurados por modelo de referencia.
6. **Generación** LLM adaptando patrones de los modelos recuperados (block-by-block).
7. **Validación semántica block-aware** de cada item (cosine similarity vs. contexto del mismo bloque).
8. **Re-verificación web** opcional de items marcados como `[NO SOURCE]`.
9. **Persistencia** en SQLite (`query.answered`) + `session_id`. Gradio pinta el canvas vía `gr.State()`; REST devuelve el JSON.

---

## 🛡️ Capas anti-alucinación

### Capa 1 — Prompts anclados (`prompt_config.py`)

`GROUNDING_INSTRUCTION` se inyecta en los 3 tipos de prompt:

- Cada item debe ser trazable al **mismo bloque BMC** de los modelos de referencia.
- Reutiliza el *wording* propio de los modelos; evita lenguaje de marketing vago.
- Items cortos y específicos (noun phrases); usa `[INFERRED]` con moderación **y cita el modelo más cercano**.
- **Prohibido** inventar cifras sin fuente.
- Tras cada item, `[Model #X]` con el `model_id` del JSON de contexto.

### Capa de citas `[Model #N]`

Capa extra (no sustituye similitud semántica ni filler/números):

- El contexto JSON expone `model_id` 1-based y `citation_format`.
- El path RAG llama `validate_bmc_output(..., require_citations=True, reference_model_count=k)`.
- Sin cita (también en `[INFERRED]`) → `[NO_CITATION]`. Cita fuera de rango → `[INVALID_CITATION]`. Un solo recuento por item (no se acumula `[NO SOURCE]`).
- Tests unitarios antiguos siguen con `require_citations=False`. Canvas y JSONL recortan `[Model #N]` al mostrar/guardar.

### Constraint-based generation

La generación (y las predicciones de empresas desconocidas) recibe una lista **AVAILABLE ITEMS BY BLOCK** extraída del contexto recuperado. El LLM solo puede recombinar 2–5 items de esas listas; cualquier item nuevo debe ir marcado `[INFERRED]`. Las frases de `GENERIC_FILLER` se inyectan como restricción negativa en el prompt y el validador las sigue marcando `[GENERIC]`.

### Capa 2 — Validación post-LLM (`bmc_validator.py`)

| Check | Qué detecta |
|-------|-------------|
| **Citas `[Model #N]`** (path RAG, `require_citations=True`) | Item sin cita o con id fuera del top-k |
| **Similitud semántica block-aware** (embeddings) | Item no anclado al contexto BD recuperado |
| `GENERIC_FILLER` | "innovative solutions", "world-class service", "competitive pricing", … |
| `FABRICATED_NUMBER_RE` | "$500M", "50+ countries", "25% market share", "10 million users" |

**Umbrales de confianza:**

| Resultado | Confianza | Marca |
|-----------|-----------|-------|
| Grounded | `≥ 0.48` | ✅ |
| Inferred | `0.32 – 0.48` | 🔶 |
| Sin fuente | `< 0.32` | ⚠️ `[NO SOURCE]` |

> Un canvas es `is_reliable` cuando **grounding score ≥ 60 %** *y* **0 alucinaciones**.

### Capa 3 — Feedback visual (`gradio_ui.py`)

| Icono | Significado |
|-------|-------------|
| ✅ | Grounded en contexto BD |
| 🌐 | Confirmado vía web search |
| 🔶 | Inferido (confianza parcial) |
| ⚠️ | Sin fuente verificable |
| ❓ | Estado desconocido |

---

## 📦 Instalación

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env       # editar con tus API keys (copy en Windows)
python app.py              # genera faiss_index/ en el primer arranque
```

> 📖 Guía paso a paso en [QUICK_START.md](QUICK_START.md).

---

## ⚙️ Configuración

### Variables de entorno (`.env`)

| Variable | Requerida | Default | Descripción |
|----------|-----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Sí | — | Embeddings (`text-embedding-3-small`) + fallback LLM |
| `DEEPSEEK_API_KEY` | ⭐ Recomendada | — | LLM principal de generación (más económico) |
| `PORT` | No | `8080` | Puerto HTTP (Cloud Run lo inyecta) |
| `GRADIO_SERVER_NAME` | No | `127.0.0.1` | Host de bind. El `Dockerfile` lo fija a `0.0.0.0` |
| `API_ACCESS_TOKEN` | ⭐ En público | — | Si está definida, REST exige `X-API-Key`, `X-API-Token` o `Authorization: Bearer`. Vacía = demo local |
| `API_RATE_LIMIT_PER_MINUTE` | No | `60` | Tope por IP (y por API key si se envía). Aplica a REST y a búsquedas Gradio |
| `TRUSTED_PROXIES` | No | — | CIDR coma-separados; solo entonces se lee `X-Forwarded-For` (p. ej. Cloud Run) |
| `DATA_STORE` | No | `data/ragbmc.sqlite` | SQLite de sesiones + hash-chain. `:memory:` para tests |
| `AUDIT_ANCHOR_SINKS` | No | `jira` | `jira`, `rekor`, `s3` (coma-separados). Jira es dry-run por defecto |

Anclas opcionales (ver [`.env.example`](.env.example)): `JIRA_AUDIT_DRY_RUN`, `JIRA_BASE_URL`, `JIRA_AUDIT_ISSUE_KEY`, `JIRA_EMAIL`, `JIRA_API_TOKEN`, `AUDIT_REKOR_ENABLED`, `AUDIT_REKOR_URL`, `AUDIT_ANCHOR_S3_BUCKET`, `AUDIT_ANCHOR_S3_PREFIX`, `AUDIT_ANCHOR_S3_OBJECT_LOCK_MODE`, `AWS_*`.

> 🔒 **Nunca** subas `.env` ni `variables.env` a GitHub. Usa `.env.example` como plantilla.
>
> 🌐 **Bind seguro por defecto:** en dev local el servidor escucha solo en `127.0.0.1` (no se expone a la red). En contenedores, el `Dockerfile` exporta `GRADIO_SERVER_NAME=0.0.0.0` para que Docker / Cloud Run puedan enrutar el tráfico externo.

El sistema prioriza **DeepSeek + OpenAI Embeddings** si ambas keys están presentes. Si solo hay `OPENAI_API_KEY`, usa **gpt-5-mini** como LLM y **text-embedding-3-small** para embeddings.

---

## 💻 Uso

```bash
python app.py
```

Abre `http://127.0.0.1:8080` (UI Gradio en `/`). Los endpoints REST viven en el mismo puerto — ver [API REST](#-api-rest).

### Controles de la UI

| Control | Descripción |
|---------|-------------|
| **Reference Models (top-k)** | Nº de modelos BD similares (únicos) a usar como base (default: 5) |
| **Web item verification** | Re-verifica items del canvas sin anclaje en BD. La existencia de la empresa **siempre** se comprueba antes del RAG |

### Canvas interactivo

Tras una búsqueda que genera o predice un BMC:

1. La cabecera muestra el **nombre de la empresa / idea** detectada.
2. Revisa los 9 bloques en la pestaña **Business Model Canvas**.
3. Edita los items marcados con ⚠️ o 🔶 (cada bloque admite 2–5 items, uno por línea).
4. Pulsa **Save Approved BMC to Database** para persistir (bloquea duplicados).

---

## 🔌 API REST

La UI Gradio sigue en `/`. FastAPI expone el mismo pipeline RAG por HTTP.

**Auth:** si `API_ACCESS_TOKEN` está vacía, REST queda abierto (demo local). Si está definida, todos los endpoints salvo `/health` exigen `X-API-Key`, `X-API-Token` o `Authorization: Bearer`. La UI Gradio no pide el token; sí comparte el rate limit de búsquedas.

**Rate limit:** ventana de 60 s, tope `API_RATE_LIMIT_PER_MINUTE`. Clave = `bucket:IP` y, si hay token, también `:key:<sha256>`. Buckets: `search`, `save`, `export`, `audit`. Respuesta `429`.

| Método | Ruta | Auth | Qué hace |
|--------|------|------|----------|
| `POST` | `/search_and_answer` | Sí | Query → respuesta + `session_id` + grounding + canvas |
| `POST` | `/save-canvas/{session_id}` | Sí | Persiste el canvas; rechaza duplicados por `instruction` |
| `GET` | `/export-evidence/{session_id}` | Sí | Evidence pack JSON + SHA-256; evento `evidence.exported` |
| `GET` | `/audit/{session_id}` | Sí | Verifica la cadena SHA-256 y el resumen de anclas |
| `GET` | `/health` | No | Liveness: `status`, nº de modelos, modo del store |

Body de búsqueda: `{"query": "...", "top_k": 5, "use_web_verification": true}`.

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

`sha256` cubre todos los campos excepto él mismo (JSON canónico, `sort_keys`). Si alguien altera el grounding score o las fuentes, el hash deja de coincidir.

Eventos de auditoría por sesión (cadena `previous_hash` → `event_hash`): `query.answered`, `canvas.saved`, `canvas.duplicate_rejected`, `canvas.save_failed`, `evidence.exported`. La cadena local es *tamper-evident*, no WORM; las anclas externas (Jira dry-run por defecto, Rekor o S3) copian el head hash fuera del fichero SQLite.

---

## ✅ Tests

```bash
python -m pytest tests/ -v
```

CI (GitHub Actions) corre la suite en Python 3.11 y 3.12. LLM, embeddings, FAISS y web search van stubbeados en `test_e2e.py`: no hacen falta API keys.

| Archivo | Qué prueba |
|---------|------------|
| `test_app.py` | Parser BMC, documentos, API config, carga JSONL |
| `test_classification.py` | Clasificación de intención (information/advisory/generation) |
| `test_bmc_validator.py` | Grounding semántico, filler, números fabricados, markers, serialización de sesión |
| `test_block_aware_grounding.py` | Scorer block-aware y penalización cross-block |
| `test_context_builder.py` | Serialización JSON del contexto |
| `test_company_verification.py` | Existencia de empresa, variantes de nombre, estado `inconclusive` |
| `test_retrieval_dedupe.py` | Deduplicación de resultados FAISS (`similarity_search_unique`) |
| `test_canvas_header.py` | Cabecera dinámica del canvas según la sesión |
| `test_e2e.py` | Query real vía REST: grounding ≥ 0.6, save + dedupe, evidence pack, cadena de audit |
| `test_audit_store.py` | Hash-chain + detección de tamper + ancla Jira dry-run |
| `test_security.py` | Auth abierta si no hay token; 401 / Bearer / 429 |
| `test_evidence_pack.py` | SHA-256 canónico del evidence pack |
| `conftest.py` | SQLite aislado (`DATA_STORE` temporal) + reset del rate limiter |

---

## 🐳 Despliegue Docker / Cloud Run

```bash
docker build -t ragbmc .
docker run -p 8080:8080 --env-file .env ragbmc
```

Compatible con **Google Cloud Run** (`PORT` se inyecta automáticamente; el `Dockerfile` fija `GRADIO_SERVER_NAME=0.0.0.0` y `DATA_STORE=/app/data/ragbmc.sqlite`).

En un despliegue público:

- Define `API_ACCESS_TOKEN` y `API_RATE_LIMIT_PER_MINUTE` para no agotar la cuota de OpenAI.
- Si hay un load balancer, añade su CIDR en `TRUSTED_PROXIES` para que el rate limit use la IP del cliente.
- Monta `/app/data` (volumen o Cloud Storage fuse) si quieres conservar sesiones y el audit log entre revisiones.
- Jira queda en dry-run salvo que configures `JIRA_BASE_URL` + `JIRA_AUDIT_ISSUE_KEY` y `JIRA_AUDIT_DRY_RUN=false`.

> En el primer arranque dentro del contenedor se construye `faiss_index/` desde `business-models-json.txt`. Requiere `OPENAI_API_KEY` para los embeddings.

---

## 🧭 Tipos de consulta

| Tipo | Ejemplos de trigger | Comportamiento |
|------|---------------------|----------------|
| **Information** | "What is…", "Tell me about…" | Análisis anclado + predicción si la empresa no está en BD |
| **Advisory** | "How can I…", "Should I…" | Recomendaciones desde modelos de referencia |
| **Generation** | "Create a BMC…", "Business model for…" | BMC completo para una idea nueva |

Clasificación en `query_classifier.py` mediante scoring por patrones + heurísticas.

### Formato BMC

Cada bloque admite **2–5 items** (calidad sobre cantidad):

`Value Propositions` · `Customer Segments` · `Channels` · `Customer Relationships` · `Revenue Streams` · `Key Resources` · `Key Activities` · `Key Partnerships` · `Cost Structure`

El parser (`bmc_parser.py`) soporta formato semicolon-delimited y markdown del LLM.

---

## 🤝 Contribuir

1. Haz un fork del repositorio.
2. Crea una rama feature: `git checkout -b feature/mi-mejora`
3. Ejecuta los tests: `python -m pytest tests/ -v`
4. Abre un Pull Request describiendo el cambio.

---

## 📄 Licencia

Copyright © 2026 **[Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

Licenciado bajo [GNU General Public License v3.0](LICENSE). A diferencia de MIT, GPL-3.0 exige que las obras derivadas se distribuyan bajo la misma licencia y que el código fuente esté disponible para quien reciba el software. Ver [`LICENSE`](LICENSE) para el texto completo.

---

## Desarrollo asistido por IA

`AGENTS.md` y `.cursor/rules/00-project-guardrails.mdc` fijan el límite: la base curada es la fuente, el validador rechaza bloques sin anclaje y la búsqueda web no genera el canvas.

Un evaluador puede comprobar:

- `.github/workflows/ci.yml` ejecuta `python -m pytest tests/ -v` en Python 3.11 y 3.12.
- `tests/test_e2e.py` sustituye LLM, embeddings, FAISS y búsqueda web. CI no usa claves reales.
- El README no afirma ausencia total de alucinaciones. Afirma validación de anclaje, que es lo que el código hace.

## 📚 Documentación adicional

- [QUICK_START.md](QUICK_START.md) — Instalación paso a paso
- [BUSINESS_MODELS.md](BUSINESS_MODELS.md) — Formato de la base de datos BMC
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Referencia detallada de módulos y código

<div align="center">

**Hecho con 🧩 por [Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

</div>
