# Referencia de arquitectura y código

Documento técnico complementario al [README](../README.md). Describe cada módulo, sus responsabilidades y los puntos de extensión.

---

## `app.py` — Punto de entrada

```python
RAGService()          # Singleton: LLM + FAISS + modelos BMC
RAGApplication(svc)   # Orquestador de consultas
create_app(rag_app)   # FastAPI; Gradio en "/" si ENABLE_GRADIO_UI
uvicorn.run(app)      # Host/puerto vía GRADIO_SERVER_NAME + PORT
```

No contiene lógica de negocio. Solo cableado.

`build_app(mount_ui=None)` respeta `ENABLE_GRADIO_UI` (default true). Los tests pasan `mount_ui=False` o `ENABLE_GRADIO_UI=false` para no levantar Gradio. Si `API_ACCESS_TOKEN` está definida y la UI está activa, `auth_dependency` exige el mismo token (o HTTP Basic).

Env vars de arranque: `PORT`, `GRADIO_SERVER_NAME`, `ENABLE_GRADIO_UI`, `API_ACCESS_TOKEN`, `API_RATE_LIMIT_PER_MINUTE`, `TRUSTED_PROXIES`, `ALLOW_CANVAS_PERSISTENCE`, `DATA_STORE`, `AUDIT_ANCHOR_SINKS`.

---

## `api.py` — Superficie REST

FastAPI (`create_app`) registra las rutas **antes** de montar Gradio en `/`, así no las tapa la UI.

| Método | Ruta | Auth | Rate-limit bucket |
|--------|------|------|-------------------|
| `POST` | `/search_and_answer` | `require_api_token` | `search` |
| `POST` | `/save-canvas/{session_id}` | sí | `save` |
| `GET` | `/export-evidence/{session_id}` | sí | `export` |
| `GET` | `/audit/{session_id}` | sí | `audit` |
| `GET` | `/health` | no | — |

`/search_and_answer` llama a `RAGApplication.search_and_answer`, lee el `session_id` que dejó `audit_store.save_query_session` y devuelve grounding, `hallucination_count` (ítems sin anclaje detectados por el validador), `is_reliable` (score ≥ 0.6 y 0 ítems sin anclaje), `reference_models` y el canvas.

`/save-canvas` toma el modelo persistido en SQLite (o `instruction`/`output` del body) y llama a `validate_and_save_model`. 404 si no hay sesión. 403 si `ALLOW_CANVAS_PERSISTENCE=false`: esa variable bloquea el guardado del canvas en JSONL/FAISS. Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite.

`/export-evidence` construye un paquete comprobable por integridad con `pack_from_session` (JSON canónico + SHA-256) y appende `evidence.exported`. El hash no es una firma digital.

`/audit` delega en `audit_store.verify_audit_chain`.

`/health` → `{status: ok|degraded, models, store}` (`store` es `sqlite` o `memory`).

---

## `audit_store.py` — Sesiones + hash-chain

SQLite (WAL) o `:memory:`. Tablas:

| Tabla | Rol |
|-------|-----|
| `sessions` | `session_id`, query, answer, payload JSON (sesión Gradio + métricas) |
| `audit_events` | Evento encadenado: `previous_hash` + `event_hash` |
| `audit_heads` | Checkpoint: `event_count` + `head_hash` |
| `audit_anchors` | Copia del root hacia un sink externo (`pending` / `anchored` / `failed`) |

Hash de cada evento (SHA-256 sobre JSON canónico):

`session_id`, `event_type`, `timestamp`, `payload`, `previous_hash`.

Tipos que escribe el código hoy:

- `query.answered` — al terminar `search_and_answer`
- `canvas.saved` / `canvas.save_failed` / `canvas.duplicate_rejected`
- `evidence.exported`

`verify_audit_chain(session_id)` recalcula cada eslabón, comprueba el checkpoint y resume las anclas (`configured_sinks`, `last_successful`, `head_matches_last_anchor`, `missing_external_anchor`).

La cadena local es **tamper-evident**, no tamper-proof: `tamper_event_payload` (solo tests) reescribe un payload y `valid` pasa a `false`. WORM real solo si un sink externo (Rekor / S3 Object Lock) está configurado y ancla el head.

---

## `audit_anchor.py` — Sinks externos

Tras cada append, `audit_store` inserta filas `pending` para los sinks de `AUDIT_ANCHOR_SINKS` y llama a `dispatch_pending_anchors`. Un fallo del sink **no** aborta la query.

| Sink | Comportamiento |
|------|----------------|
| `jira` | Default. Dry-run (`JIRA_AUDIT_DRY_RUN=true` o sin URL/issue). Live: comentario en `JIRA_AUDIT_ISSUE_KEY` |
| `rekor` | Sigstore, solo si `AUDIT_REKOR_ENABLED=true`. Entry `hashedrekord` |
| `s3` | PUT JSON `{session}/{seq}-{root_hash}.json`. Object Lock opcional |

Jira dry-run y la tabla `audit_anchors` **no** son WORM.

---

## `evidence_pack.py` — Paquete comprobable por integridad

`build_evidence_pack` / `pack_from_session` producen:

```
session_id, query, grounding_score, hallucination_count,
reference_models, timestamp, sha256
```

`sha256` = digest SHA-256 del body **sin** el campo `sha256` (JSON `sort_keys`, separators compactos). `verify_evidence_pack` detecta ediciones del score o las fuentes. Es una comprobación de integridad, no una firma digital. El proyecto no añade una clave de firma.

---

## `security.py` — Auth + rate limit

- `require_api_token`: no-op si `API_ACCESS_TOKEN` está vacía; si no, compara con `X-API-Key` / `X-API-Token` / `Authorization: Bearer` (`secrets.compare_digest`).
- `gradio_auth_dependency`: misma regla para el mount de Gradio; también acepta HTTP Basic (`GRADIO_USERNAME` / `GRADIO_PASSWORD`, password = token por defecto). `None` → 401.
- `enforce_rate_limit(request, bucket)`: ventana 60 s, tope `API_RATE_LIMIT_PER_MINUTE`. Clave `bucket:IP` y, si hay token, `:key:<sha256[:16]>`.
- `enforce_gradio_rate_limit`: mismos buckets que REST para search/save de la UI.
- `client_ip`: usa `X-Forwarded-For` **solo** si el peer está en `TRUSTED_PROXIES`.

---

## `settings.py` — Config por env

Lectura única de variables (sin secrets en código). Defaults: `DATA_STORE=data/ragbmc.sqlite`, rate limit `60`, sinks `jira`, Jira dry-run `true`, Rekor `false`, `ENABLE_GRADIO_UI=true`, `ALLOW_CANVAS_PERSISTENCE=true`.

## `persist_lock.py` — Escritura JSONL/FAISS

`canvas_persist_lock()` (`threading.RLock`) + `ExclusiveFileLock` (msvcrt en Windows, fcntl en POSIX) rodean `save_model_to_json`. El lock serializa escritores. No es una transacción y no es un lock distribuido:

- Cada proceso mantiene su propio índice FAISS en memoria.
- Un proceso puede esperar el lock y después guardar un índice construido desde una copia en memoria ya obsoleta.
- JSONL y FAISS no son una transacción atómica. Dentro de `_add_model_to_vector_store` el `save()` de FAISS ocurre antes del append JSONL: el guardado FAISS puede tener éxito y la escritura JSONL fallar.
- Los tests cubren hilos que comparten una instancia y la exclusión del fichero de lock. No cubren dos procesos con índices FAISS independientes.
- Un Cloud Run público o multi-instancia debe usar `ALLOW_CANVAS_PERSISTENCE=false`. El disco del contenedor es efímero: SQLite, FAISS y el JSONL no son un almacén durable multi-instancia.
- `ALLOW_CANVAS_PERSISTENCE=false` bloquea el guardado del canvas en JSONL/FAISS (403 en `/save-canvas`, mensaje claro en Gradio). Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite. La variable no desactiva todas las escrituras a disco.

---

## `gradio_ui.py` — Capa de presentación

### Estado por sesión (`gr.State`)

**Problema resuelto:** antes, `_last_retrieved_model` vivía en la instancia global `RAGApplication`. Con dos usuarios concurrentes, el canvas del Usuario A se sobrescribía.

**Solución:** cada navegador tiene su propio `session_state`. Tras una query, `RAGApplication` también persiste ese dict (más query/answer/métricas) en SQLite bajo `session_id`.

```python
session_state = gr.State(empty_session_state())
# Estructura:
{
    "session_id": str | None,   # UUID de audit_store
    "model": {"instruction": str, "output": str} | None,
    "is_prediction": bool,
    "validation": dict | None,  # serializado desde BMCValidationReport
    "company_name": str | None,
}
```

### Funciones clave

| Función | Rol |
|---------|-----|
| `_canvas_values_from_session()` | Convierte session → 9 strings para textboxes |
| `rag_search_wrapper()` | Rate limit + `search_and_answer(top_k, use_web_verification)` |
| `save_approved_bmc()` | Parsea textboxes, limpia marcadores ✅⚠️, `validate_and_save_model(session_id=…)` |
| `clear_chat()` | Resetea chat + canvas + session |

---

## `rag_service.py` — Núcleo RAG

### Clases de servicio

#### `LLMService`
- Inicializa `ChatOpenAI` (langchain-openai) y `OpenAIEmbeddings`.
- `create_with_fallback()`: intenta DeepSeek+OpenAI, cae a OpenAI-only.

#### `VectorStoreService`
- Carga índice FAISS desde disco (`faiss_index/`) o crea uno nuevo.
- `merge_from()` para añadir documentos sin reconstruir todo el índice.
- `save()` persiste tras cada merge.

#### `RAGService`
- Compone LLM + vector store + modelos BMC.
- `prepare_documents()` devuelve dicts; aquí se convierten a `langchain Document`.

#### `RAGApplication`
Orquestador. **No guarda estado de usuario en memoria de proceso** (el canvas vive en `gr.State` o en el JSON de REST). **Sí persiste** cada query en SQLite vía `_persist_query_session` → `audit_store.save_query_session`.

Método central:

```python
search_and_answer(query, top_k=5, chat_history="", use_web_verification=True)
  → Tuple[str, str, bool, dict]
     (respuesta, historial, used_web_verification, session_state)
```

`session_state["session_id"]` queda relleno antes de devolver.

**Filosofía DB-first:** la generación usa exclusivamente modelos de `business-models-json.txt`.
Web search (`verify_claim`) solo actúa como red de seguridad en la validación.

**Pasos internos:**

1. `sanitize_input()` — elimina caracteres de control, limita longitud.
2. `extract_company_name()` — heurísticas regex (solo etiquetado, no enruta a web).
3. `similarity_search_with_score(query, k=top_k)` — top-k modelos BD más similares.
4. `build_structured_bmc_context()` — JSON para el prompt (sin contenido web).
5. `get_prompt_config()` — selecciona template por intención.
6. LLM invoke.
7. `_make_semantic_scorer()` — embeddings batch → cosine similarity por item.
8. `_validate_bmc_response()` — validación + citas `[Model #N]` + re-verificación web opcional.
9. Construye respuesta markdown con fuentes y banner.
10. `_persist_query_session()` — SQLite + hash-chain + anclas.
11. Devuelve session state (no muta estado global de proceso).

**Helpers de validación:**

| Método | Rol |
|--------|-----|
| `_make_semantic_scorer()` | Closure ConfidenceScorer vía embeddings |
| `_extract_context_items_from_results()` | Aplana items de los 9 bloques del contexto BD |
| `_build_sources_markdown()` | Tabla de modelos referenciados + score de validación |

### Métodos de persistencia

| Método | Uso |
|--------|-----|
| `save_model_to_database(bmc_data)` | Guarda modelo explícito desde session de Gradio |
| `save_model_to_json(model_data)` | JSONL + FAISS bajo `threading.RLock` + file lock. No es atómico: FAISS puede guardarse y fallar el JSONL. No-op de canvas si `ALLOW_CANVAS_PERSISTENCE=false` (SQLite de sesión/auditoría sigue activo en las consultas) |
| `validate_and_save_model(model_data, session_id=…)` | Duplicados + JSONL; eventos `canvas.*` si hay `session_id` |

---

## `bmc_parser.py` — Dominio BMC (standalone)

Sin dependencias de LangChain, Gradio ni RAG. Portable.

### Constantes

```python
BMC_MIN_ITEMS = 2   # Mínimo por bloque (padding solo si vacío)
BMC_MAX_ITEMS = 5   # Máximo por bloque
```

### Funciones principales

| Función | Entrada | Salida |
|---------|---------|--------|
| `parse_bmc_output(str)` | `"VP: A, B; CS: C, D; ..."` | `Dict[str, List[str]]` |
| `extract_bmc_blocks_from_response(str)` | Markdown o semicolon | Bloques normalizados |
| `normalize_block_items(list)` | Items crudos | 2–5 items, sin filler vacío |
| `build_bmc_document_text(title, blocks)` | Bloques | Texto para embedding FAISS |
| `prepare_documents(models)` | Lista JSONL | `[{page_content, metadata}]` |
| `load_bmc_json(path)` | Ruta JSONL | Lista de dicts |

### Claves internas vs display

```python
"value_propositions"  ↔  "Value Propositions"
"customer_segments"   ↔  "Customer Segments"
# ... 9 bloques total
```

---

## `bmc_validator.py` — Anti-alucinación

### Pipeline de validación

Constantes reales: `GROUNDED_THRESHOLD = 0.48`, `INFERRED_THRESHOLD = 0.32`, `WEB_VERIFY_MIN_SCORE = 0.4`.

```
Item del BMC
    │
    ├─ require_citations y sin [Model #X] ─► hallucinated [NO_CITATION]
    ├─ require_citations y X fuera de 1..k ► hallucinated [INVALID_CITATION]
    ├─ GENERIC_FILLER? ───────────────────► hallucinated [GENERIC]
    ├─ match FABRICATED_NUMBER_RE? ───────► hallucinated [UNVERIFIED NUMBER]
    ├─ confidence ≥ 0.48? ────────────────► grounded ✅
    ├─ confidence < 0.32? ────────────────► hallucinated [NO SOURCE]
    │                                         │
    │                                         └─► verify_claim() vía web
    │                                               │
    │                                               ├─ score ≥ 0.4 → 🌐 web verified
    │                                               └─ falla → ⚠️
    └─ 0.32 ≤ confidence < 0.48 ──────────► inferred 🔶
```

El path RAG pasa `require_citations=True` y `reference_model_count` (top-k real).
Los tests unitarios de grounding usan el default `False`.
`[INFERRED]` también exige cita. Falta de cita no se cuenta además como `[NO SOURCE]`.

**ConfidenceScorer:** inyectado desde `rag_service._make_semantic_scorer()`.
Si embeddings fallan, fallback a keyword overlap en `validate_bmc_output()`.

Un canvas es `is_reliable` cuando grounding ≥ 60 % **y** el validador cuenta 0 ítems sin anclaje (`hallucination_count == 0`). Eso no afirma que el sistema esté libre de alucinaciones.

El validador marca e identifica ítems con evidencia de anclaje insuficiente (banner y `hallucination_count`). Ese marcado permite revisarlos antes de aprobar y persistir. No garantiza que desaparezcan de la respuesta ni bloquea un guardado aprobado por el usuario.

### Serialización para Gradio / REST

```python
validation_report_to_session(report)  # BMCValidationReport → dict JSON-safe
validation_report_from_session(dict)  # dict → BMCValidationReport
empty_session_state()               # session_id, model, is_prediction, validation, company_name
```

---

## `context_builder.py` — Contexto JSON

Transforma resultados FAISS en JSON que el LLM puede comparar bloque a bloque:

```json
{
  "citation_format": "[Model #<model_id>] — append after every BMC item",
  "reference_models": [
    {
      "model_id": 1,
      "title": "Netflix",
      "similarity_score": 0.2341,
      "source": "database",
      "blocks": {
        "Value Propositions": ["Streaming", "Original content"],
        "Revenue Streams": ["Subscription", "Ads"]
      }
    }
  ]
}
```

Usa `metadata.full_data` si existe; si no, parsea `page_content`.

---

## `prompt_config.py` — Ingeniería de prompts

### Tipos de configuración

| Key | System instruction focus |
|-----|-------------------------|
| `information` | Predicción anclada, comparación block-by-block |
| `advisory` | Recomendaciones desde patrones de referencia |
| `generation` | BMC creativo adaptando bloques de modelos JSON |

### Constantes compartidas

- `GROUNDING_INSTRUCTION` — reglas anti-invención + citas `[Model #X]` + `GENERIC_FILLER` NEVER-use
- `BMC_BLOCK_INSTRUCTION` — 9 bloques, 2–5 items, calidad > cantidad
- `GENERATION_BLOCK_GUIDANCE` — instrucciones explícitas por bloque
- `format_available_items()` — constraint-based generation: recombinar items del contexto
- `prompt_template(context, query, *, available_items_md="")` — la firma de 2 args sigue funcionando

---

## `query_classifier.py` — Clasificación de intención

Scoring por patrones regex + keywords + heurísticas:

- Prefijo "what/who/tell me" → boost information
- "help/need/looking for" → boost advisory
- "create/generate" al inicio → boost generation
- Queries cortas con "app/platform" → boost generation

Retorna `ClassificationResult(query_type, confidence, matched_patterns, reasoning)`.

Tests en `tests/test_classification.py` con `@pytest.mark.parametrize`.

---

## `web_search_service.py` — Verificación web (no generación primaria)

En el flujo DB-first, solo `verify_claim` y `extract_company_name` participan
en `search_and_answer`. `retrieve_business_model` es pipeline auxiliar/legacy.

| Método | Rol en producción |
|--------|-------------------|
| `verify_claim(claim, company)` | Red de seguridad en `bmc_validator` → `(bool, score)` |
| `extract_company_name(query)` | Detecta empresa en query (etiquetado, no enrutamiento) |
| `search_business_model(company)` | DuckDuckGo text search (interno) |
| `retrieve_business_model(query)` | Legacy: web → LLM → BMC estructurado |
| `_limit_and_score_blocks()` | Normaliza 2–5 items; `position_factor` usa `len(items)` |

---

## `api_config.py` — Configuración de APIs

```python
APIConfigService.get_api_config(prefer_deepseek=True)
```

Prioridad:
1. DeepSeek LLM + OpenAI embeddings (ambas keys)
2. OpenAI para todo (`gpt-5-mini` + `text-embedding-3-small`, solo `OPENAI_API_KEY`)
3. `{}` vacío si no hay keys

---

## Extensión del sistema

| Quiero... | Dónde tocar |
|-----------|-------------|
| Cambiar prompts | `prompt_config.py` |
| Añadir tipo de query | `query_classifier.py` + `prompt_config.py` |
| Endurecer validación | `bmc_validator.py` → `GENERIC_FILLER`, thresholds |
| Nuevo formato BMC | `bmc_parser.py` |
| Cambiar UI | `gradio_ui.py` |
| Nueva ruta REST | `api.py` + tests en `tests/test_e2e.py` |
| Nuevo evento de auditoría | `audit_store.append_session_event` |
| Nuevo sink de ancla | `audit_anchor.py` + `settings.audit_anchor_sinks` |
| Auth / rate limit | `security.py` + `settings.py` |
| Bloquear persistencia de canvas | `ALLOW_CANVAS_PERSISTENCE` + `persist_lock.py` |
| Nuevo provider LLM | `api_config.py` + `LLMService` |

---

## Dependencias principales

```
fastapi / uvicorn     → HTTP (REST + mount Gradio)
httpx                 → Jira / Rekor / S3
langchain-openai      → ChatOpenAI, OpenAIEmbeddings
langchain-community   → FAISS vector store
gradio                → UI web en "/"
faiss-cpu             → Similarity search
duckduckgo-search     → Web search
pytest                → Tests
```
