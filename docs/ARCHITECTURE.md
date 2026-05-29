# Referencia de arquitectura y código

Documento técnico complementario al [README](../README.md). Describe cada módulo, sus responsabilidades y los puntos de extensión.

---

## `app.py` — Punto de entrada

```python
RAGService()          # Singleton: LLM + FAISS + modelos BMC
RAGApplication(svc)   # Orquestador de consultas
create_interface(app) # UI Gradio
interface.launch()    # Servidor HTTP
```

No contiene lógica de negocio. Solo cableado y configuración de puerto/host vía env vars.

---

## `gradio_ui.py` — Capa de presentación

### Estado por sesión (`gr.State`)

**Problema resuelto:** antes, `_last_retrieved_model` vivía en la instancia global `RAGApplication`. Con dos usuarios concurrentes, el canvas del Usuario A se sobrescribía.

**Solución:** cada navegador tiene su propio `session_state`:

```python
session_state = gr.State(empty_session_state())
# Estructura:
{
    "model": {"instruction": str, "output": str} | None,
    "is_prediction": bool,
    "validation": dict | None   # serializado desde BMCValidationReport
}
```

### Funciones clave

| Función | Rol |
|---------|-----|
| `_canvas_values_from_session()` | Convierte session → 9 strings para textboxes |
| `rag_search_wrapper()` | Llama `search_and_answer(top_k, use_web_verification)`, devuelve canvas + session |
| `save_approved_bmc()` | Parsea textboxes, limpia marcadores ✅⚠️, guarda vía `validate_and_save_model()` |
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
Orquestador principal. **Stateless** — no guarda modelo ni historial por usuario.

Método central:

```python
search_and_answer(query, top_k=5, chat_history="", use_web_verification=True)
  → Tuple[str, str, bool, dict]
     (respuesta, historial, used_web_verification, session_state)
```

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
8. `_validate_bmc_response()` — validación + re-verificación web opcional.
9. Construye respuesta markdown con fuentes y banner.
10. Devuelve session state (no muta estado global).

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
| `save_model_to_json(model_data)` | Persistencia JSONL + FAISS (sin estado global) |
| `validate_and_save_model(model_data)` | Valida duplicados + guarda con mensaje de feedback |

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

```
Item del BMC
    │
    ├─ confidence_scorer(item) ≥ 0.55? ──► grounded ✅
    ├─ en GENERIC_FILLER? ─────────────────► hallucinated [GENERIC]
    ├─ match FABRICATED_NUMBER_RE? ────────► hallucinated [UNVERIFIED NUMBER]
    ├─ confidence < 0.35? ─────────────────► hallucinated [NO SOURCE]
    │                                         │
    │                                         └─► verify_claim() vía web
    │                                               │
    │                                               ├─ score ≥ 0.4 → 🌐 web verified
    │                                               └─ falla → ⚠️
    └─ 0.35 ≤ confidence < 0.55 ───────────► inferred 🔶
```

**ConfidenceScorer:** inyectado desde `rag_service._make_semantic_scorer()`.
Si embeddings fallan, fallback a keyword overlap en `validate_bmc_output()`.

### Serialización para Gradio

```python
validation_report_to_session(report)  # BMCValidationReport → dict JSON-safe
validation_report_from_session(dict)  # dict → BMCValidationReport
empty_session_state()               # estado inicial por navegador
```

---

## `context_builder.py` — Contexto JSON

Transforma resultados FAISS en JSON que el LLM puede comparar bloque a bloque:

```json
{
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

- `GROUNDING_INSTRUCTION` — reglas anti-invención
- `BMC_BLOCK_INSTRUCTION` — 9 bloques, 2–5 items, calidad > cantidad
- `GENERATION_BLOCK_GUIDANCE` — instrucciones explícitas por bloque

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
| Nuevo provider LLM | `api_config.py` + `LLMService` |

---

## Dependencias principales

```
langchain-openai      → ChatOpenAI, OpenAIEmbeddings
langchain-community   → FAISS vector store
gradio                → UI web
faiss-cpu             → Similarity search
duckduckgo-search     → Web search
pytest                → Tests
```
