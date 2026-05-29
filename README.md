<div align="center">

# 🧩 RAG Business Model Canvas Generator

**Genera, analiza y valida Business Model Canvas anclados en una base de modelos curados — sin alucinaciones.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)](https://github.com/facebookresearch/faiss)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek%20%2B%20OpenAI%20Embeddings-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tests](https://img.shields.io/badge/tests-138%20passing-2ea44f)](#-tests)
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
| 👥 **Estado por sesión** | `gr.State()` — backend stateless, seguro para usuarios concurrentes |
| 💾 **Persistencia anti-duplicados** | Guarda modelos aprobados en JSONL + FAISS sin duplicar el índice |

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
│                         app.py (entry point)                       │
└──────────────────────────────┬────────────────────────────────────┘
                               │
                ┌──────────────┴──────────────┐
                ▼                              ▼
       ┌────────────────┐            ┌────────────────┐
       │  gradio_ui.py  │            │ rag_service.py │
       │ (presentación) │◄───────────│  (lógica RAG)  │
       └───────┬────────┘            └───────┬────────┘
               │ gr.State()                  ├── api_config.py        (DeepSeek + OpenAI)
               │ por sesión                  ├── context_builder.py   (JSON del contexto)
               │                             ├── prompt_config.py      (prompts por intención)
               │                             ├── query_classifier.py   (information/advisory/generation)
               │                             ├── web_search_service.py (verify_claim + empresa)
               │                             ├── bmc_parser.py          (parseo/normalización)
               │                             └── bmc_validator.py       (grounding + anti-alucinación)
               ▼
       Canvas BMC + Q&A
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
| **Entry** | `app.py` | Arranque: servicios + Gradio |
| **UI** | `gradio_ui.py` | Componentes Gradio, event handlers, estado de sesión |
| **Aplicación** | `RAGApplication` | Orquestación: búsqueda → LLM → validación → guardado |
| **Servicios** | `RAGService`, `LLMService`, `VectorStoreService` | LLM, embeddings, FAISS |
| **Dominio BMC** | `bmc_parser.py` | Parseo, normalización 2–5 items, documentos |
| **Validación** | `bmc_validator.py` | Grounding score semántico + re-verificación web |
| **Contexto** | `context_builder.py` | Serialización JSON de modelos recuperados |
| **Prompts** | `prompt_config.py` | System instructions + templates por tipo de query |
| **Clasificación** | `query_classifier.py` | Detección de intención |
| **Config** | `api_config.py` | DeepSeek + OpenAI / fallback |

---

## 📁 Estructura del proyecto

```
ragbmc_space/
├── app.py                    # Punto de entrada (servicios + launch Gradio)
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
├── tests/                    # Suite pytest (138 tests)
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
    participant G as gradio_ui
    participant R as RAGApplication
    participant W as WebSearch
    participant F as FAISS
    participant L as LLM
    participant E as Embeddings
    participant V as bmc_validator

    U->>G: Query + top_k
    G->>R: search_and_answer()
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
    R-->>G: respuesta + session state
    G-->>U: Answer + Canvas marcado (cabecera dinámica)
```

1. **Sanitización** del input del usuario.
2. **Pre-check de empresa** — si se detecta un nombre y no está en BD, se verifica su existencia vía web.
3. **Clasificación** de la query (information / advisory / generation).
4. **Recuperación** de los **top-k modelos únicos** más similares (default: 5), con query enriquecida (`company_name` + industry hints).
5. **Contexto JSON** con bloques BMC estructurados por modelo de referencia.
6. **Generación** LLM adaptando patrones de los modelos recuperados (block-by-block).
7. **Validación semántica block-aware** de cada item (cosine similarity vs. contexto del mismo bloque).
8. **Re-verificación web** opcional de items marcados como `[NO SOURCE]`.
9. **Respuesta** con banner de confianza + canvas poblado vía `gr.State()`.

---

## 🛡️ Capas anti-alucinación

### Capa 1 — Prompts anclados (`prompt_config.py`)

`GROUNDING_INSTRUCTION` se inyecta en los 3 tipos de prompt:

- Cada item debe ser trazable al **mismo bloque BMC** de los modelos de referencia.
- Reutiliza el *wording* propio de los modelos; evita lenguaje de marketing vago.
- Items cortos y específicos (noun phrases); usa `[INFERRED]` con moderación.
- **Prohibido** inventar cifras sin fuente.

### Capa 2 — Validación post-LLM (`bmc_validator.py`)

| Check | Qué detecta |
|-------|-------------|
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

> 🔒 **Nunca** subas `.env` ni `variables.env` a GitHub. Usa `.env.example` como plantilla.
>
> 🌐 **Bind seguro por defecto:** en dev local el servidor escucha solo en `127.0.0.1` (no se expone a la red). En contenedores, el `Dockerfile` exporta `GRADIO_SERVER_NAME=0.0.0.0` para que Docker / Cloud Run puedan enrutar el tráfico externo.

El sistema prioriza **DeepSeek + OpenAI Embeddings** si ambas keys están presentes. Si solo hay `OPENAI_API_KEY`, usa **gpt-5-mini** como LLM y **text-embedding-3-small** para embeddings.

---

## 💻 Uso

```bash
python app.py
```

Abre `http://127.0.0.1:8080` (o el puerto configurado).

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

## ✅ Tests

```bash
python -m pytest tests/ -v        # 138 tests
```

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

---

## 🐳 Despliegue Docker / Cloud Run

```bash
docker build -t ragbmc .
docker run -p 8080:8080 --env-file .env ragbmc
```

Compatible con **Google Cloud Run** (`PORT` se inyecta automáticamente; el `Dockerfile` fija `GRADIO_SERVER_NAME=0.0.0.0`).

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

## 📚 Documentación adicional

- [QUICK_START.md](QUICK_START.md) — Instalación paso a paso
- [BUSINESS_MODELS.md](BUSINESS_MODELS.md) — Formato de la base de datos BMC
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Referencia detallada de módulos y código

<div align="center">

**Hecho con 🧩 por [Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

</div>
