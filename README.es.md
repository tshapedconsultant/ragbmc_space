<div align="center">

# 🧩 RAG Business Model Canvas Generator

**Genera, analiza y valida Business Model Canvas anclados en una base de modelos curados — con validación determinista de anclaje y trazabilidad auditable.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio&logoColor=white)](https://gradio.app/)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-0467DF)](https://github.com/facebookresearch/faiss)
[![LLM](https://img.shields.io/badge/LLM-DeepSeek%20%2B%20OpenAI%20Embeddings-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tests](https://img.shields.io/badge/tests-pytest-2ea44f)](#-tests)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**Autor:** [Andrés Lage](https://github.com/tshapedconsultant) · **GitHub:** [@tshapedconsultant](https://github.com/tshapedconsultant) · **Licencia:** [Apache-2.0](LICENSE)

</div>

---

Sistema **RAG (Retrieval-Augmented Generation)** que responde preguntas sobre modelos de negocio, genera **Business Model Canvas (BMC)** nuevos a partir de los modelos curados más similares, y **marca e identifica ítems con evidencia de anclaje insuficiente, permitiendo revisarlos antes de la aprobación y la persistencia**.

> 🎯 **Filosofía DB-first:** la generación se ancla *siempre* en la base de conocimiento (**34 modelos BMC** + índice **FAISS**). La búsqueda web es solo una **red de seguridad** para verificar ítems sin fuente y comprobar la existencia de empresas — nunca la fuente primaria de generación.
>
> Este README **no** afirma que el sistema esté libre de alucinaciones. Afirma que el validador marca e identifica ítems con evidencia de anclaje insuficiente, permitiendo revisarlos antes de la aprobación y la persistencia.

English README: [README.md](README.md).

---

## 📑 Tabla de contenidos

- [Características](#-características)
- [Capturas de pantalla](#-capturas-de-pantalla)
- [Demo rápida](#-demo-rápida)
- [Arquitectura](#-arquitectura)
- [Estructura del proyecto](#-estructura-del-proyecto)
- [Flujo de una consulta](#-flujo-de-una-consulta)
- [Capas de validación de anclaje](#-capas-de-validación-de-anclaje)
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
| 🌐 **Verificación web (safety net)** | Pre-check de existencia de empresa + `verify_claim()` para ítems `[NO SOURCE]` |
| 🎨 **Canvas interactivo** | 9 bloques BMC editables con indicadores ✅ 🌐 🔶 ⚠️ ❓ y cabecera dinámica |
| 👥 **Estado por sesión** | `gr.State()` en el navegador + `session_id` persistido en SQLite |
| 💾 **Persistencia anti-duplicados** | Guarda modelos aprobados en JSONL + FAISS; rechaza `instruction` duplicada |
| 📦 **Evidence pack** | `GET /export-evidence/{session_id}` — paquete comprobable por integridad (grounding + fuentes + SHA-256). El hash comprueba integridad; no es una firma digital |
| 🔗 **Audit log hash-chained** | SQLite (`audit_events`) con SHA-256 + anclas Jira (dry-run) / Rekor / S3 |
| 🛡️ **Rate limit + API key** | REST y Gradio: `X-API-Key` / Bearer si `API_ACCESS_TOKEN` está definida; tope por IP/key |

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

Ver el diagrama y las tablas en [README.md](README.md#-architecture). Resumen:

- `app.py` arranca FastAPI y, si `ENABLE_GRADIO_UI` es true, monta Gradio en `/`.
- Generación DB-first: solo `business-models-json.txt` + FAISS. La web no es fuente del canvas.
- `bmc_validator.py` marca e identifica ítems con evidencia de anclaje insuficiente. Ese marcado permite revisarlos; no garantiza que desaparezcan de la respuesta ni bloquea un guardado aprobado por el usuario.
- `persist_lock.py` serializa escrituras JSONL/FAISS. No es una transacción atómica ni consistencia entre procesos con índices FAISS independientes.

---

## 📁 Estructura del proyecto

Igual que [README.md](README.md#-project-structure). `LICENSE` es **Apache-2.0**. No hay `app_enhanced.py`.

---

## 🔄 Flujo de una consulta

1. **Sanitización** del input.
2. **Pre-check de empresa** si el nombre no está en BD.
3. **Clasificación** (information / advisory / generation).
4. **Recuperación** top-k modelos únicos (default 5).
5. **Contexto JSON** por bloque BMC.
6. **Generación** LLM adaptando patrones recuperados.
7. **Validación semántica block-aware**.
8. **Re-verificación web** opcional de `[NO SOURCE]`.
9. **Persistencia** SQLite + `session_id`.

---

## 🛡️ Capas de validación de anclaje

Reducen invención no anclada y dejan un rastro de auditoría. **No** certifican que la salida esté libre de alucinaciones.

Umbrales: grounded `≥ 0.48` ✅ · inferred `0.32–0.48` 🔶 · sin fuente `< 0.32` ⚠️ `[NO SOURCE]`.

Un canvas es `is_reliable` cuando **grounding score ≥ 60 %** *y* el validador cuenta **0 ítems sin anclaje** (`hallucination_count == 0`). Ese campo es una métrica del validador, no una garantía de ausencia de alucinaciones.

---

## 📦 Instalación

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
python -m venv venv
venv\Scripts\activate          # Windows; en Unix: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Guía: [QUICK_START.md](QUICK_START.md).

---

## ⚙️ Configuración

| Variable | Default | Notas |
|----------|---------|--------|
| `OPENAI_API_KEY` | — | Obligatoria (embeddings `text-embedding-3-small` + fallback LLM **gpt-5-mini**) |
| `DEEPSEEK_API_KEY` | — | LLM principal si está presente |
| `API_ACCESS_TOKEN` | vacío | Si está definida, REST **y Gradio** exigen token o HTTP Basic |
| `ENABLE_GRADIO_UI` | `true` | `false` para Cloud Run solo-API |
| `ALLOW_CANVAS_PERSISTENCE` | `true` | En público/multi-instancia, `false` bloquea el guardado del canvas en JSONL/FAISS (403). Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite |
| `API_RATE_LIMIT_PER_MINUTE` | `60` | REST y búsquedas/guardado Gradio |

Plantilla completa: [`.env.example`](.env.example).

### El lock de persistencia no es una transacción

`persist_lock.py` serializa las escrituras de canvas en JSONL y FAISS con un lock de proceso y un fichero de exclusión. El lock no es una transacción y no hace consistentes esos dos almacenes entre procesos:

- Cada proceso mantiene su propio índice FAISS en memoria.
- Un proceso puede esperar el lock y después guardar un índice construido desde una copia en memoria ya obsoleta.
- JSONL y FAISS no son una transacción atómica. El guardado de FAISS puede tener éxito y la escritura JSONL fallar.
- Los tests cubren hilos que comparten una instancia y la exclusión del fichero de lock. No cubren dos procesos con índices FAISS independientes.
- Un Cloud Run público o multi-instancia debe usar `ALLOW_CANVAS_PERSISTENCE=false`.
- `ALLOW_CANVAS_PERSISTENCE=false` bloquea el guardado del canvas en JSONL/FAISS (`/save-canvas` devuelve 403). Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite. La variable no desactiva todas las escrituras a disco.

---

## 💻 Uso

```bash
python app.py
```

UI en `http://127.0.0.1:8080` si Gradio está habilitado. REST en el mismo puerto.

---

## 🔌 API REST

Si `API_ACCESS_TOKEN` está vacía, REST queda abierto (demo local). Si está definida, todo salvo `/health` exige `X-API-Key` / Bearer. Con token **y** UI activa, Gradio no es anónimo. `ENABLE_GRADIO_UI=false` para API-only.

`POST /save-canvas/{session_id}` → **403** si `ALLOW_CANVAS_PERSISTENCE=false` (no escribe JSONL/FAISS). Las consultas siguen escribiendo sesiones y auditoría en SQLite.

`GET /export-evidence/{session_id}` devuelve un paquete de evidencia comprobable por integridad (JSON canónico + SHA-256). El hash detecta ediciones; no es una firma digital y el proyecto no añade una clave de firma.

---

## ✅ Tests

```bash
python -m pytest tests/ -q
```

CI: Python 3.11 y 3.12. LLM, embeddings, FAISS y web search van stubbeados: no hacen falta API keys.

**Conteo verificado offline:** **208** tests con `python -m pytest tests/ -q` (sin proveedores de red).

La tabla de qué prueba cada archivo sin llamar a OpenAI está en [README.md](README.md#-tests).

---

## 🐳 Despliegue Docker / Cloud Run

```bash
docker build -t ragbmc .
docker run -p 8080:8080 --env-file .env ragbmc
```

En un despliegue público:

- `API_ACCESS_TOKEN` + `API_RATE_LIMIT_PER_MINUTE`.
- `ENABLE_GRADIO_UI=false` para no dejar la UI abierta quemando cuota.
- Un Cloud Run público o multi-instancia debe usar `ALLOW_CANVAS_PERSISTENCE=false`. `/save-canvas` devuelve 403. Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite; la variable no desactiva todas las escrituras a disco.
- **SQLite, FAISS y el JSONL son ficheros locales.** Se pierden al reiniciar Cloud Run. Cada proceso tiene su propio índice FAISS en memoria, y el lock no convierte JSONL y FAISS en una transacción atómica ni los hace consistentes entre procesos. No son un almacén durable multi-instancia.

---

## 🧭 Tipos de consulta

| Tipo | Ejemplos | Comportamiento |
|------|----------|----------------|
| **Information** | "What is…", "Tell me about…" | Análisis anclado + predicción si la empresa no está en BD |
| **Advisory** | "How can I…", "Should I…" | Recomendaciones desde modelos de referencia |
| **Generation** | "Create a BMC…", "Business model for…" | BMC completo para una idea nueva |

---

## 🤝 Contribuir

1. Fork.
2. Rama: `git checkout -b feature/mi-mejora`
3. Tests: `python -m pytest tests/ -v`
4. Pull Request.

---

## 📄 Licencia

Copyright © 2026 **[Andrés Lage](https://github.com/tshapedconsultant)** · [@tshapedconsultant](https://github.com/tshapedconsultant)

Licenciado bajo [Apache License 2.0](LICENSE). Ver [`LICENSE`](LICENSE) para el texto completo.

---

## Desarrollo asistido por IA

`AGENTS.md` y `.cursor/rules/00-project-guardrails.mdc` fijan el límite: la base curada es la fuente, el validador marca e identifica ítems con evidencia de anclaje insuficiente, y la búsqueda web no genera el canvas.

Este README no afirma ausencia total de alucinaciones. Afirma que el validador marca esos ítems para revisarlos antes de aprobarlos y persistirlos.

## 📚 Documentación adicional

- [README.md](README.md) — English (primary)
- [QUICK_START.md](QUICK_START.md)
- [BUSINESS_MODELS.md](BUSINESS_MODELS.md)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
