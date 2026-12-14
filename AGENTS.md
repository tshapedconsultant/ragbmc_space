# Instrucciones para agentes — RAG Business Model Canvas

Este archivo es la fuente de instrucciones. `.cursor/rules/00-project-guardrails.mdc` solo remite aquí.

## Propósito y arquitectura

RAG que responde sobre modelos de negocio, propone un Business Model Canvas y comprueba que los bloques del LLM tengan anclaje en la base curada. La generación es DB-first: 34 modelos BMC más un índice FAISS. La búsqueda web (`web_search_service.py`) solo verifica ítems sin fuente. No es la fuente primaria.

No es un sistema certificado contra alucinaciones. Las capas de `bmc_validator.py`, `context_builder.py` y `audit_store.py` reducen invención no anclada y dejan un rastro local. La cadena de hashes es tamper-evident, no un archivo WORM.

## Estructura y entradas

| Ruta | Rol |
| --- | --- |
| `app.py` | Arranque: servicios, uvicorn, FastAPI y Gradio en `/` si `ENABLE_GRADIO_UI`. |
| `api.py` | Rutas REST. |
| `rag_service.py` | Recuperación y generación. |
| `bmc_parser.py`, `bmc_validator.py` | Parseo y validación del canvas. |
| `query_classifier.py` | Clasificación de la consulta antes de elegir el camino. |
| `prompt_config.py` | Textos de prompt. Un cambio aquí exige un test de la capa que lo consume. |
| `security.py` | Controles de entrada (REST + Gradio). |
| `persist_lock.py` | Lock de proceso y fichero para JSONL/FAISS. |
| `audit_store.py`, `audit_anchor.py`, `evidence_pack.py` | Auditoría y evidencia. |
| `settings.py`, `api_config.py` | Configuración. Secretos solo por entorno. |
| `tests/` | pytest. `test_e2e.py` stubbea LLM, embeddings, FAISS y web search. |
| `.github/workflows/ci.yml` | Python 3.11 y 3.12. `python -m pytest tests/ -v`. |

## Comandos

```bash
python -m venv .venv
pip install -r requirements.txt
python -m pytest tests/ -v
python app.py
```

El primer `python app.py` puede crear `faiss_index/`. CI no llama a DeepSeek ni a OpenAI: los tests sustituyen esos clientes. No hace falta una API key para pytest.

No hay job de lint en CI.

## Reglas de diseño

- Inspecciona el módulo y el test que cubre ese camino antes de editar.
- El clasificador decide el camino de la consulta. El validador marca e identifica ítems con evidencia de anclaje insuficiente; el LLM no autoriza ese anclaje.
- No conviertas la búsqueda web en la fuente del canvas.
- No afirmes "sin alucinaciones" en el README. La formulación válida es la del código: el validador marca e identifica ítems con evidencia de anclaje insuficiente, permitiendo revisarlos antes de la aprobación y la persistencia.
- Un cambio de prompt, de herramienta o de routing lleva un test que fije el comportamiento nuevo.
- No borres stubs de `test_e2e.py` para "probar de verdad" contra la red en CI.

## Seguridad, privacidad y secretos

- Plantilla: `.env.example`. No subas `.env` ni claves de DeepSeek, OpenAI o de anclas (Jira, Rekor, S3).
- Los modelos BMC del repositorio son material de negocio curado, no datos personales de clientes.
- No registres prompts completos con datos que el usuario pegue si el código actual no lo hace.
- No ejecutes SQL o código devuelto por el modelo. Este servicio no tiene un ejecutor de código.

## Validación antes de aceptar código generado

1. `python -m pytest tests/ -v` pasa sin red de proveedor.
2. Un canvas de prueba sin fuente en la base sigue siendo marcado por el validador (ítems con evidencia insuficiente). El marcado no garantiza que desaparezcan de la respuesta ni bloquea un guardado aprobado por el usuario.
3. El README y `docs/ARCHITECTURE.md` no prometen una garantía que el test no cubre.
4. El hash de evidencia se calcula como ya hace `evidence_pack.py`. No se edita a mano.

## Límites

- Demo de portfolio. Python de CI: 3.11 y 3.12.
- El índice FAISS se genera en local; no asumas que el clon ya lo trae.
- Anclas externas en dry-run no son conservación legal.
- En Cloud Run, SQLite / FAISS / JSONL son disco efímero y no son un almacén durable multi-instancia. Usa `ENABLE_GRADIO_UI=false` y `ALLOW_CANVAS_PERSISTENCE=false` en un despliegue público API-only.
- El lock de `persist_lock.py` no es una transacción. Cada proceso tiene su propio índice FAISS en memoria; puede esperar el lock y guardar una copia obsoleta. FAISS y JSONL no se escriben de forma atómica. Los tests cubren hilos de una instancia y la exclusión del fichero, no dos procesos con índices independientes.
- `ALLOW_CANVAS_PERSISTENCE=false` bloquea el guardado del canvas en JSONL/FAISS (403). Las consultas siguen escribiendo sesiones y eventos de auditoría en SQLite. No desactiva todas las escrituras a disco.
