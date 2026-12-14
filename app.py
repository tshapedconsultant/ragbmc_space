"""
Punto de entrada de la aplicación RAG Business Model Canvas.

Autor: Andrés Lage
SPDX-License-Identifier: Apache-2.0

Arranque:
    1. RAGService       → JSONL + FAISS + LLM/embeddings
    2. RAGApplication   → orquestación de consulta, validación y persistencia
    3. FastAPI          → /search_and_answer, /export-evidence, /audit, rate limit + auth
    4. Gradio UI        → montada en "/" si ENABLE_GRADIO_UI (estado por sesión via gr.State)

Variables de entorno relevantes:
    PORT, GRADIO_SERVER_NAME, ENABLE_GRADIO_UI
    API_ACCESS_TOKEN, API_RATE_LIMIT_PER_MINUTE, TRUSTED_PROXIES
    ALLOW_CANVAS_PERSISTENCE, DATA_STORE, AUDIT_ANCHOR_SINKS
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import uvicorn
from dotenv import load_dotenv

load_dotenv("variables.env")
load_dotenv(".env", override=True)

from api import create_app
from rag_service import RAGApplication, RAGService

logger = logging.getLogger(__name__)


def build_app(*, mount_ui: Optional[bool] = None):
    """Initialize shared services and return the FastAPI application."""
    logger.info("Initializing RAG services...")
    rag_service = RAGService()
    rag_app = RAGApplication(rag_service)
    return create_app(rag_app, mount_ui=mount_ui)


def main():
    """Inicializa servicios compartidos y arranca FastAPI (+ Gradio si está habilitado)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    app = build_app()
    logger.info("Starting RAG Q&A system...")

    port = int(os.getenv("PORT", 8080))
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    uvicorn.run(app, host=server_name, port=port, log_level="info")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Failed to launch application: {e}")
        raise
