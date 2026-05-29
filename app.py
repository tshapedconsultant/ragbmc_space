"""
Punto de entrada de la aplicación RAG Business Model Canvas.

Autor: Andrés Lage
Licencia: GNU GPL v3.0 — ver LICENSE

Responsabilidad única: inicializar servicios y lanzar la interfaz Gradio.
No contiene lógica de negocio — toda la orquestación vive en rag_service.py
y la presentación en gradio_ui.py.

Flujo de arranque:
    1. RAGService  → carga JSONL, construye índice FAISS, configura LLM/embeddings
    2. RAGApplication → envuelve el servicio con métodos de consulta y persistencia
    3. create_interface → construye la UI con gr.State() por sesión de navegador
    4. interface.launch → servidor HTTP (puerto vía env PORT, default 8080)

Variables de entorno relevantes:
    PORT                Puerto HTTP (Cloud Run inyecta 8080)
    GRADIO_SERVER_NAME  Host de bind. Default 127.0.0.1 (dev local seguro).
                        El Dockerfile lo fija a 0.0.0.0 para Docker/Cloud Run.
"""

import logging
import os

import gradio as gr

from rag_service import RAGService, RAGApplication
from gradio_ui import create_interface

logger = logging.getLogger(__name__)


def main():
    """Inicializa servicios compartidos y arranca el servidor Gradio."""
    logger.info("Initializing RAG services...")
    # Singleton de infraestructura: LLM + FAISS + modelos BMC (compartido entre sesiones)
    rag_service = RAGService()
    # Orquestador stateless en consultas — el estado por usuario vive en gr.State()
    rag_app = RAGApplication(rag_service)

    interface = create_interface(rag_app)
    logger.info("Starting RAG Q&A system...")

    port = int(os.getenv("PORT", 8080))
    # Default a 127.0.0.1 para dev local (no expone el servidor a la red).
    # En contenedores el Dockerfile fija GRADIO_SERVER_NAME=0.0.0.0 para que
    # Cloud Run / Docker puedan enrutar el tráfico externo.
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    interface.launch(
        server_name=server_name,
        server_port=port,
        share=False,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Failed to launch application: {e}")
        raise
