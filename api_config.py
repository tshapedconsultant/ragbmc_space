"""
Configuración de API keys — módulo sin dependencias externas.

Centraliza la lógica de selección de proveedor LLM/embeddings para que
rag_service.py y los tests puedan importarlo sin cargar LangChain.

Estrategia de fallback:
    1. DeepSeek (LLM) + OpenAI (embeddings) — preferido, más económico
    2. OpenAI para ambos (gpt-5-mini + text-embedding-3-small) — si DeepSeek no está disponible
    3. Dict vacío — sin keys configuradas
"""

import os
from typing import Dict


class APIConfigService:
    """Detecta API keys en el entorno y devuelve la configuración óptima."""

    @staticmethod
    def get_api_config(prefer_deepseek: bool = True) -> Dict[str, str]:
        """
        Construye el dict de configuración según las keys disponibles.

        Args:
            prefer_deepseek: Si True y ambas keys existen, usa DeepSeek como LLM.

        Returns:
            Dict con llm_api_key, embedding_api_key, base URLs, model names y provider.
            Dict vacío si no hay ninguna key válida.
        """
        deepseek_key = os.getenv("DEEPSEEK_API_KEY")
        openai_key = os.getenv("OPENAI_API_KEY")

        # Configuración híbrida: LLM barato + embeddings de calidad
        if prefer_deepseek and deepseek_key and openai_key:
            return {
                "llm_api_key": deepseek_key,
                "embedding_api_key": openai_key,
                "llm_base_url": "https://api.deepseek.com/v1",
                "embedding_base_url": "https://api.openai.com/v1",
                "model_name": "deepseek-chat",
                "embedding_model": "text-embedding-3-small",
                "provider": "DeepSeek + OpenAI Embeddings",
            }
        # Fallback: todo OpenAI
        elif openai_key:
            return {
                "llm_api_key": openai_key,
                "embedding_api_key": openai_key,
                "llm_base_url": "https://api.openai.com/v1",
                "embedding_base_url": "https://api.openai.com/v1",
                "model_name": "gpt-5-mini",
                "embedding_model": "text-embedding-3-small",
                "provider": "OpenAI",
            }
        return {}
