"""
Constructor de contexto estructurado en JSON para prompts LLM.

Problema que resuelve:
    Antes, los modelos de referencia se inyectaban como texto plano. El LLM
    tenía dificultad para comparar bloques BMC entre empresas (ej. fusionar
    los "Channels" de Spotify con los de Netflix).

Solución:
    Serializar cada modelo recuperado con sus 9 bloques como JSON anidado.
    prompt_config.py inyecta este JSON en los templates para que el modelo
    analice patrones block-by-block.

Entrada:
    Lista de tuplas (Document|result, similarity_score) de FAISS.

Salida:
    String JSON con estructura
    {"citation_format": "[Model #<model_id>]", "reference_models": [{model_id, title, blocks, ...}]}
"""

import json
from typing import Any, Dict, List, Tuple

from bmc_parser import BMC_KEYS, extract_bmc_blocks_from_response


def _blocks_to_display_names(blocks: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """
    Convierte claves internas (snake_case) a nombres display del BMC.

    Filtra placeholders ("Not available", "N/A") para no contaminar el contexto.
    """
    display_blocks: Dict[str, List[str]] = {}
    for internal_key, display_name in BMC_KEYS:
        items = blocks.get(internal_key, [])
        real_items = [
            i for i in items
            if i.strip().lower() not in ("not available", "n/a", "no data")
        ]
        if real_items:
            display_blocks[display_name] = real_items
    return display_blocks


def build_structured_bmc_context(
    results_with_scores: List[Tuple[Any, float]],
) -> str:
    """
    Serializa modelos recuperados como JSON estructurado por bloques BMC.

    Args:
        results_with_scores: Resultados de FAISS similarity_search_with_score.
            Cada result debe tener .metadata (title, full_data, source) y .page_content.

    Returns:
        JSON string indentado listo para inyectar en el prompt del LLM.
    """
    models: List[Dict[str, Any]] = []

    for i, (result, score) in enumerate(results_with_scores, 1):
        metadata = getattr(result, "metadata", None) or {}
        # Preferir bloques ya parseados en metadata; si no, extraer del page_content
        blocks = metadata.get("full_data")
        if not blocks:
            page_content = getattr(result, "page_content", "") or ""
            blocks = extract_bmc_blocks_from_response(page_content)

        models.append({
            "model_id": i,
            "title": metadata.get("title", "Unknown"),
            "similarity_score": round(float(score), 4),
            "source": metadata.get("source", "database"),
            "blocks": _blocks_to_display_names(blocks),
        })

    return json.dumps(
        {
            "citation_format": "[Model #<model_id>] — append after every BMC item",
            "reference_models": models,
        },
        indent=2,
        ensure_ascii=False,
    )
