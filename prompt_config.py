"""
Configuración de prompts por tipo de consulta.

Flujo:
    1. query_classifier.py clasifica la intención (information/advisory/generation)
    2. get_prompt_config() selecciona el PromptConfig correspondiente
    3. prompt_template(context_json, query) construye el user prompt
       (2 positional args; optional kw-only available_items_md)
    4. system_instruction se antepone como reglas globales del LLM

El contexto (`context`) es JSON estructurado generado por context_builder.py,
NO texto plano. Esto permite al LLM comparar bloques BMC entre modelos de referencia.

Constantes de grounding:
    GROUNDING_INSTRUCTION    — reglas anti-invención (Capa 1 anti-alucinación)
    BMC_BLOCK_INSTRUCTION    — 9 bloques obligatorios, 2-5 items por bloque
    GENERATION_BLOCK_GUIDANCE — instrucciones block-by-block para queries creativas
    format_available_items() — constraint-based generation (recombinar items del contexto)
    format_banned_phrases()  — misma lista GENERIC_FILLER que el validador
"""

import json
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass

from bmc_parser import BMC_KEYS
from bmc_validator import GENERIC_FILLER
from query_classifier import get_query_type, QueryType


AVAILABLE_ITEMS_HEADING = "AVAILABLE ITEMS BY BLOCK"
AVAILABLE_ITEMS_MAX_PER_BLOCK = 15

_SKIP_ITEM_TEXT = frozenset({
    "not available",
    "n/a",
    "no data",
    "insufficient data",
})


def format_banned_phrases() -> str:
    """Negative constraint text sourced from GENERIC_FILLER (single shared list)."""
    phrases = ", ".join(f'"{p}"' for p in sorted(GENERIC_FILLER))
    return (
        "NEVER use these generic filler phrases "
        f"(the validator flags them [GENERIC]): {phrases}."
    )


GROUNDING_INSTRUCTION = f"""
CRITICAL GROUNDING RULES (precision matters more than completeness):
- Every item MUST be traceable to the SAME BMC block of the reference models in the
  context (e.g. a Revenue Streams item must come from a reference model's Revenue
  Streams, not from another block).
- After EACH item, append a citation [Model #X] where X is the model_id of the
  reference model in the JSON context (or the [Model #N] tag on AVAILABLE ITEMS)
  whose matching BMC block supports the item.
- Reuse the reference models' OWN wording/concepts. Do not paraphrase into vague
  marketing language.
- Each item is a SHORT, SPECIFIC noun phrase (2–7 words). No markdown **bold**, no
  trailing " — adapted from..." rationale.
- If an item is NOT directly supported by any reference model's matching block but is
  a reasonable inference, prefix it with [INFERRED] AND still cite the closest model
  (e.g. "[INFERRED] Night-time demand [Model #2]"). Use [INFERRED] sparingly and only
  when truly needed.
- NEVER invent specific numbers (revenue figures, market share, pricing, user counts,
  number of countries) unless they appear verbatim in the cited model's context.
- Do NOT repeat the same concept across two items in a block. Prefer fewer, stronger,
  distinct items over padding to reach 5.
- If a block genuinely has no support, write a single
  "[INFERRED] <best guess> [Model #X]" item rather than fabricating multiple
  unsupported ones.
- Items without a valid [Model #X] citation will be flagged [NO_CITATION] and treated
  as ungrounded. Do not invent model ids.
- {format_banned_phrases()}
"""

BMC_BLOCK_INSTRUCTION = (
    "CRITICAL: Always include ALL 9 mandatory Business Model Canvas blocks: "
    "1. Value Propositions, 2. Customer Segments, 3. Channels, 4. Customer Relationships, "
    "5. Revenue Streams, 6. Key Resources, 7. Key Activities, 8. Key Partnerships, "
    "9. Cost Structure. "
    "Each block MUST contain between 2 and 5 key items — prioritize quality over quantity. "
    "Each item is a short plain phrase (no **markdown**, no ' — explanation' suffix). "
    "Never pad with generic filler to reach a count; omit weak items instead."
)

GENERATION_BLOCK_GUIDANCE = """
For EACH of the 9 BMC blocks, follow this process:
1. Read AVAILABLE ITEMS BY BLOCK (and the "blocks" field across reference_models).
2. Select or lightly adapt 2-5 items from that block's list — do not invent a parallel set.
3. If you must add something that is not in the list, prefix it with [INFERRED].
4. Append [Model #N] after every item, using the tag from AVAILABLE ITEMS or the
   reference model's model_id. [INFERRED] items still need the closest [Model #N].
"""


def _display_block_name(name: str) -> str:
    raw = (name or "").strip()
    if not raw:
        return raw
    snake = raw.lower().replace(" ", "_")
    for internal, display in BMC_KEYS:
        if raw == display or raw == internal or snake == internal:
            return display
    return raw


def _item_source_index(context_json: str) -> Dict[str, List[int]]:
    """Map item text (lower) → model_ids from structured context JSON."""
    sources: Dict[str, List[int]] = {}
    if not context_json or not context_json.strip():
        return sources
    try:
        data = json.loads(context_json)
    except (TypeError, ValueError):
        return sources
    if not isinstance(data, dict):
        return sources

    for model in data.get("reference_models") or []:
        if not isinstance(model, dict):
            continue
        mid = model.get("model_id")
        if mid is None:
            continue
        try:
            mid_int = int(mid)
        except (TypeError, ValueError):
            continue
        blocks = model.get("blocks") or {}
        if not isinstance(blocks, dict):
            continue
        for items in blocks.values():
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, str):
                    continue
                key = item.strip().lower()
                if not key or key in _SKIP_ITEM_TEXT:
                    continue
                ids = sources.setdefault(key, [])
                if mid_int not in ids:
                    ids.append(mid_int)
    return sources


def _clean_item_text(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text or text.lower() in _SKIP_ITEM_TEXT:
        return ""
    return text


def format_available_items(
    items_by_block: Optional[Dict[str, List[str]]] = None,
    *,
    max_per_block: int = AVAILABLE_ITEMS_MAX_PER_BLOCK,
    context_json: str = "",
    compact: bool = False,
) -> str:
    """
    Format retrieved BMC items as a constrained selection list.

    items_by_block comes from RAGApplication._extract_context_items_by_block
    (internal or display keys). Placeholders are skipped; each block is capped
    at max_per_block (default 15). When context_json includes model_id, items
    are tagged [Model #N] so the LLM can cite the source.
    """
    if not items_by_block:
        return ""

    source_index = _item_source_index(context_json)
    lookup: Dict[str, List[str]] = {}
    for name, items in items_by_block.items():
        display = _display_block_name(name)
        lookup.setdefault(display, []).extend(items or [])

    ordered_names: List[str] = []
    seen_blocks = set()
    for _, display in BMC_KEYS:
        if display in lookup:
            ordered_names.append(display)
            seen_blocks.add(display)
    for display in lookup:
        if display not in seen_blocks:
            ordered_names.append(display)

    sections: List[str] = []
    for display in ordered_names:
        unique_lines: List[str] = []
        seen_items = set()
        for raw in lookup[display]:
            text = _clean_item_text(raw)
            if not text:
                continue
            key = text.lower()
            if key in seen_items:
                continue
            seen_items.add(key)
            suffix = "".join(f" [Model #{mid}]" for mid in source_index.get(key, []))
            unique_lines.append(f"- {text}{suffix}")
            if len(unique_lines) >= max_per_block:
                break
        if unique_lines:
            sections.append(f"### {display}\n" + "\n".join(unique_lines))

    if not sections:
        return ""

    if compact:
        header = (
            "## PREFERRED ITEMS FROM REFERENCE MODELS\n"
            "Prefer these concrete items from retrieved models. "
            "Do not invent generic marketing filler.\n"
        )
    else:
        header = (
            f"## {AVAILABLE_ITEMS_HEADING}\n"
            "You may ONLY select or lightly adapt 2–5 items per block from these lists. "
            "Cite the source as [Model #N] when the item is tagged with that model. "
            "Anything not listed MUST be prefixed [INFERRED].\n"
        )
    return header + "\n".join(sections)


def _available_items_block(available_items_md: str) -> str:
    extra = (available_items_md or "").strip()
    if not extra:
        return ""
    return f"\n{extra}\n"


@dataclass
class PromptConfig:
    """Configuration for different query types."""
    system_instruction: str
    prompt_template: Callable[..., str]


def information_query_prompt(
    context: str,
    query: str,
    *,
    available_items_md: str = "",
) -> str:
    """Prompt template for information queries (with intelligent prediction)."""
    extra = _available_items_block(available_items_md)
    return f"""
Reference Business Models (structured JSON — compare blocks across models):

```json
{context}
```
{extra}
User Question: {query}

Work block-by-block. For EACH BMC block, look ONLY at that same block across the
reference models, identify the recurring concrete patterns, and adapt them to the
target company. If the target company is well-known, you may use its real, widely
documented model; otherwise infer from the closest reference models and mark inferred
items with [INFERRED]. If AVAILABLE ITEMS BY BLOCK is present, select from those
lists first.

Keep every item short, specific, and distinct. Do not invent numbers. Do not use vague
marketing filler.

Provide a comprehensive answer that includes:
1. A brief analysis of similar business models and their patterns (by block)
2. A short prediction based on industry patterns and comparable companies
3. **All 9 BMC blocks** formatted EXACTLY as markdown sections below (required for the canvas UI):

## Value Propositions
- [2-5 short plain items, each ending with [Model #X]; prefix [INFERRED] if needed]

## Customer Segments
- [2-5 items]

## Channels
- [2-5 items]

## Customer Relationships
- [2-5 items]

## Revenue Streams
- [2-5 items]

## Key Resources
- [2-5 items]

## Key Activities
- [2-5 items]

## Key Partnerships
- [2-5 items]

## Cost Structure
- [2-5 items]

Answer:"""


def advisory_query_prompt(
    context: str,
    query: str,
    *,
    available_items_md: str = "",
) -> str:
    """Prompt template for advisory queries (context-based recommendations)."""
    extra = _available_items_block(available_items_md)
    return f"""
Reference Business Models (structured JSON):

```json
{context}
```
{extra}
User Question: {query}

Use the block-level patterns in the reference models to ground your recommendations.

Practical Advice and Recommendations:"""


def generation_query_prompt(
    context: str,
    query: str,
    *,
    available_items_md: str = "",
) -> str:
    """Prompt template for generation queries (creative BMC creation)."""
    extra = _available_items_block(available_items_md)
    return f"""
Reference Business Models (structured JSON — use block-by-block patterns as inspiration):

```json
{context}
```
{extra}
User's Business Idea: {query}

{GENERATION_BLOCK_GUIDANCE}

Create a comprehensive Business Model Canvas for the user's idea in markdown format.
For each block, explicitly adapt patterns from AVAILABLE ITEMS BY BLOCK / the
reference models' "blocks" field. Do not invent a parallel set of items.

# Business Model Canvas: {query}

## Value Propositions
- [2-5 items selected or adapted from available value propositions, each ending with [Model #X]]

## Customer Segments
- [2-5 items — select/adapt from available segments]

## Channels
- [2-5 items — select/adapt from available channels]

## Customer Relationships
- [2-5 items]

## Revenue Streams
- [2-5 items]

## Key Partnerships
- [2-5 items]

## Key Activities
- [2-5 items]

## Key Resources
- [2-5 items]

## Cost Structure
- [2-5 items]

## Strategic Insights
- [key recommendations grounded in reference model patterns]
"""


PROMPT_CONFIGS: Dict[str, PromptConfig] = {
    "information": PromptConfig(
        system_instruction=(
            "You are a business model expert with deep knowledge of business model patterns. "
            "The context is provided as structured JSON with each reference model's BMC blocks separated. "
            "Compare blocks across models (e.g. merge channel patterns from similar companies) "
            "to predict the target company's business model. "
            f"\n\n{BMC_BLOCK_INSTRUCTION} "
            "Prioritize verifiable information and avoid unverifiable claims. "
            "Clearly indicate when you are making inferences based on similar models."
            f"\n\n{GROUNDING_INSTRUCTION}"
        ),
        prompt_template=information_query_prompt,
    ),
    "advisory": PromptConfig(
        system_instruction=(
            "You are a business strategist providing advice. "
            "The context is structured JSON with BMC blocks per reference model — "
            "use block-level patterns to ground your recommendations. "
            f"\n\n{BMC_BLOCK_INSTRUCTION}"
            f"\n\n{GROUNDING_INSTRUCTION}"
        ),
        prompt_template=advisory_query_prompt,
    ),
    "generation": PromptConfig(
        system_instruction=(
            "You are a creative business strategist. "
            "The context is structured JSON — for each BMC block, analyze what the reference models "
            "use in that block and adapt those patterns to the user's new idea. "
            f"\n\n{BMC_BLOCK_INSTRUCTION} "
            "Never skip any block — all 9 are mandatory."
            f"\n\n{GROUNDING_INSTRUCTION}"
        ),
        prompt_template=generation_query_prompt,
    ),
}


def get_prompt_config(query: str) -> Tuple[PromptConfig, str]:
    """Determines which prompt configuration to use based on query type."""
    query_type = get_query_type(query)

    type_mapping = {
        QueryType.INFORMATION: "information",
        QueryType.ADVISORY: "advisory",
        QueryType.GENERATION: "generation",
    }

    config_key = type_mapping.get(query_type, "generation")
    return PROMPT_CONFIGS[config_key], config_key
