"""
Configuración de prompts por tipo de consulta.

Flujo:
    1. query_classifier.py clasifica la intención (information/advisory/generation)
    2. get_prompt_config() selecciona el PromptConfig correspondiente
    3. prompt_template(context_json, query) construye el user prompt
    4. system_instruction se antepone como reglas globales del LLM

El contexto (`context`) es JSON estructurado generado por context_builder.py,
NO texto plano. Esto permite al LLM comparar bloques BMC entre modelos de referencia.

Constantes de grounding:
    GROUNDING_INSTRUCTION    — reglas anti-invención (Capa 1 anti-alucinación)
    BMC_BLOCK_INSTRUCTION    — 9 bloques obligatorios, 2-5 items por bloque
    GENERATION_BLOCK_GUIDANCE — instrucciones block-by-block para queries creativas
"""

from typing import Dict, Callable, Tuple
from dataclasses import dataclass
from query_classifier import get_query_type, QueryType


GROUNDING_INSTRUCTION = """
CRITICAL GROUNDING RULES (precision matters more than completeness):
- Every item MUST be traceable to the SAME BMC block of the reference models in the
  context (e.g. a Revenue Streams item must come from a reference model's Revenue
  Streams, not from another block).
- Reuse the reference models' OWN wording/concepts. Do not paraphrase into vague
  marketing language ("innovative solutions", "high quality products", "seamless
  experience" are BANNED).
- Each item is a SHORT, SPECIFIC noun phrase (2–7 words). No markdown **bold**, no
  trailing " — adapted from..." rationale.
- If an item is NOT directly supported by any reference model's matching block but is
  a reasonable inference, prefix it with [INFERRED]. Use [INFERRED] sparingly and only
  when truly needed.
- NEVER invent specific numbers (revenue figures, market share, pricing, user counts,
  number of countries) unless they appear verbatim in the context.
- Do NOT repeat the same concept across two items in a block. Prefer fewer, stronger,
  distinct items over padding to reach 5.
- If a block genuinely has no support, write a single "[INFERRED] <best guess>" item
  rather than fabricating multiple unsupported ones.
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
1. Read the "blocks" field across all reference_models in the JSON context.
2. For the block you are writing (e.g. Customer Segments), collect what segments/channels/revenue
   patterns the reference models use.
3. Adapt those patterns to the user's new business idea — do not copy verbatim unless relevant.
4. List 2-5 concrete, specific items per block.
"""


@dataclass
class PromptConfig:
    """Configuration for different query types."""
    system_instruction: str
    prompt_template: Callable[[str, str], str]


def information_query_prompt(context: str, query: str) -> str:
    """Prompt template for information queries (with intelligent prediction)."""
    return f"""
Reference Business Models (structured JSON — compare blocks across models):

```json
{context}
```

User Question: {query}

Work block-by-block. For EACH BMC block, look ONLY at that same block across the
reference models, identify the recurring concrete patterns, and adapt them to the
target company. If the target company is well-known, you may use its real, widely
documented model; otherwise infer from the closest reference models and mark inferred
items with [INFERRED].

Keep every item short, specific, and distinct. Do not invent numbers. Do not use vague
marketing filler.

Provide a comprehensive answer that includes:
1. A brief analysis of similar business models and their patterns (by block)
2. A short prediction based on industry patterns and comparable companies
3. **All 9 BMC blocks** formatted EXACTLY as markdown sections below (required for the canvas UI):

## Value Propositions
- [2-5 short plain items, prefix [DB] or [INFERRED] as appropriate]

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


def advisory_query_prompt(context: str, query: str) -> str:
    """Prompt template for advisory queries (context-based recommendations)."""
    return f"""
Reference Business Models (structured JSON):

```json
{context}
```

User Question: {query}

Use the block-level patterns in the reference models to ground your recommendations.

Practical Advice and Recommendations:"""


def generation_query_prompt(context: str, query: str) -> str:
    """Prompt template for generation queries (creative BMC creation)."""
    return f"""
Reference Business Models (structured JSON — use block-by-block patterns as inspiration):

```json
{context}
```

User's Business Idea: {query}

{GENERATION_BLOCK_GUIDANCE}

Create a comprehensive Business Model Canvas for the user's idea in markdown format.
For each block, explicitly adapt patterns from the reference models' "blocks" field.

# Business Model Canvas: {query}

## Value Propositions
- [2-5 items adapted from reference value propositions]

## Customer Segments
- [2-5 items — analyze what segments reference models target and adapt]

## Channels
- [2-5 items — analyze channels used by reference models and adapt]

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
