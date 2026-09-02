"""
Utilidades de parsing y formato del Business Model Canvas (BMC).

Módulo STANDALONE — sin dependencias de LangChain, Gradio ni RAG.
Esto permite:
    - Testear el parser de forma aislada
    - Reutilizar en otros frameworks sin arrastrar langchain
    - Mantener la capa de dominio separada de infraestructura

La conversión a langchain Document ocurre en rag_service.py, no aquí.

Formatos soportados:
    1. Semicolon-delimited: "Value Propositions: A, B; Customer Segments: C, D; ..."
    2. Markdown del LLM: ## Value Propositions\\n- item1\\n- item2

Reglas de items por bloque:
    BMC_MIN_ITEMS = 2  — mínimo (padding con "Not available" solo si vacío)
    BMC_MAX_ITEMS = 5  — máximo (truncar si hay más)

Funciones principales:
    parse_bmc_output()              — parser del formato semicolon
    extract_bmc_blocks_from_response() — detecta formato y normaliza
    normalize_block_items()         — aplica rango 2-5
    build_bmc_document_text()       — texto para embedding en FAISS
    prepare_documents()             — dicts {page_content, metadata} para RAG
    load_bmc_json()                 — carga JSONL de business-models-json.txt
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BMC_MIN_ITEMS = 2
BMC_MAX_ITEMS = 5

CANONICAL_KEYS = {
    "Value Propositions": "value_propositions",
    "Customer Segments": "customer_segments",
    "Channels": "channels",
    "Customer Relationships": "customer_relationships",
    "Revenue Streams": "revenue_streams",
    "Key Resources": "key_resources",
    "Key Activities": "key_activities",
    "Key Partnerships": "key_partnerships",
    "Cost Structure": "cost_structure",
}

BMC_KEYS = [
    ("key_partnerships", "Key Partnerships"),
    ("key_activities", "Key Activities"),
    ("key_resources", "Key Resources"),
    ("value_propositions", "Value Propositions"),
    ("customer_relationships", "Customer Relationships"),
    ("channels", "Channels"),
    ("customer_segments", "Customer Segments"),
    ("cost_structure", "Cost Structure"),
    ("revenue_streams", "Revenue Streams"),
]

_PLACEHOLDER_VALUES = frozenset({"not available", "n/a", "no data", "insufficient data"})

# Trailing rationale the LLM adds after an em/en dash — stripped for canvas display
_EXPLANATION_SUFFIX_RE = re.compile(
    r"\s+[—–-]\s+(?:"
    r"adapted from|inferred from|based on|NOT VERIFIED|"
    r"core revenue|critical for|ensuring |maintaining |"
    r"from similar|from reference"
    r")",
    re.IGNORECASE,
)

# Citation-forcing: LLM must append [Model #<id>] matching context_builder model_id.
MODEL_CITATION_RE = re.compile(r"\[Model #(\d+)\]", re.IGNORECASE)


def extract_model_citation_id(text: str) -> Optional[int]:
    """Return the first [Model #N] id in text, or None if absent."""
    if not text:
        return None
    match = MODEL_CITATION_RE.search(text)
    return int(match.group(1)) if match else None


def strip_model_citations(text: str) -> str:
    """Remove [Model #N] suffixes/infixes and collapse leftover whitespace."""
    if not text:
        return text or ""
    cleaned = MODEL_CITATION_RE.sub(" ", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _reattach_model_citation(raw: str, cleaned: str) -> str:
    """Restore a citation stripped by display cleaning (validation of raw LLM output)."""
    match = MODEL_CITATION_RE.search(raw or "")
    if match and not MODEL_CITATION_RE.search(cleaned or ""):
        return f"{cleaned} {match.group(0)}"
    return cleaned


def clean_bmc_item_display(text: str) -> str:
    """
    Reduce an LLM BMC line to a short plain label for the canvas.

    Strips markdown bold (**), [DB]/[WEB] tags, NOT VERIFIED prefixes,
    [Model #N] citations, and trailing ' — adapted from...' explanations.
    """
    if not text or not isinstance(text, str):
        return text or ""

    cleaned = text.strip()

    # Markdown bold: **Label** → Label
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = cleaned.replace("**", "")

    # Source / verification prefixes
    cleaned = re.sub(r"^NOT VERIFIED\s*[-–—:]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\[(?:DB|WEB|INFERRED|NO SOURCE)\]\s*", "", cleaned, flags=re.IGNORECASE)

    # Keep label only before em/en-dash explanation (e.g. "Item — adapted from X")
    if _EXPLANATION_SUFFIX_RE.search(cleaned):
        cleaned = _EXPLANATION_SUFFIX_RE.split(cleaned, maxsplit=1)[0]

    # Generic "Label — anything" when dash is surrounded by spaces
    if re.search(r"\s[—–]\s", cleaned):
        cleaned = re.split(r"\s[—–]\s", cleaned, maxsplit=1)[0]

    return strip_model_citations(cleaned)


def normalize_block_items(
    items: List[str],
    min_items: int = BMC_MIN_ITEMS,
    max_items: int = BMC_MAX_ITEMS,
    preserve_citations: bool = False,
) -> List[str]:
    """Normalize a block to 2-5 meaningful items; pad with placeholders only if needed."""
    cleaned: List[str] = []
    for raw in items:
        stripped = raw.strip()
        if not stripped or stripped.lower() in _PLACEHOLDER_VALUES:
            continue
        display = clean_bmc_item_display(stripped)
        if preserve_citations:
            display = _reattach_model_citation(stripped, display)
        if display:
            cleaned.append(display)
    if not cleaned:
        return ["Not available"] * min_items
    if len(cleaned) < min_items:
        cleaned.extend(["Not available"] * (min_items - len(cleaned)))
    return cleaned[:max_items]


def parse_bmc_output(output_str: str, preserve_citations: bool = False) -> Dict[str, List[str]]:
    """
    Parses a semi-colon delimited string into BMC components with robust error handling.

    preserve_citations: keep [Model #N] suffixes for citation-forcing validation.
        Default False so saved JSONL / canvas labels stay citation-free.
    """
    if not output_str or not isinstance(output_str, str):
        raise ValueError(f"Invalid input: expected non-empty string, got {type(output_str)}")

    blocks = {}
    segments = [s.strip() for s in output_str.split(";") if s.strip()]

    if not segments:
        logger.warning("parse_bmc_output: No segments found after splitting by ';'")
        return {internal_key: ["No data"] for internal_key in CANONICAL_KEYS.values()}

    for segment in segments:
        if ":" not in segment:
            continue

        try:
            key, value = segment.split(":", 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                continue

            values_list = re.split(r',\s*|\s*\|\s*|;', value)
            values_list = [v.strip() for v in values_list if v.strip()]
            if not values_list:
                values_list = [value] if value else []

            if values_list:
                blocks[key] = values_list
        except Exception as e:
            logger.warning(f"parse_bmc_output: Error parsing segment '{segment[:50]}...': {e}")

    parsed_blocks = {}
    for key, internal_key in CANONICAL_KEYS.items():
        items = blocks.get(key, ["No data"])
        parsed_blocks[internal_key] = normalize_block_items(
            items, preserve_citations=preserve_citations
        )

    missing_keys = [k for k in CANONICAL_KEYS.keys() if k not in blocks]
    if missing_keys:
        logger.warning(f"parse_bmc_output: Missing {len(missing_keys)} mandatory BMC blocks: {missing_keys}")
        for key in missing_keys:
            internal_key = CANONICAL_KEYS[key]
            parsed_blocks[internal_key] = ["Not available"] * BMC_MIN_ITEMS

    for internal_key in parsed_blocks:
        parsed_blocks[internal_key] = normalize_block_items(
            parsed_blocks[internal_key], preserve_citations=preserve_citations
        )

    return parsed_blocks


def build_bmc_document_text(title: str, blocks: Dict[str, List[str]], mark_prediction: bool = False) -> str:
    """Build standardized document text from BMC blocks for vector store embedding."""
    text_lines = [f"Business Model: {title}"]
    suffix = " [PREDICTION]" if mark_prediction else ""

    block_order = [
        "value_propositions",
        "customer_segments",
        "channels",
        "customer_relationships",
        "revenue_streams",
        "key_resources",
        "key_activities",
        "key_partnerships",
        "cost_structure",
    ]

    for key in block_order:
        items = normalize_block_items(blocks.get(key, ["Not available"] * BMC_MIN_ITEMS))
        block_name = key.replace("_", " ").title()
        text_lines.append(f"{block_name}: {', '.join(items)}{suffix}")

    return "\n".join(text_lines)


_MARKDOWN_SECTION_MAP = {
    "value proposition": "value_propositions",
    "value propositions": "value_propositions",
    "customer segment": "customer_segments",
    "customer segments": "customer_segments",
    "channel": "channels",
    "channels": "channels",
    "customer relationship": "customer_relationships",
    "customer relationships": "customer_relationships",
    "revenue stream": "revenue_streams",
    "revenue streams": "revenue_streams",
    "key resource": "key_resources",
    "key resources": "key_resources",
    "key activit": "key_activities",
    "key activities": "key_activities",
    "key partnership": "key_partnerships",
    "key partnerships": "key_partnerships",
    "cost structure": "cost_structure",
}

_BLOCK_HEADER_PATTERN = re.compile(
    r"^(?:#{1,3}\s*)?(?:\*\*)?"
    r"(Value Propositions|Customer Segments|Channels|Customer Relationships|"
    r"Revenue Streams|Key Resources|Key Activities|Key Partnerships|Cost Structure)"
    r"(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)

_PROSE_LINE_STARTERS = (
    "based on",
    "the reference",
    "this model",
    "provide ",
    "answer:",
    "if the",
    "for the",
    "analysis of",
    "prediction based",
    "detailed breakdown",
)


def _match_bmc_section_header(line: str) -> Optional[str]:
    """Return internal BMC key if the line is a section header (markdown or plain)."""
    stripped = line.strip()
    if not stripped:
        return None

    match = _BLOCK_HEADER_PATTERN.match(stripped)
    if match:
        header = match.group(1).strip().lower()
        for pattern, key in _MARKDOWN_SECTION_MAP.items():
            if pattern in header:
                return key

    header_match = re.match(r"^#{1,3}\s*(?:[^\w]*\s*)?(.+?)\s*$", stripped)
    if header_match:
        header = re.sub(r"[^\w\s]", "", header_match.group(1)).strip().lower()
        for pattern, key in _MARKDOWN_SECTION_MAP.items():
            if pattern in header:
                return key

    return None


def _parse_bmc_item_line(line: str, preserve_citations: bool = False) -> Optional[str]:
    """Extract a single BMC item from a line, or None if not an item."""
    stripped = line.strip()
    if not stripped or _BLOCK_HEADER_PATTERN.match(stripped):
        return None
    if re.match(r"^\d+\.\s+", stripped):
        return None
    if len(stripped) > 150:
        return None
    if stripped.lower().startswith(_PROSE_LINE_STARTERS):
        return None

    bullet_match = re.match(r"^[-*•]\s+(.+)", stripped)
    if bullet_match:
        raw = bullet_match.group(1)
    elif re.match(r"^\[(?:DB|WEB|INFERRED|NO SOURCE)\]", stripped, re.IGNORECASE):
        raw = stripped
    elif re.match(r"^[A-Za-z][^:]{2,}$", stripped) and ":" not in stripped:
        raw = stripped
    else:
        return None

    item = clean_bmc_item_display(raw)
    if preserve_citations:
        item = _reattach_model_citation(raw, item)
    if not item or item.lower() in _PLACEHOLDER_VALUES:
        return None
    return item


def _parse_markdown_bmc(text: str, preserve_citations: bool = False) -> Dict[str, List[str]]:
    """Extract BMC blocks from markdown-formatted LLM responses."""
    blocks: Dict[str, List[str]] = {internal_key: [] for internal_key in CANONICAL_KEYS.values()}
    current_key: Optional[str] = None

    for line in text.splitlines():
        section_key = _match_bmc_section_header(line)
        if section_key:
            current_key = section_key
            continue

        if not current_key:
            continue

        item = _parse_bmc_item_line(line, preserve_citations=preserve_citations)
        if item and len(blocks[current_key]) < BMC_MAX_ITEMS:
            blocks[current_key].append(item)

    for key in blocks:
        blocks[key] = normalize_block_items(
            blocks[key], preserve_citations=preserve_citations
        )

    return blocks


def extract_bmc_blocks_from_response(
    text: str, preserve_citations: bool = False
) -> Dict[str, List[str]]:
    """Extract BMC blocks from either semicolon-delimited or markdown LLM output."""
    if not text or not isinstance(text, str):
        return {internal_key: ["Not available"] * BMC_MIN_ITEMS for internal_key in CANONICAL_KEYS.values()}

    stripped = text.strip()
    if ";" in stripped and re.search(r"Value Propositions\s*:", stripped, re.IGNORECASE):
        try:
            return parse_bmc_output(stripped, preserve_citations=preserve_citations)
        except ValueError:
            pass

    markdown_blocks = _parse_markdown_bmc(stripped, preserve_citations=preserve_citations)
    has_content = any(
        item.lower() not in _PLACEHOLDER_VALUES
        for items in markdown_blocks.values()
        for item in items
    )
    if has_content:
        return markdown_blocks

    try:
        return parse_bmc_output(stripped, preserve_citations=preserve_citations)
    except ValueError:
        return {internal_key: ["Not available"] * BMC_MIN_ITEMS for internal_key in CANONICAL_KEYS.values()}


def get_bmc_blocks_from_model(
    bmc_data: Dict[str, str], is_prediction: bool = False
) -> Tuple[Dict[str, List[str]], Dict[str, bool]]:
    """Extract BMC blocks and prediction flags from model data."""
    try:
        blocks = extract_bmc_blocks_from_response(bmc_data.get("output", ""))
    except Exception as e:
        logger.warning(f"Failed to parse BMC output: {e}")
        blocks = {key: ["Not available"] * BMC_MIN_ITEMS for key, _ in BMC_KEYS}

    prediction_flags = {key: is_prediction for key, _ in BMC_KEYS}
    return blocks, prediction_flags


def format_bmc_items_for_display(items: List[str]) -> str:
    """Format BMC items as a single string for textbox display."""
    real = [
        clean_bmc_item_display(i)
        for i in items
        if i.strip().lower() not in _PLACEHOLDER_VALUES and clean_bmc_item_display(i)
    ]
    return "\n".join(real[:BMC_MAX_ITEMS]) if real else "Not available"


def load_bmc_json(file_path: str = "business-models-json.txt") -> List[Dict[str, str]]:
    """Loads BMC data from a JSONL file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            models = [json.loads(line) for line in f if line.strip()]
        logger.info(f"Loaded {len(models)} business models")
        return models
    except Exception as e:
        logger.error(f"Failed to load BMC data from {file_path}: {e}")
        raise


def prepare_documents(models: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    Converts loaded models into document dicts (page_content + metadata).
    LangChain Document conversion happens in the RAG service layer.
    """
    documents: List[Dict[str, Any]] = []
    failed_models = []

    for i, model in enumerate(models):
        model_title = model.get("instruction", f"Model {i}")
        model_id = model.get("id", i)

        try:
            if "output" not in model:
                failed_models.append({"index": i, "title": model_title, "reason": "Missing 'output' field"})
                continue

            output_str = model["output"]
            if not output_str or not isinstance(output_str, str):
                failed_models.append({"index": i, "title": model_title, "reason": f"Invalid output type: {type(output_str)}"})
                continue

            try:
                blocks = parse_bmc_output(output_str)
            except ValueError as ve:
                failed_models.append({"index": i, "title": model_title, "reason": "BMC parsing failed", "error": str(ve)})
                continue

            text = build_bmc_document_text(model_title, blocks)
            documents.append({
                "page_content": text.strip(),
                "metadata": {
                    "id": model_id,
                    "title": model_title,
                    "full_data": blocks,
                    "original_index": i,
                },
            })

        except Exception as e:
            failed_models.append({"index": i, "title": model_title, "reason": "Unexpected error", "error": str(e)})

    logger.info(f"Prepared {len(documents)}/{len(models)} documents for RAG")
    if failed_models:
        logger.warning(f"Failed to process {len(failed_models)} model(s)")

    return documents
