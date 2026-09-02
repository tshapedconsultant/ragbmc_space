"""
Validador de salida BMC — Capa 2 y 3 del sistema anti-alucinación.

Problema:
    El LLM puede inventar value propositions, revenue streams o partnerships
    que suenan plausibles pero no existen en el contexto recuperado de la BD.

Pipeline de validación (por cada item de cada bloque):
    1. Citas [Model #N] (opt-in: require_citations=True en el path RAG):
       - Sin cita o cita fuera de rango → [NO_CITATION] / [INVALID_CITATION]
       - No se combina con [NO SOURCE] para el mismo item (un solo recuento)
    2. Confianza de anclaje (0.0–1.0):
       - Preferido: ConfidenceScorer semántico (embeddings, ver rag_service)
       - Fallback: keyword overlap si embeddings no están disponibles
    3. Detección de GENERIC_FILLER ("innovative solutions", etc.)
    4. Detección de números fabricados ($500M, 50+ countries, etc.)
    5. Clasificación: grounded | hallucinated | inferred
    6. Re-verificación web opcional (verify_claim) para items [NO SOURCE]

Umbrales (GROUNDED / INFERRED / WEB_VERIFY):
    confidence >= 0.55  → grounded ✅
    0.35 <= confidence < 0.55  → inferred 🔶
    confidence < 0.35  → [NO SOURCE] ⚠️ → candidato a verify_claim
    WEB_VERIFY_MIN_SCORE = 0.4  → umbral para aceptar verificación web 🌐

Reporte:
    BMCValidationReport.is_reliable = score >= 60% AND hallucination_count == 0

Serialización Gradio:
    validation_report_to_session() / validation_report_from_session()
    Permite pasar el reporte via gr.State() sin objetos no serializables.
"""

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from bmc_parser import clean_bmc_item_display, extract_model_citation_id

logger = logging.getLogger(__name__)

WebVerifier = Callable[[str, str], Tuple[bool, float]]

# ConfidenceScorer: dado un item (y opcionalmente el bloque BMC al que pertenece),
# devuelve confianza [0.0, 1.0] de que está anclado al contexto. Inyectable para
# reemplazar keyword overlap por similitud semántica con embeddings
# (ver rag_service._make_semantic_scorer). El scorer puede aceptar 1 argumento
# (item) o 2 (item, block_name) — la aridad se detecta automáticamente.
ConfidenceScorer = Callable[..., float]

WEB_VERIFY_MIN_SCORE = 0.4

# Umbrales de clasificación calibrados para cosine similarity de
# text-embedding-3-small (OpenAI):
#   - paráfrasis / mismo concepto:  ~0.50–0.80
#   - mismo dominio, distinto item: ~0.32–0.50
#   - no relacionado:               ~0.10–0.32
# Con keyword overlap (fallback) los valores son 0 o ~1, así que estos umbrales
# también funcionan bien en ese modo.
GROUNDED_THRESHOLD = 0.48     # confianza ≥ este valor → ✅ grounded
INFERRED_THRESHOLD = 0.32     # confianza entre INFERRED y GROUNDED → 🔶 inferred
                              # confianza < INFERRED → ⚠️ [NO SOURCE]


@dataclass
class BlockValidation:
    block_name: str
    items: List[str]
    grounded_items: List[Tuple[str, float]]
    hallucinated_items: List[str]
    source_tag: str
    web_verified_items: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class BMCValidationReport:
    blocks: Dict[str, BlockValidation] = field(default_factory=dict)
    overall_grounding_score: float = 0.0
    hallucination_count: int = 0
    total_items: int = 0
    web_verified_count: int = 0

    @property
    def is_reliable(self) -> bool:
        return self.overall_grounding_score >= 0.6 and self.hallucination_count == 0


GENERIC_FILLER = {
    "innovative solutions",
    "cutting-edge technology",
    "world-class service",
    "global reach",
    "customer satisfaction",
    "market leadership",
    "strategic partnerships",
    "operational excellence",
    "digital transformation",
    "data-driven insights",
    "scalable platform",
    "seamless experience",
    "high quality products",
    "high-quality products",
    "competitive pricing",
    "excellent customer service",
    "strong brand",
    "value for money",
    "user-friendly interface",
    "best-in-class solutions",
    "robust infrastructure",
    "synergies",
}


def is_generic_filler(item: str) -> bool:
    """True if the item is exactly a GENERIC_FILLER phrase or contains one.

    Exact match keeps current tests stable; substring matching catches padded
    filler such as "Deliver innovative solutions for SMBs". Still tagged
    [GENERIC] — no separate [BANNED_PHRASE] marker.
    """
    text = (item or "").strip().lower()
    if not text:
        return False
    if text in GENERIC_FILLER:
        return True
    return any(phrase in text for phrase in GENERIC_FILLER)


FABRICATED_NUMBER_RE = re.compile(
    r"\$\d+[BMK]|\d+%\s+market share|\d+\s+million\s+users|\d+\+?\s+countries",
    re.IGNORECASE,
)

HALLUCINATION_TAG_RE = re.compile(r"^\[([A-Z_ ]+)\]\s*")
CITATION_PATTERN = re.compile(r"\[Model #(\d+)\]", re.IGNORECASE)

VALIDATION_MARKERS = (
    "✅ ",
    "⚠️ ",
    "🔶 ",
    "❓ ",
    "🌐 ",
    "[GENERIC] ",
    "[UNVERIFIED NUMBER] ",
    "[NO SOURCE] ",
    "[NO_CITATION] ",
    "[INVALID_CITATION] ",
    "[INFERRED] ",
    "[WEB VERIFIED] ",
    "NOT VERIFIED - ",
    "[DB] ",
    "[WEB] ",
)


def validate_bmc_output(
    parsed_blocks: Dict[str, List[str]],
    retrieved_context: str,
    web_search_results: Optional[List[str]] = None,
    web_verifier: Optional[WebVerifier] = None,
    company_name: Optional[str] = None,
    confidence_scorer: Optional[ConfidenceScorer] = None,
    require_citations: bool = False,
    reference_model_count: Optional[int] = None,
) -> BMCValidationReport:
    """
    Valida cada item del BMC contra el contexto recuperado.

    Args:
        parsed_blocks: BMC dividido por bloques.
        retrieved_context: Contexto textual (modelos DB serializados).
        web_search_results: Snippets web opcionales (acumulados al contexto).
        web_verifier: Callable (claim, company) → (verified, score) para rescatar
            items [NO SOURCE] vía búsqueda web.
        company_name: Nombre de empresa si la query es sobre una concreta.
        confidence_scorer: Callable(item) → float [0.0-1.0]. Si se provee,
            REEMPLAZA el keyword overlap por una señal semántica (recomendado
            con embeddings — evita falsos negativos por paráfrasis).
        require_citations: Si True, cada item debe citar [Model #X] (path RAG).
            Default False para no romper tests unitarios con items planos.
        reference_model_count: Número de modelos en el contexto (ids 1..N).
            Citas fuera de rango → [INVALID_CITATION].

    Checks por item:
        1. Citas [Model #N] (si require_citations) — sin doble recuento.
        2. Trazabilidad al contexto (semántica si hay scorer, keyword si no).
        3. Filler genérico ("innovative solutions", etc.).
        4. Números fabricados ($500M, 50+ countries, etc.).
        5. Opcional: re-verificación web de items [NO SOURCE].
    """
    report = BMCValidationReport()
    context_lower = (retrieved_context or "").lower()
    web_lower = " ".join(web_search_results or []).lower()
    all_context = context_lower + " " + web_lower

    # Si no se inyecta scorer semántico, usamos keyword overlap como fallback.
    # El scorer semántico (embeddings) reduce falsos negativos por paráfrasis,
    # crítico cuando el contexto es compacto (BD curada, no web abierto).
    if confidence_scorer is None:
        def confidence_scorer(item: str, block: Optional[str] = None) -> float:
            return _compute_grounding_confidence(item, all_context)
        scorer_accepts_block = True
    else:
        scorer_accepts_block = _scorer_accepts_block(confidence_scorer)

    def score(item_clean: str, block_name: Optional[str]) -> float:
        if scorer_accepts_block:
            return confidence_scorer(item_clean, block_name)
        return confidence_scorer(item_clean)

    for block_name, items in parsed_blocks.items():
        grounded: List[Tuple[str, float]] = []
        hallucinated: List[str] = []

        for item in items:
            citation_id = extract_model_citation_id(item)
            item_clean = strip_validation_markers(item.strip())
            if not item_clean or item_clean.lower() in ("not available", "n/a", "no data", "insufficient data"):
                continue

            report.total_items += 1

            # Citation-forcing is an extra layer, not a replacement for
            # keyword/semantic grounding. A missing/invalid citation is one
            # hallucination; do not also tag the same item [NO SOURCE].
            if require_citations:
                citation_tag = _citation_hallucination_tag(citation_id, reference_model_count)
                if citation_tag:
                    hallucinated.append(f"{citation_tag} {item_clean}")
                    report.hallucination_count += 1
                    continue

            confidence = score(item_clean, block_name)
            is_filler = is_generic_filler(item_clean)
            has_fabricated_numbers = bool(FABRICATED_NUMBER_RE.search(item_clean))

            # Orden de clasificación: filler/números primero (señales fuertes
            # de invención) antes que confianza baja.
            if is_filler:
                hallucinated.append(f"[GENERIC] {item_clean}")
                report.hallucination_count += 1
            elif has_fabricated_numbers:
                hallucinated.append(f"[UNVERIFIED NUMBER] {item_clean}")
                report.hallucination_count += 1
            elif confidence >= GROUNDED_THRESHOLD:
                grounded.append((item_clean, confidence))
            elif confidence < INFERRED_THRESHOLD:
                hallucinated.append(f"[NO SOURCE] {item_clean}")
                report.hallucination_count += 1
            else:
                grounded.append((f"[INFERRED] {item_clean}", confidence))

        source = "DB" if context_lower else ("WEB" if web_lower else "INFERRED")
        report.blocks[block_name] = BlockValidation(
            block_name=block_name,
            items=items,
            grounded_items=grounded,
            hallucinated_items=hallucinated,
            source_tag=source,
        )

    # Red de seguridad: items [NO SOURCE] pueden ser cierto pero no estar
    # en la BD curada (ej. canal "iOS App Store" no en plantilla). verify_claim
    # los busca en web y los rescata si encuentra evidencia.
    if web_verifier and company_name:
        _reverify_with_web(report, web_verifier, company_name)

    _recalculate_scores(report)
    return report


def _reverify_with_web(
    report: BMCValidationReport,
    web_verifier: WebVerifier,
    company_name: str,
) -> None:
    """Re-check [NO SOURCE] and low-confidence inferred items using web search."""
    for block_val in report.blocks.values():
        still_hallucinated: List[str] = []

        for tagged in block_val.hallucinated_items:
            tag, item_clean = _split_hallucination_tag(tagged)
            if tag == "NO SOURCE" and _try_web_verify(
                block_val, item_clean, web_verifier, company_name, report
            ):
                continue
            still_hallucinated.append(tagged)

        block_val.hallucinated_items = still_hallucinated

        updated_grounded: List[Tuple[str, float]] = []
        for item_text, confidence in block_val.grounded_items:
            if item_text.startswith("[INFERRED] ") and confidence < 0.4:
                item_clean = item_text.replace("[INFERRED] ", "", 1)
                if _try_web_verify(block_val, item_clean, web_verifier, company_name, report):
                    continue
            updated_grounded.append((item_text, confidence))

        block_val.grounded_items = updated_grounded


def _try_web_verify(
    block_val: BlockValidation,
    item_clean: str,
    web_verifier: WebVerifier,
    company_name: str,
    report: BMCValidationReport,
) -> bool:
    try:
        is_verified, score = web_verifier(item_clean, company_name)
    except Exception as exc:
        logger.warning("Web verify failed for '%s': %s", item_clean[:50], exc)
        return False

    if is_verified and score >= WEB_VERIFY_MIN_SCORE:
        block_val.grounded_items.append((item_clean, score))
        block_val.web_verified_items.append((item_clean, score))
        report.web_verified_count += 1
        report.hallucination_count = max(0, report.hallucination_count - 1)
        logger.info(
            "Web verified '%s' for %s (score=%.2f)",
            item_clean[:60],
            company_name,
            score,
        )
        return True

    return False


def _scorer_accepts_block(scorer: ConfidenceScorer) -> bool:
    """
    True si el scorer acepta (item, block) en vez de solo (item).

    Permite mantener compatibilidad con scorers de 1 argumento (tests, fallback
    legacy) mientras el scorer semántico block-aware recibe el nombre del bloque.
    """
    try:
        sig = inspect.signature(scorer)
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in sig.parameters.values():
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            positional += 1
        elif param.kind == param.VAR_POSITIONAL:
            return True
    return positional >= 2


def _citation_hallucination_tag(
    citation_id: Optional[int],
    reference_model_count: Optional[int],
) -> Optional[str]:
    """Return a hallucination tag if the citation is missing or out of range."""
    if citation_id is None:
        return "[NO_CITATION]"
    if reference_model_count is not None and not (1 <= citation_id <= reference_model_count):
        return "[INVALID_CITATION]"
    return None


def _split_hallucination_tag(tagged: str) -> Tuple[str, str]:
    match = HALLUCINATION_TAG_RE.match(tagged.strip())
    if match:
        return match.group(1), tagged[match.end():].strip()
    return "", tagged.strip()


def _recalculate_scores(report: BMCValidationReport) -> None:
    if report.total_items > 0:
        grounded_count = report.total_items - report.hallucination_count
        report.overall_grounding_score = grounded_count / report.total_items


def _compute_grounding_confidence(item: str, context: str) -> float:
    """Keyword overlap between the BMC item and the retrieved context."""
    stop_words = {
        "the", "a", "an", "and", "or", "of", "in", "on", "at", "to",
        "for", "is", "are", "was", "were", "by", "with", "from", "as",
        "that", "this", "their", "its", "our", "your",
    }
    words = [
        w.lower() for w in re.findall(r"[a-zA-Z]{3,}", item)
        if w.lower() not in stop_words
    ]
    if not words:
        return 0.0

    matches = sum(1 for w in words if w in context)
    return min(matches / max(len(words), 1), 1.0)


def strip_validation_markers(text: str) -> str:
    """Remove UI/validation prefixes from a BMC item line."""
    cleaned = text.strip()
    changed = True
    while changed:
        changed = False
        for marker in VALIDATION_MARKERS:
            if cleaned.startswith(marker):
                cleaned = cleaned[len(marker):].strip()
                changed = True
        bracket_match = re.match(r"^\[[A-Z ]+\]\s*", cleaned)
        if bracket_match:
            cleaned = cleaned[bracket_match.end():].strip()
            changed = True
    return clean_bmc_item_display(cleaned)


def format_bmc_with_validation(
    blocks: Dict[str, List[str]],
    validation: BMCValidationReport,
) -> Dict[str, str]:
    """Format BMC blocks with grounding indicators for the UI."""
    formatted: Dict[str, str] = {}

    for block_name, items in blocks.items():
        block_val = validation.blocks.get(block_name)
        if not block_val:
            formatted[block_name] = "\n".join(items)
            continue

        lines: List[str] = []
        grounded_map: Dict[str, float] = {}
        for item_text, conf in block_val.grounded_items:
            key = strip_validation_markers(item_text.replace("[INFERRED] ", ""))
            grounded_map[key.lower()] = conf

        web_verified_lower = {
            item.lower(): score for item, score in block_val.web_verified_items
        }

        hallucinated_clean = {
            strip_validation_markers(_split_hallucination_tag(h)[1]).lower()
            for h in block_val.hallucinated_items
        }

        for item in items:
            clean = strip_validation_markers(item.strip())
            if not clean:
                continue
            clean_lower = clean.lower()

            if clean_lower in web_verified_lower:
                lines.append(f"🌐 {clean}")
            elif clean_lower in hallucinated_clean:
                lines.append(f"⚠️ {clean}")
            elif clean_lower in grounded_map:
                conf = grounded_map[clean_lower]
                # ✅/🔶 boundary aligned with the grounded threshold so the canvas
                # icon matches the validation report (no more 0.7 mismatch that
                # forced genuinely-grounded items to render as inferred).
                if conf >= GROUNDED_THRESHOLD:
                    lines.append(f"✅ {clean}")
                else:
                    lines.append(f"🔶 {clean}")
            else:
                lines.append(f"❓ {clean}")

        formatted[block_name] = "\n".join(lines) if lines else "\n".join(items)

    return formatted


def format_validation_banner(validation: BMCValidationReport) -> str:
    """Markdown banner summarizing grounding quality for the answer panel."""
    score_pct = validation.overall_grounding_score * 100
    web_note = ""
    if validation.web_verified_count > 0:
        web_note = (
            f" {validation.web_verified_count} item(s) re-verified via web search (🌐 in canvas)."
        )

    if validation.hallucination_count > 0:
        return (
            f"> ⚠️ **Grounding check:** {validation.hallucination_count} item(s) without a verifiable source. "
            f"Grounding score: **{score_pct:.0f}%**.{web_note} "
            "Items marked with ⚠️ in the canvas may be model inferences — review before saving.\n\n"
        )

    if validation.total_items == 0:
        return ""

    if validation.is_reliable:
        msg = (
            f"> ✅ **Grounding check:** All {validation.total_items} BMC items trace back to retrieved context "
            f"(score: **{score_pct:.0f}%**)."
        )
        if validation.web_verified_count:
            msg += f" {validation.web_verified_count} confirmed via web search."
        return msg + "\n\n"

    return (
        f"> 🔶 **Grounding check:** Partial grounding ({score_pct:.0f}%).{web_note} "
        "Some items are inferred — review the canvas before saving.\n\n"
    )


def validation_report_to_session(report: Optional[BMCValidationReport]) -> Optional[dict]:
    """Serialize validation report for Gradio session state (JSON-safe)."""
    if report is None or report.total_items == 0:
        return None
    return {
        "overall_grounding_score": report.overall_grounding_score,
        "hallucination_count": report.hallucination_count,
        "web_verified_count": report.web_verified_count,
        "total_items": report.total_items,
        "blocks": {
            name: {
                "items": block.items,
                "grounded_items": block.grounded_items,
                "hallucinated_items": block.hallucinated_items,
                "web_verified_items": block.web_verified_items,
                "source_tag": block.source_tag,
            }
            for name, block in report.blocks.items()
        },
    }


def validation_report_from_session(data: Optional[dict]) -> Optional[BMCValidationReport]:
    """Restore validation report from Gradio session state."""
    if not data or not data.get("total_items"):
        return None
    report = BMCValidationReport(
        overall_grounding_score=data.get("overall_grounding_score", 0.0),
        hallucination_count=data.get("hallucination_count", 0),
        web_verified_count=data.get("web_verified_count", 0),
        total_items=data.get("total_items", 0),
    )
    for name, block_data in data.get("blocks", {}).items():
        report.blocks[name] = BlockValidation(
            block_name=name,
            items=block_data.get("items", []),
            grounded_items=[tuple(x) for x in block_data.get("grounded_items", [])],
            hallucinated_items=block_data.get("hallucinated_items", []),
            web_verified_items=[tuple(x) for x in block_data.get("web_verified_items", [])],
            source_tag=block_data.get("source_tag", "INFERRED"),
        )
    return report


def empty_session_state() -> dict:
    """Default per-browser session state for Gradio."""
    return {
        "session_id": None,
        "model": None,
        "is_prediction": False,
        "validation": None,
        "company_name": None,
    }
