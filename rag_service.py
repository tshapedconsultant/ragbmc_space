"""
Servicio RAG — núcleo de lógica de negocio del sistema BMC.

Arquitectura interna:
    ┌─────────────────────────────────────────────────────────┐
    │ RAGApplication (orquestador — consultas y persistencia) │
    ├─────────────────────────────────────────────────────────┤
    │ RAGService (compone LLM + vector store + modelos BMC)    │
    │   ├── LLMService (ChatOpenAI + OpenAIEmbeddings)        │
    │   └── VectorStoreService (FAISS persistente)            │
    └─────────────────────────────────────────────────────────┘

Filosofía de generación (DB-first):
    Los modelos curados de la BD son la ÚNICA fuente para predecir/generar.
    Web search NO se usa para extraer modelos (era circular y ruidoso).
    Web solo se usa como red de seguridad en el validador (verify_claim)
    para rescatar items que el LLM produce y que no están en el contexto BD
    pero son verificables online (ej. "iOS App Store" como canal).

Validación semántica:
    En vez de keyword overlap (frágil ante paráfrasis), usamos embeddings:
    cosine similarity entre el item generado y los items del contexto BD.
    Una sola llamada batch a OpenAIEmbeddings cubre todos los items por query.

Estado de sesión:
    search_and_answer() devuelve un 4º valor: session dict para gr.State().
    RAGApplication es STATELESS — no almacena _last_retrieved_model ni _chat_history.
    save_model_to_database(bmc_data) recibe el modelo explícitamente desde Gradio.

Flujo search_and_answer (resumen):
    sanitize → classify intent → FAISS retrieve top-k DB models
    → build_structured_bmc_context (JSON DB-only) → LLM
    → validate (scorer semántico + verify_claim opcional) → session
"""
import json
import logging
import os
import re
import tempfile
from typing import List, Dict, Tuple, Optional, Callable, Any

import settings
from persist_lock import ExclusiveFileLock, canvas_persist_lock

import numpy as np
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import HumanMessage

from api_config import APIConfigService
from bmc_parser import (
    parse_bmc_output,
    build_bmc_document_text,
    load_bmc_json,
    prepare_documents,
    extract_bmc_blocks_from_response,
)
from bmc_validator import (
    BMCValidationReport,
    validate_bmc_output,
    format_validation_banner,
    validation_report_to_session,
    empty_session_state,
    strip_validation_markers,
    ConfidenceScorer,
)
import audit_store
from context_builder import build_structured_bmc_context
from prompt_config import format_available_items, get_prompt_config
from web_search_service import WebSearchService, COMPANY_VERIFY_MIN_SCORE

# Número fijo de modelos similares a recuperar de la BD por query.
# top_k=5 da al LLM suficiente diversidad de bloques sin saturar el contexto.
DEFAULT_TOP_K = 5

# Penalización para evidencia cross-block en el scorer semántico.
# Un item de "Revenue Streams" anclado solo por un item de otro bloque
# (p.ej. "Key Partnerships") recibe su mejor similitud global multiplicada por
# este factor, de modo que la evidencia del MISMO bloque siempre domina.
# Mejora la precisión del grounding sin penalizar coincidencias correctas.
CROSS_BLOCK_PENALTY = 0.85

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# variables.env = defaults opcionales; .env gana siempre (override=True)
load_dotenv("variables.env")
load_dotenv(".env", override=True)


class LLMService:
    """
    Gestiona la inicialización del LLM y los embeddings.

    Usa langchain-openai (ChatOpenAI, OpenAIEmbeddings) con base URLs
    configurables para soportar DeepSeek como LLM y OpenAI para embeddings.
    """


    def __init__(self, config: Dict[str, str]):
        if not config:
            raise ValueError("No API keys found in environment variables.")

        self.config = config
        self.provider = config.get("provider", "Unknown")

        self.llm = ChatOpenAI(
            model=config["model_name"],
            openai_api_base=config["llm_base_url"],
            openai_api_key=config["llm_api_key"],
            temperature=0.2,
            max_tokens=2000,
        )

        self.embeddings = OpenAIEmbeddings(
            model=config["embedding_model"],
            openai_api_base=config["embedding_base_url"],
            openai_api_key=config["embedding_api_key"],
        )

        logger.info(f"Configured: {self.provider}")

    @classmethod
    def create_with_fallback(cls, prefer_deepseek: bool = True) -> Optional["LLMService"]:
        try:
            api_config = APIConfigService.get_api_config(prefer_deepseek=True)
            return cls(api_config)
        except Exception as e:
            logger.warning(f"DeepSeek attempt failed. Trying OpenAI. Reason: {e}")
            try:
                api_config = APIConfigService.get_api_config(prefer_deepseek=False)
                return cls(api_config)
            except Exception as e2:
                logger.error(f"Both API setups failed: {e2}")
                return None


class VectorStoreService:
    """
    Gestiona el índice vectorial FAISS con persistencia en disco.

    - Carga faiss_index/ si existe (allow_dangerous_deserialization=True)
    - merge_from() para añadir documentos sin reconstruir el índice completo
    - save() tras cada merge para no perder datos entre reinicios
    """


    def __init__(
        self,
        embeddings: OpenAIEmbeddings,
        documents: List[Document],
        index_path: str = "faiss_index",
    ):
        if not embeddings:
            raise ValueError("Embeddings must be provided")

        self.index_path = index_path
        self.embeddings = embeddings

        if os.path.exists(index_path) and os.path.isdir(index_path):
            try:
                self.vector_store = FAISS.load_local(
                    index_path, embeddings, allow_dangerous_deserialization=True
                )
                logger.info(f"Loaded FAISS index from {index_path}")

                expected = len(documents)
                existing = self.vector_store.index.ntotal if self.vector_store.index else 0
                if expected == 0:
                    pass
                elif existing != expected:
                    logger.warning(
                        "FAISS index out of sync (%d vectors, %d models) — rebuilding",
                        existing,
                        expected,
                    )
                    self._build_new_index(documents)
                else:
                    logger.info("FAISS index up to date (%d documents)", existing)
            except Exception as e:
                logger.warning(f"Failed to load FAISS index: {e}, building new index")
                self._build_new_index(documents)
        else:
            self._build_new_index(documents)

    def _build_new_index(self, documents: List[Document]):
        if not documents:
            logger.warning("No documents provided, vector store will be empty")
            self.vector_store = None
            return

        try:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
            self.save()
            logger.info("FAISS ready (new index created)")
        except Exception as e:
            logger.error(f"FAISS initialization failed: {e}")
            self.vector_store = None

    def is_ready(self) -> bool:
        return self.vector_store is not None

    def save(self):
        if self.vector_store:
            try:
                self.vector_store.save_local(self.index_path)
                logger.debug(f"Saved FAISS index to {self.index_path}")
            except Exception as e:
                logger.error(f"Failed to save FAISS index: {e}")


def sanitize_input(text: str, max_length: int = 2000) -> str:
    """Sanitize user input for safe LLM prompt injection."""
    if not text or not isinstance(text, str):
        return ""

    sanitized = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
        logger.warning(f"Input truncated to {max_length} characters")

    return re.sub(r"\s+", " ", sanitized).strip()


def _model_title_key(doc) -> str:
    """Stable key for deduplicating retrieved BMC documents."""
    metadata = getattr(doc, "metadata", None) or {}
    title = metadata.get("title") or metadata.get("instruction") or ""
    if not title:
        title = (getattr(doc, "page_content", "") or "")[:120]
    return title.strip().lower()


def dedupe_retrieval_results(
    results: List[Tuple[Any, float]],
    k: int,
) -> List[Tuple[Any, float]]:
    """
    Keep up to k unique business models (by title), best score per title.

    FAISS may return the same model multiple times when the index contains
    duplicate vectors (e.g. after repeated merge_from on startup).
    """
    if not results or k <= 0:
        return []

    best_by_title: Dict[str, Tuple[Any, float]] = {}
    for doc, score in results:
        key = _model_title_key(doc)
        if not key:
            continue
        prev = best_by_title.get(key)
        if prev is None or score < prev[1]:
            best_by_title[key] = (doc, score)

    unique = sorted(best_by_title.values(), key=lambda item: item[1])
    return unique[:k]


def similarity_search_unique(
    vector_store,
    query: str,
    k: int,
    fetch_multiplier: int = 8,
) -> List[Tuple[Any, float]]:
    """Retrieve k distinct BMC models, scanning extra candidates if needed."""
    if not vector_store or k <= 0:
        return []

    total = vector_store.index.ntotal if vector_store.index else 0
    if total <= 0:
        return []

    fetch_k = min(max(k, k * fetch_multiplier), total)
    raw = vector_store.similarity_search_with_score(query, k=fetch_k)
    deduped = dedupe_retrieval_results(raw, k)

    if len(deduped) >= k:
        return deduped

    if fetch_k >= total:
        return deduped

    raw = vector_store.similarity_search_with_score(query, k=total)
    return dedupe_retrieval_results(raw, k)


class RAGService:
    """
    Servicio principal que compone LLM, vector store y modelos BMC.

    En __init__:
        1. Carga business-models-json.txt via load_bmc_json()
        2. prepare_documents() → dicts sin LangChain
        3. Convierte a langchain Document aquí (único punto de acoplamiento)
        4. Inicializa VectorStoreService con persistencia faiss_index/
    """


    def __init__(
        self,
        llm_service: Optional[LLMService] = None,
        vector_store_service: Optional[VectorStoreService] = None,
        bmc_models: Optional[List[Dict[str, str]]] = None,
    ):
        if llm_service is None:
            self.llm_service = LLMService.create_with_fallback()
        else:
            self.llm_service = llm_service

        if bmc_models is None:
            try:
                self.bmc_models = load_bmc_json()
            except Exception:
                logger.error("RAG system cannot proceed without BMC data.")
                self.bmc_models = []
        else:
            self.bmc_models = bmc_models

        if self.llm_service and self.bmc_models:
            doc_dicts = prepare_documents(self.bmc_models)
            documents = [
                Document(page_content=d["page_content"], metadata=d["metadata"])
                for d in doc_dicts
            ]
            if vector_store_service is None:
                self.vector_store_service = VectorStoreService(
                    self.llm_service.embeddings,
                    documents,
                    index_path="faiss_index",
                )
            else:
                self.vector_store_service = vector_store_service
        else:
            self.vector_store_service = None

        self.is_ready = (
            self.llm_service is not None
            and self.vector_store_service is not None
            and self.vector_store_service.is_ready()
        )

    @property
    def llm(self) -> Optional[ChatOpenAI]:
        return self.llm_service.llm if self.llm_service else None

    @property
    def embeddings(self) -> Optional[OpenAIEmbeddings]:
        return self.llm_service.embeddings if self.llm_service else None

    @property
    def vector_store(self) -> Optional[FAISS]:
        return self.vector_store_service.vector_store if self.vector_store_service else None

    @property
    def api_provider(self) -> str:
        return self.llm_service.provider if self.llm_service else "No API"


class RAGApplication:
    """
    Orquestador stateless de consultas RAG — capa de aplicación sobre RAGService.

    NO almacena estado de usuario (modelo, historial, validación). Eso vive en
    gr.State() de gradio_ui.py, único por sesión de navegador.

    Método principal:
        search_and_answer() → (response, history, used_web_verification, session)

    Persistencia:
        validate_and_save_model(bmc_data) — valida duplicados + guarda (usado por UI)
        save_model_to_database(bmc_data)  — wrapper directo a JSONL + FAISS
    """

    def __init__(self, rag_service: RAGService, data_path: str = "business-models-json.txt"):
        self.rag_service = rag_service
        self.data_path = data_path
        self.web_search_service = None
        if self.rag_service.llm:
            try:
                self.web_search_service = WebSearchService(llm=self.rag_service.llm)
                logger.info("Web search service initialized")
            except Exception as e:
                logger.warning(f"Web search service not available: {e}")

    @staticmethod
    def _reference_models_from_results(
        results_with_scores: List[Tuple[Document, float]],
    ) -> List[Dict[str, Any]]:
        refs: List[Dict[str, Any]] = []
        for result, score in results_with_scores:
            refs.append(
                {
                    "title": (result.metadata or {}).get("title", "Unknown"),
                    "distance": float(score),
                }
            )
        return refs

    def _persist_query_session(
        self,
        query: str,
        answer: str,
        session: dict,
        results_with_scores: List[Tuple[Document, float]],
        validation: BMCValidationReport,
    ) -> str:
        session_id = audit_store.save_query_session(
            query=query,
            answer=answer,
            session=session,
            reference_models=self._reference_models_from_results(results_with_scores),
            grounding_score=validation.overall_grounding_score,
            hallucination_count=validation.hallucination_count,
        )
        session["session_id"] = session_id
        return session_id

    def _make_semantic_scorer(
        self,
        context_by_block: Dict[str, List[str]],
        response_items: List[str],
    ) -> Optional[ConfidenceScorer]:
        """
        Construye un scorer de confianza BLOCK-AWARE basado en embeddings.

        Un item del BMC generado se considera anclado si su embedding tiene
        alta similitud con un item del contexto BD recuperado. Esto captura
        paráfrasis semánticas que el keyword overlap pierde
        (ej. "Subscription fees" ≈ "Monthly recurring billing").

        Precisión block-aware:
            La similitud se mide PREFERENTEMENTE contra los items del MISMO
            bloque BMC (un "Revenue Streams" generado contra los "Revenue
            Streams" de los modelos de referencia). La evidencia de otros
            bloques solo cuenta con penalización (CROSS_BLOCK_PENALTY), evitando
            que un item se "ancle" en el bloque equivocado e inflando el score.

        Una sola llamada batch a embed_documents cubre todos los items del
        query, evitando ~N llamadas individuales.

        Args:
            context_by_block: items del contexto agrupados por bloque BMC interno.
            response_items: items planos del BMC generado (para embeber).

        Returns:
            Closure(item, block=None) → float [0, 1]. None si embeddings no
            disponibles o sin contexto (fallback a keyword overlap).
        """
        flat_ctx = [it for items in context_by_block.values() for it in items]
        if not self.rag_service.embeddings or not flat_ctx or not response_items:
            return None

        # Deduplicar para reducir tokens — embeddings son idempotentes por texto
        unique_ctx = list(dict.fromkeys(flat_ctx))
        unique_resp = list(dict.fromkeys(response_items))

        try:
            all_texts = unique_ctx + unique_resp
            vectors = self.rag_service.embeddings.embed_documents(all_texts)
        except Exception as exc:
            logger.warning("Embedding batch failed, falling back to keyword overlap: %s", exc)
            return None

        ctx_arr = np.asarray(vectors[: len(unique_ctx)], dtype=np.float32)
        resp_arr = np.asarray(vectors[len(unique_ctx) :], dtype=np.float32)

        # Normalización L2 para que el producto matricial = cosine similarity
        ctx_norms = np.linalg.norm(ctx_arr, axis=1, keepdims=True)
        ctx_arr = ctx_arr / np.clip(ctx_norms, 1e-9, None)

        resp_norms = np.linalg.norm(resp_arr, axis=1, keepdims=True)
        resp_arr = resp_arr / np.clip(resp_norms, 1e-9, None)

        # Índice item_ctx → fila en ctx_arr, para construir submatrices por bloque
        ctx_index = {text: i for i, text in enumerate(unique_ctx)}
        block_arrs: Dict[str, np.ndarray] = {}
        for block_name, items in context_by_block.items():
            rows = [ctx_index[t] for t in dict.fromkeys(items) if t in ctx_index]
            if rows:
                block_arrs[block_name] = ctx_arr[rows]

        # Lookup table item_text → vector normalizado
        resp_map: Dict[str, np.ndarray] = {
            text: resp_arr[i] for i, text in enumerate(unique_resp)
        }

        def scorer(item: str, block: Optional[str] = None) -> float:
            vec = resp_map.get(item)
            if vec is None:
                return 0.0
            global_sim = float(np.max(ctx_arr @ vec))
            block_arr = block_arrs.get(block) if block else None
            if block_arr is not None:
                block_sim = float(np.max(block_arr @ vec))
                # Same-block evidence domina; cross-block solo cuenta penalizado.
                return max(block_sim, global_sim * CROSS_BLOCK_PENALTY)
            return global_sim

        logger.info(
            "Semantic scorer ready: %d ctx items across %d blocks, %d response items",
            len(unique_ctx),
            len(block_arrs),
            len(unique_resp),
        )
        return scorer

    def _validate_bmc_response(
        self,
        response_text: str,
        context_by_block: Dict[str, List[str]],
        company_name: Optional[str] = None,
        parsed_blocks: Optional[Dict[str, List[str]]] = None,
        require_citations: bool = False,
        reference_model_count: Optional[int] = None,
    ) -> BMCValidationReport:
        """
        Valida el BMC del LLM contra el contexto BD usando similitud semántica
        block-aware.

        Web verify_claim sigue activo como red de seguridad para items que
        el scorer marca como [NO SOURCE] pero podrían ser factualmente ciertos.
        """
        # Web verifier solo cuando la query es sobre una empresa concreta
        # (verify_claim funciona buscando "{company} {claim}" en DDG).
        web_verifier = None
        if self.web_search_service and company_name:
            web_verifier = self.web_search_service.verify_claim

        blocks = (
            parsed_blocks
            if parsed_blocks is not None
            else extract_bmc_blocks_from_response(response_text, preserve_citations=True)
        )

        # Reunir todos los items del BMC generado (sin markers) para embedding batch
        response_items = []
        for items in blocks.values():
            for it in items:
                clean = strip_validation_markers(it.strip())
                if clean and clean.lower() not in ("not available", "n/a", "no data", "insufficient data"):
                    response_items.append(clean)

        scorer = self._make_semantic_scorer(context_by_block, response_items)
        flat_context = [it for items in context_by_block.values() for it in items]

        # Si embeddings fallan, validate_bmc_output usa keyword overlap como fallback
        validation = validate_bmc_output(
            parsed_blocks=blocks,
            retrieved_context="\n".join(flat_context),
            web_verifier=web_verifier,
            company_name=company_name,
            confidence_scorer=scorer,
            require_citations=require_citations,
            reference_model_count=reference_model_count,
        )
        logger.info(
            "BMC validation: score=%.0f%%, hallucinations=%d, web_verified=%d, items=%d, semantic=%s",
            validation.overall_grounding_score * 100,
            validation.hallucination_count,
            validation.web_verified_count,
            validation.total_items,
            scorer is not None,
        )
        return validation

    @staticmethod
    def _extract_context_items_from_results(
        results_with_scores: List[Tuple[Document, float]],
    ) -> List[str]:
        """Aplana los items de los 9 bloques de todos los modelos recuperados."""
        by_block = RAGApplication._extract_context_items_by_block(results_with_scores)
        return [it for items in by_block.values() for it in items]

    @staticmethod
    def _extract_context_items_by_block(
        results_with_scores: List[Tuple[Document, float]],
    ) -> Dict[str, List[str]]:
        """
        Agrupa los items del contexto por bloque BMC interno
        (value_propositions, revenue_streams, ...).

        Habilita el scoring block-aware: cada item generado se compara
        preferentemente contra el MISMO bloque de los modelos de referencia.
        """
        by_block: Dict[str, List[str]] = {}
        for result, _ in results_with_scores:
            blocks = (result.metadata or {}).get("full_data") or {}
            if not blocks:
                # Fallback: parsear desde page_content
                blocks = extract_bmc_blocks_from_response(result.page_content or "")
            for block_name, block_items in blocks.items():
                for it in block_items:
                    if it and it.strip().lower() not in (
                        "not available", "n/a", "no data", "insufficient data",
                    ):
                        by_block.setdefault(block_name, []).append(it.strip())
        return by_block

    @staticmethod
    def _available_items_markdown(
        items_by_block: Dict[str, List[str]],
        structured_context: str,
        *,
        config_key: str,
        is_unknown_company: bool,
    ) -> str:
        """Constraint lists for generation / unknown-company prediction; compact for advisory."""
        if config_key == "generation" or (
            config_key == "information" and is_unknown_company
        ):
            return format_available_items(
                items_by_block, context_json=structured_context
            )
        if config_key == "advisory":
            return format_available_items(
                items_by_block,
                context_json=structured_context,
                max_per_block=8,
                compact=True,
            )
        return ""

    @staticmethod
    def _render_user_prompt(
        template: Callable[..., str],
        structured_context: str,
        query: str,
        available_items_md: str = "",
    ) -> str:
        """Call prompt_template(context, query); inject available_items_md when supported."""
        try:
            return template(
                structured_context,
                query,
                available_items_md=available_items_md,
            )
        except TypeError:
            body = template(structured_context, query)
            extra = (available_items_md or "").strip()
            if extra:
                return f"{body}\n\n{extra}"
            return body

    def _build_retrieval_query(
        self,
        query: str,
        company_name: Optional[str] = None,
        industry_hints: str = "",
    ) -> str:
        """
        Enrich short company queries for FAISS.

        Raw queries like 'what is bolt business model' embed poorly and can
        match unrelated models (e.g. LinkedIn). Prefixing with the BMC title
        pattern plus industry hints from web verification aligns retrieval
        with the correct sector (Bolt → Uber, not LinkedIn).
        """
        if not company_name:
            return query

        parts = [f"Business Model Canvas of {company_name.strip()}"]
        if industry_hints:
            parts.append(industry_hints.strip())
        else:
            query_hints = self._industry_hints_from_query(query)
            if query_hints:
                parts.append(query_hints)
        return " ".join(parts)

    _QUERY_INDUSTRY_RE = re.compile(
        r"\b(vtc|ride[\s-]?hailing|ride[\s-]?sharing|carsharing|car[\s-]?sharing|"
        r"mobility|movilidad|transporte|taxi|cabs?|delivery|drivers?|couriers?)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _industry_hints_from_query(cls, query: str) -> str:
        """Extract mobility/sector keywords the user typed (e.g. VTC, ride-sharing)."""
        if not query:
            return ""
        found: List[str] = []
        seen: set[str] = set()
        for match in cls._QUERY_INDUSTRY_RE.findall(query):
            token = match.lower().replace(" ", "-")
            if token not in seen:
                seen.add(token)
                found.append(token)
        return " ".join(found[:6])

    def _is_company_in_database(self, company_name: str) -> bool:
        if not company_name or not self.rag_service.bmc_models:
            return False

        company_lower = company_name.lower().strip()
        for model in self.rag_service.bmc_models:
            title = model.get("instruction", "").lower()
            if company_lower in title or title in company_lower:
                return True
        return False

    def _add_model_to_vector_store(self, bmc_data: Dict[str, str]) -> bool:
        try:
            blocks = parse_bmc_output(bmc_data.get("output", ""))
            title = bmc_data.get("instruction", "Unknown Business Model")
            text = build_bmc_document_text(title, blocks)

            document = Document(
                page_content=text.strip(),
                metadata={
                    "id": f"web_{hash(title)}",
                    "title": title,
                    "full_data": blocks,
                    "source": "web_search",
                },
            )

            if self.rag_service.vector_store:
                new_store = FAISS.from_documents([document], self.rag_service.embeddings)
                self.rag_service.vector_store.merge_from(new_store)
                if self.rag_service.vector_store_service:
                    self.rag_service.vector_store_service.save()
                logger.info(f"Added new business model to vector store: {title}")
                return True

            logger.warning("Vector store not available")
            return False

        except Exception as e:
            logger.error(f"Error adding model to vector store: {e}")
            return False

    def search_and_answer(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        chat_history: str = "",
        use_web_verification: bool = True,
    ) -> Tuple[str, str, bool, dict]:
        """
        DB-first RAG: predice usando los top-k modelos curados más similares.

        Pipeline:
            1. Sanitiza la query.
            2. Recupera los top-k modelos más similares de la BD (FAISS).
            3. Construye contexto JSON estructurado con sus 9 bloques.
            4. Detecta si la query menciona una empresa concreta (solo para etiquetado,
               NO para enrutar a web).
            5. LLM genera el BMC adaptando los bloques de los modelos recuperados.
            6. Valida cada item del BMC con similitud semántica vs. items del contexto BD.
            7. Items [NO SOURCE] se re-verifican opcionalmente vía verify_claim (web).
            8. Devuelve respuesta + session state para gr.State().

        Args:
            query: Pregunta o idea de negocio del usuario.
            top_k: Número de modelos similares a recuperar (default 5).
            chat_history: Historial markdown previo.
            use_web_verification: Si True, items [NO SOURCE] se re-verifican vía DuckDuckGo.
                La existencia de la empresa se comprueba siempre antes del RAG (independiente
                de este flag).

        Returns:
            (full_response, new_history, used_web_verification, session_state)
        """
        empty = empty_session_state()
        if not query.strip():
            return "Please enter a query.", chat_history, False, empty

        if not self.rag_service.is_ready:
            return "System not fully configured. Check API keys and data loading.", chat_history, False, empty

        try:
            query = sanitize_input(query)

            # --- 1. Detección de empresa + verificación web (ortografía / existencia) ---
            company_name = None
            company_verify_banner = ""
            industry_hints = ""
            if self.web_search_service:
                company_name = self.web_search_service.extract_company_name(query)

            is_company_in_db = bool(company_name) and self._is_company_in_database(company_name)
            is_unknown_company = bool(company_name) and not is_company_in_db

            # Pre-check web OBLIGATORIO: empresa detectada y no está en BD curada
            if company_name and self.web_search_service and not is_company_in_db:
                verification = self.web_search_service.verify_company(company_name)
                industry_hints = verification.industry_hints or self._industry_hints_from_query(query)
                if not verification.exists:
                    if verification.inconclusive:
                        company_name = verification.verified_name
                        company_verify_banner = (
                            f"> ⚠️ **Company verification inconclusive:** Web search returned "
                            f"no results for **{verification.input_name}**. Proceeding as a "
                            f"prediction using **{company_name}** — review before saving.\n\n"
                        )
                    else:
                        suggestions = ""
                        if verification.suggestions:
                            suggestions = (
                                "\n\n**Did you mean:** "
                                + ", ".join(f"*{s}*" for s in verification.suggestions)
                            )
                        return (
                            f"> ⚠️ **Company not verified:** Could not confirm that "
                            f"**{company_name}** exists as a real company.\n\n"
                            f"Please check the spelling and try again.{suggestions}",
                            chat_history,
                            False,
                            empty,
                        )
                elif verification.was_renamed:
                    company_verify_banner = (
                        f"> ℹ️ **Company verified:** Using **{verification.verified_name}** "
                        f"(you entered \"{verification.input_name}\").\n\n"
                    )
                    company_name = verification.verified_name
                else:
                    company_name = verification.verified_name
                    company_verify_banner = (
                        f"> ✅ **Company verified:** **{company_name}** "
                        f"confirmed via web search.\n\n"
                    )

            # --- 2. Recuperar top-k modelos BD por similitud ---
            k = max(1, min(top_k, len(self.rag_service.bmc_models)))
            retrieval_query = self._build_retrieval_query(
                query, company_name=company_name, industry_hints=industry_hints
            )
            logger.info("FAISS retrieval query: %r", retrieval_query)
            results_with_scores = similarity_search_unique(
                self.rag_service.vector_store,
                retrieval_query,
                k=k,
            )
            if not results_with_scores:
                return "No similar business models found. Try different keywords.", chat_history, False, empty

            # --- 3. Contexto JSON estructurado (solo BD, sin web) ---
            structured_context = build_structured_bmc_context(results_with_scores)
            if is_unknown_company:
                # Nota explícita al LLM: la empresa no está en BD → es una predicción
                # por similitud, no una respuesta factual sobre la empresa.
                ctx_payload = json.loads(structured_context)
                structured_context = json.dumps(
                    {
                        "note": (
                            f"The exact company '{company_name}' is NOT in the database. "
                            "Predict its business model by ADAPTING the block patterns "
                            "from the similar reference models below. Clearly mark items "
                            "as inferences from similar companies."
                        ),
                        "citation_format": ctx_payload.get(
                            "citation_format", "[Model #<model_id>]"
                        ),
                        "reference_models": ctx_payload["reference_models"],
                    },
                    indent=2,
                    ensure_ascii=False,
                )

            # --- 4. Generación LLM con prompt anclado a BD + items disponibles ---
            prompt_config, config_key = get_prompt_config(query)
            context_by_block = self._extract_context_items_by_block(results_with_scores)
            available_items_md = self._available_items_markdown(
                context_by_block,
                structured_context,
                config_key=config_key,
                is_unknown_company=is_unknown_company,
            )
            prompt = self._render_user_prompt(
                prompt_config.prompt_template,
                structured_context,
                query,
                available_items_md,
            )
            full_prompt = f"System Instruction: {prompt_config.system_instruction}\n\n{prompt}"
            response = self.rag_service.llm.invoke([HumanMessage(content=full_prompt)]).content

            # --- 5. Validación con scorer semántico block-aware (embeddings) ---
            parsed_blocks = extract_bmc_blocks_from_response(
                response, preserve_citations=True
            )
            validation = self._validate_bmc_response(
                response_text=response,
                context_by_block=context_by_block,
                company_name=company_name if use_web_verification else None,
                parsed_blocks=parsed_blocks,
                require_citations=True,
                reference_model_count=len(results_with_scores),
            )

            # --- 6. Construir markdown de respuesta ---
            validation_banner = format_validation_banner(validation)
            sources = self._build_sources_markdown(results_with_scores, validation)

            # --- 7. Determinar tipo de modelo para session state (canvas) ---
            session_model: Optional[Dict[str, str]] = None
            session_is_prediction = False

            has_bmc_content = any(
                item.strip().lower() not in ("not available", "n/a", "no data", "insufficient data")
                for items in parsed_blocks.values()
                for item in items
            )

            if has_bmc_content:
                if config_key == "generation":
                    session_model = {
                        "instruction": f"Generated Business Model: {query[:50]}",
                        "output": response,
                    }
                    session_is_prediction = True
                    logger.info("Stored generated model — awaiting user approval")
                elif company_name:
                    session_model = {
                        "instruction": f"Business Model Canvas of {company_name}",
                        "output": response,
                    }
                    session_is_prediction = is_unknown_company
                    if is_unknown_company:
                        logger.info(f"Stored predicted model for '{company_name}' — awaiting user approval")
                    else:
                        logger.info(f"Stored retrieved model for '{company_name}' in session canvas")
                else:
                    session_model = {
                        "instruction": f"Business Model: {query[:50]}",
                        "output": response,
                    }
                    session_is_prediction = config_key == "generation"
                    logger.info("Stored BMC from response in session canvas")

            if session_is_prediction and session_model:
                header = (
                    "\n\n---\n\n## **PREDICTED MODEL — Review Before Saving**\n\n"
                    "This BMC is a prediction adapted from the most similar curated models "
                    "in the database. Review and edit the canvas below before saving.\n\n"
                )
                full_response = validation_banner + company_verify_banner + header + response + sources
            else:
                full_response = validation_banner + company_verify_banner + response + sources

            # Snippet del historial
            preview_lines = response.split("\n")[:5]
            response_preview = "\n".join(preview_lines).strip()
            if len(response.split("\n")) > 5:
                response_preview += "..."
            new_history = f"{chat_history}\n\n**You:** {query}\n\n**Assistant:** {response_preview}\n"

            session = {
                "session_id": None,
                "model": session_model,
                "is_prediction": session_is_prediction,
                "validation": validation_report_to_session(validation),
                "company_name": company_name,
            }
            self._persist_query_session(
                query, full_response, session, results_with_scores, validation
            )
            used_web_verification = use_web_verification and validation.web_verified_count > 0
            return full_response, new_history, used_web_verification, session

        except Exception as e:
            logger.error(f"Error in RAG search: {str(e)}", exc_info=True)
            return f"Error: {str(e)}", chat_history, False, empty_session_state()

    def _build_sources_markdown(
        self,
        results_with_scores: List[Tuple[Document, float]],
        validation: BMCValidationReport,
    ) -> str:
        """Renderiza la sección de fuentes (modelos referenciados + AI provider)."""
        md = "\n\n---\n\n## **Reference Models from Database**\n"
        md += f"Generation grounded in **{len(results_with_scores)}** most similar curated models:\n\n"
        md += "| # | Business Model | Distance |\n|---|---|---|\n"
        for i, (result, score) in enumerate(results_with_scores, 1):
            title = result.metadata.get("title", "Unknown")
            md += f"| {i} | {title} | `{score:.4f}` |\n"

        md += f"\n**Validation:** {validation.total_items} items checked"
        if validation.web_verified_count:
            md += f" · {validation.web_verified_count} confirmed via web search"
        md += f"\n\n**AI Provider:** {self.rag_service.api_provider}\n"
        return md

    def save_model_to_json(
        self, model_data: Dict[str, str], file_path: Optional[str] = None
    ) -> bool:
        """Persiste un modelo BMC en JSONL y lo añade al vector store."""
        if not settings.allow_canvas_persistence():
            logger.warning(settings.CANVAS_PERSISTENCE_DISABLED)
            return False
        if not model_data:
            logger.warning("No model to save — model_data is empty")
            return False

        model_instruction = model_data.get("instruction", "")
        file_path = file_path or self.data_path
        # The lock excludes other writers. It does not reload another process's
        # in-memory FAISS index, and the FAISS save inside
        # _add_model_to_vector_store is not one transaction with the JSONL append.
        with canvas_persist_lock():
            with ExclusiveFileLock(file_path):
                return self._save_model_to_json_locked(model_data, file_path, model_instruction)

    def _save_model_to_json_locked(
        self, model_data: Dict[str, str], file_path: str, model_instruction: str
    ) -> bool:
        if any(m.get("instruction") == model_instruction for m in self.rag_service.bmc_models):
            logger.info(f"Model '{model_instruction}' already exists. Skipping save.")
            return False

        if not self._add_model_to_vector_store(model_data):
            logger.error("Failed to add model to vector store")
            return False

        save_data = {
            "instruction": model_data.get("instruction", ""),
            "output": model_data.get("output", ""),
        }

        try:
            tmp_file = tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8", suffix=".tmp")
            tmp_path = tmp_file.name

            try:
                json.dump(save_data, tmp_file, ensure_ascii=False)
                tmp_file.write("\n")
                tmp_file.close()

                with open(file_path, "a", encoding="utf-8") as f:
                    with open(tmp_path, "r", encoding="utf-8") as tmp:
                        f.write(tmp.read())

                self.rag_service.bmc_models.append(save_data)

                if self.rag_service.vector_store_service:
                    self.rag_service.vector_store_service.save()

                logger.info(f"Saved model '{model_instruction}' to {file_path}")
                return True

            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        except Exception as e:
            logger.error(f"Failed to save model to JSON: {e}")
            return False

    def validate_and_save_model(
        self,
        model_data: Dict[str, str],
        session_id: Optional[str] = None,
        file_path: Optional[str] = None,
    ) -> Tuple[str, bool]:
        """Valida duplicados y persiste un modelo BMC recibido explícitamente."""
        if not settings.allow_canvas_persistence():
            return settings.CANVAS_PERSISTENCE_DISABLED, False
        if not model_data:
            return "No model available to save. Please retrieve a model first.", False

        try:
            model_instruction = model_data.get("instruction", "")
            company_name = model_instruction.replace("Business Model Canvas of ", "").strip()

            if any(m.get("instruction") == model_instruction for m in self.rag_service.bmc_models):
                if session_id:
                    audit_store.append_session_event(
                        session_id,
                        "canvas.duplicate_rejected",
                        {"instruction": model_instruction},
                    )
                return f"Model for '{company_name}' is already in the database.", False

            success = self.save_model_to_json(model_data, file_path=file_path)

            if session_id:
                audit_store.append_session_event(
                    session_id,
                    "canvas.saved" if success else "canvas.save_failed",
                    {"instruction": model_instruction, "saved": success},
                )

            if success:
                return f"Successfully saved business model for '{company_name}' to the database!", True
            return f"Failed to save business model for '{company_name}'.", False

        except Exception as e:
            logger.error(f"Error validating and saving model: {e}")
            return f"Error saving model: {str(e)}", False

    def save_model_to_database(
        self, bmc_data: Dict[str, str], file_path: Optional[str] = None
    ) -> bool:
        """Guarda un modelo BMC en la base de datos (JSONL + FAISS)."""
        return self.save_model_to_json(bmc_data, file_path)

    def _generate_roi_improvement_tips(self, bmc_data: Dict[str, str], company_name: str) -> str:
        try:
            output_text = bmc_data.get("output", "")

            try:
                blocks = parse_bmc_output(output_text)
                bmc_summary = f"""
Business Model Canvas for {company_name}:

Value Propositions: {', '.join(blocks.get('value_propositions', ['Not available']))}
Customer Segments: {', '.join(blocks.get('customer_segments', ['Not available']))}
Channels: {', '.join(blocks.get('channels', ['Not available']))}
Customer Relationships: {', '.join(blocks.get('customer_relationships', ['Not available']))}
Revenue Streams: {', '.join(blocks.get('revenue_streams', ['Not available']))}
Key Resources: {', '.join(blocks.get('key_resources', ['Not available']))}
Key Activities: {', '.join(blocks.get('key_activities', ['Not available']))}
Key Partnerships: {', '.join(blocks.get('key_partnerships', ['Not available']))}
Cost Structure: {', '.join(blocks.get('cost_structure', ['Not available']))}
"""
            except Exception:
                bmc_summary = f"""
Business Model Canvas for {company_name}:

{output_text[:2000]}
"""

            roi_prompt = f"""You are a business strategy consultant specializing in ROI optimization. Analyze the following business model and provide exactly 3 specific, actionable ROI improvement recommendations.

{bmc_summary}

Generate 3 ROI-focused improvement tips specific to this business model with estimated ROI impact.

ROI Improvement Recommendations for {company_name}:"""

            roi_tips = self.rag_service.llm.invoke([HumanMessage(content=roi_prompt)]).content

            formatted_tips = "---\n\n## **3 ROI-Focused Business Model Improvement Tips**\n\n"
            formatted_tips += f"Based on the specific business model analysis for **{company_name}**, here are three personalized strategic recommendations to improve ROI:\n\n"
            formatted_tips += roi_tips
            return formatted_tips

        except Exception as e:
            logger.error(f"Error generating ROI tips: {e}")
            return self._get_generic_roi_tips()

    def _get_generic_roi_tips(self) -> str:
        return """---\n\n## **3 ROI-Focused Business Model Improvement Tips**\n\n
Based on the business model analysis above, here are three strategic recommendations to improve ROI:\n\n
### 1. **Optimize Revenue Streams for Maximum ROI**
- Focus on high-margin revenue streams and tiered pricing models.
- Reduce customer acquisition cost (CAC) to improve ROI by 40-60% over 12 months.\n\n
### 2. **Streamline Cost Structure to Improve Profitability**
- Automate key activities and leverage strategic partnerships.
- Optimize resource allocation using data analytics.\n\n
### 3. **Enhance Customer Relationships for Better Retention ROI**
- Increase customer lifetime value (LTV) through retention strategies.
- Develop upsell and cross-sell programs for existing customers.\n\n"""
