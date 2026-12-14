"""
Capa de presentación Gradio — sin lógica de negocio.

Arquitectura UI:
    - Dos pestañas: Q&A (respuesta + historial) y Business Model Canvas (9 bloques)
    - Estado de sesión via gr.State() — CRÍTICO para concurrencia multi-usuario
    - Event handlers delegan toda la lógica a RAGApplication

Estado por sesión (gr.State):
    Cada navegador mantiene su propio dict independiente:
    {
        "model": {"instruction": str, "output": str} | None,
        "is_prediction": bool,
        "validation": dict | None   # BMCValidationReport serializado
    }

    NUNCA usar rag_app._last_retrieved_model para UI — es estado global compartido
    y causaría que el Usuario B sobrescriba el canvas del Usuario A.

Indicadores del canvas (post-validación semántica):
    ✅  Grounded en contexto BD (similitud ≥ 0.55)
    🌐  Re-verificado via web search (verify_claim)
    🔶  Inferido (similitud 0.35–0.55)
    ⚠️  Sin fuente verificable — revisar antes de guardar
    ❓  Estado desconocido

Guardado:
    save_approved_bmc() → validate_and_save_model() (bloquea duplicados por
    instruction antes de persistir en JSONL + FAISS).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from bmc_parser import (
    BMC_KEYS,
    BMC_MAX_ITEMS,
    BMC_MIN_ITEMS,
    get_bmc_blocks_from_model,
    format_bmc_items_for_display,
    normalize_block_items,
)
from bmc_validator import (
    empty_session_state,
    format_bmc_with_validation,
    strip_validation_markers,
    validation_report_from_session,
)
from rag_service import RAGApplication

logger = logging.getLogger(__name__)


def _canvas_values_from_session(session: Dict[str, Any]) -> List[str]:
    """Build the 9 BMC textbox values from per-session state."""
    empty = [""] * 9
    model = session.get("model") if session else None
    if not model:
        return empty

    blocks, _ = get_bmc_blocks_from_model(model, session.get("is_prediction", False))
    validation = validation_report_from_session(session.get("validation"))

    if validation:
        formatted = format_bmc_with_validation(blocks, validation)
        return [
            formatted.get("key_partnerships", ""),
            formatted.get("key_activities", ""),
            formatted.get("key_resources", ""),
            formatted.get("value_propositions", ""),
            formatted.get("customer_relationships", ""),
            formatted.get("channels", ""),
            formatted.get("customer_segments", ""),
            formatted.get("cost_structure", ""),
            formatted.get("revenue_streams", ""),
        ]

    return [
        format_bmc_items_for_display(blocks.get("key_partnerships", [])),
        format_bmc_items_for_display(blocks.get("key_activities", [])),
        format_bmc_items_for_display(blocks.get("key_resources", [])),
        format_bmc_items_for_display(blocks.get("value_propositions", [])),
        format_bmc_items_for_display(blocks.get("customer_relationships", [])),
        format_bmc_items_for_display(blocks.get("channels", [])),
        format_bmc_items_for_display(blocks.get("customer_segments", [])),
        format_bmc_items_for_display(blocks.get("cost_structure", [])),
        format_bmc_items_for_display(blocks.get("revenue_streams", [])),
    ]


def _company_label_from_session(session: Dict[str, Any]) -> Optional[str]:
    """Display name for the canvas header (e.g. taxi.me, Lyft)."""
    if not session:
        return None
    if session.get("company_name"):
        return str(session["company_name"]).strip()
    model = session.get("model")
    if not model:
        return None
    instruction = model.get("instruction", "")
    for prefix in (
        "Business Model Canvas of ",
        "Generated Business Model: ",
        "Business Model: ",
    ):
        if instruction.startswith(prefix):
            label = instruction[len(prefix):].strip()
            if label:
                return label
    return instruction.strip() or None


def _format_canvas_header(company_label: Optional[str] = None) -> str:
    """Markdown header for the BMC tab, including company name when known."""
    if company_label:
        title = f"### **{company_label} — Interactive Business Model Canvas**"
    else:
        title = "### **Interactive Business Model Canvas**"
    return f"""{title}

**Canvas legend:** ✅ grounded · 🌐 web verified · 🔶 inferred · ⚠️ unverified · ❓ unknown

Each block supports **{BMC_MIN_ITEMS}–{BMC_MAX_ITEMS} items** (one per line).
"""


def create_interface(rag_app: RAGApplication):
    """Create Gradio interface with RAG application instance."""
    if rag_app.rag_service.is_ready:
        initial_status = (
            f"System Ready. Using **{rag_app.rag_service.api_provider}** "
            f"and {len(rag_app.rag_service.bmc_models)} models loaded."
        )
    else:
        initial_status = "System Setup Failed. Please check API keys in .env file."

    with gr.Blocks(title="RAG Business Model Q&A") as iface:
        session_state = gr.State(empty_session_state())

        gr.HTML(f"""
        <div style='text-align: center; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px;'>
            <h1>RAG Business Model Q&A System</h1>
            <p>Ask questions about business models OR generate new ones!</p>
            <p style='font-size: 0.85rem; margin-top: 10px;'>{initial_status}</p>
        </div>
        """)

        with gr.Tabs():
            with gr.Tab("Q&A Interface"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.Markdown("### **Ask Your Question or Describe Your Business Idea**")
                        query_input = gr.Textbox(
                            lines=3,
                            label="Your Query",
                            placeholder="Examples:\n• What is Deloitte's business model?\n• Create a BMC for an AI coaching app",
                            info="Ask about existing models OR describe a new business idea",
                        )
                        with gr.Row():
                            top_k_slider = gr.Slider(
                                1, 10, 5, step=1,
                                label="Reference Models (top-k)",
                                info="Número de modelos curados más similares a usar como base (5 recomendado).",
                            )
                        web_search_checkbox = gr.Checkbox(
                            value=True,
                            label="Web item verification",
                            info="Re-verifica items del canvas sin anclaje en BD. "
                            "La existencia de la empresa se comprueba siempre antes del RAG.",
                        )
                        submit_btn = gr.Button("Search & Answer", variant="primary", size="lg")
                        clear_btn = gr.Button("Clear Chat", size="sm")
                        gr.Markdown("""
                        ### **Query Examples:**
                        - "What is Deloitte's business model?"
                        - "How can I monetize a fintech app?"
                        - "Create a BMC for an AI fitness coach"
                        """)

                    with gr.Column(scale=3):
                        gr.Markdown("### **Answer (Includes Grounding Sources)**")
                        output = gr.Markdown(
                            value="Ask a question or describe a business idea above!",
                        )
                        gr.Markdown("### **Chat History**")
                        chat_history = gr.Textbox(
                            lines=10,
                            label="Conversation",
                            interactive=False,
                            value="Chat history will appear here...",
                        )

            with gr.Tab("Business Model Canvas"):
                canvas_header = gr.Markdown(_format_canvas_header())

                bmc_textboxes = {}
                placeholder = f"Enter items (one per line, {BMC_MIN_ITEMS}-{BMC_MAX_ITEMS} items)"

                with gr.Row():
                    bmc_textboxes["key_partnerships"] = gr.Textbox(
                        label="Key Partnerships", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["key_activities"] = gr.Textbox(
                        label="Key Activities", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["key_resources"] = gr.Textbox(
                        label="Key Resources", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )

                with gr.Row():
                    bmc_textboxes["value_propositions"] = gr.Textbox(
                        label="Value Propositions", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["customer_relationships"] = gr.Textbox(
                        label="Customer Relationships", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["channels"] = gr.Textbox(
                        label="Channels", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )

                with gr.Row():
                    bmc_textboxes["customer_segments"] = gr.Textbox(
                        label="Customer Segments", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["cost_structure"] = gr.Textbox(
                        label="Cost Structure", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )
                    bmc_textboxes["revenue_streams"] = gr.Textbox(
                        label="Revenue Streams", lines=5, placeholder=placeholder, elem_classes=["bmc-block"],
                    )

                save_bmc_btn = gr.Button("Save Approved BMC to Database", variant="primary", size="lg")
                save_status = gr.Markdown()

        iface.css = """
        .bmc-block {
            border: 2px solid #ccc !important;
            border-radius: 8px !important;
            padding: 10px !important;
        }
        """

        def rag_search_wrapper(
            query: str,
            top_k: float,
            history: str,
            use_web_verification: bool,
            session: Dict[str, Any],
            request: gr.Request = None,
        ) -> Tuple[Any, ...]:
            try:
                from fastapi import HTTPException
                from security import enforce_gradio_rate_limit

                if request is not None:
                    enforce_gradio_rate_limit(request, "search")
            except HTTPException:
                header = _format_canvas_header(_company_label_from_session(session))
                canvas = _canvas_values_from_session(session or {})
                return (
                    "Rate limit exceeded. Try again in a minute.",
                    history,
                    header,
                    *canvas,
                    session,
                )

            response, new_history, _, session = rag_app.search_and_answer(
                query,
                top_k=int(top_k),
                chat_history=history,
                use_web_verification=use_web_verification,
            )
            canvas = _canvas_values_from_session(session)
            header = _format_canvas_header(_company_label_from_session(session))
            return (response, new_history, header, *canvas, session)

        def save_approved_bmc(
            key_partnerships: str,
            key_activities: str,
            key_resources: str,
            value_propositions: str,
            customer_relationships: str,
            channels: str,
            customer_segments: str,
            cost_structure: str,
            revenue_streams: str,
            session: Dict[str, Any],
            request: gr.Request = None,
        ) -> Tuple[str, Dict[str, Any]]:
            if not session or not session.get("model"):
                return "No model available to save. Please search/generate a model first.", session

            try:
                from fastapi import HTTPException
                from security import enforce_gradio_rate_limit

                if request is not None:
                    enforce_gradio_rate_limit(request, "save")
            except HTTPException:
                return "Rate limit exceeded. Try again in a minute.", session

            try:
                textbox_values = {
                    "key_partnerships": key_partnerships,
                    "key_activities": key_activities,
                    "key_resources": key_resources,
                    "value_propositions": value_propositions,
                    "customer_relationships": customer_relationships,
                    "channels": channels,
                    "customer_segments": customer_segments,
                    "cost_structure": cost_structure,
                    "revenue_streams": revenue_streams,
                }

                blocks = {}
                for key, text_value in textbox_values.items():
                    values = [
                        strip_validation_markers(v.strip())
                        for v in text_value.splitlines()
                        if v.strip()
                    ]
                    blocks[key] = normalize_block_items(values)

                output_parts = []
                for key, display_name in BMC_KEYS:
                    items = blocks.get(key, ["Not available"] * BMC_MIN_ITEMS)
                    output_parts.append(f"{display_name}: {', '.join(items)}")

                title = session["model"].get("instruction", "Approved Business Model")
                bmc_data = {"instruction": title, "output": "; ".join(output_parts)}

                # validate_and_save_model bloquea duplicados por instruction y
                # devuelve un mensaje específico (con nombre de empresa) en vez
                # de un bool opaco — mejor UX que save_model_to_database.
                message, success = rag_app.validate_and_save_model(
                    bmc_data, session_id=session.get("session_id")
                )

                if success:
                    return message, empty_session_state()
                return message, session

            except Exception as e:
                logger.error(f"Error saving approved BMC: {e}")
                return f"Error saving model: {str(e)}", session

        def clear_chat(session: Dict[str, Any]) -> Tuple[Any, ...]:
            # Historial y canvas viven en componentes Gradio + session_state — no en RAGApplication.
            # Reset: query, history, top_k=5, web verification on, canvas vacío, session vacía.
            return "", "Chat cleared.", 5, True, _format_canvas_header(), *([""] * 9), empty_session_state()

        search_outputs = [
            output,
            chat_history,
            canvas_header,
            bmc_textboxes["key_partnerships"],
            bmc_textboxes["key_activities"],
            bmc_textboxes["key_resources"],
            bmc_textboxes["value_propositions"],
            bmc_textboxes["customer_relationships"],
            bmc_textboxes["channels"],
            bmc_textboxes["customer_segments"],
            bmc_textboxes["cost_structure"],
            bmc_textboxes["revenue_streams"],
            session_state,
        ]

        search_inputs = [
            query_input,
            top_k_slider,
            chat_history,
            web_search_checkbox,
            session_state,
        ]

        submit_btn.click(
            fn=rag_search_wrapper,
            inputs=search_inputs,
            outputs=search_outputs,
            show_progress=True,
        )

        clear_btn.click(
            fn=clear_chat,
            inputs=[session_state],
            outputs=[query_input, chat_history, top_k_slider, web_search_checkbox, canvas_header] + list(bmc_textboxes.values()) + [session_state],
        )

        query_input.submit(
            fn=rag_search_wrapper,
            inputs=search_inputs,
            outputs=search_outputs,
            show_progress=True,
        )

        save_bmc_btn.click(
            fn=save_approved_bmc,
            inputs=list(bmc_textboxes.values()) + [session_state],
            outputs=[save_status, session_state],
            show_progress=True,
        )

    return iface
