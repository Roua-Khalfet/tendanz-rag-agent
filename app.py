"""
Tendanz — Agent RAG + outil métier (interface Streamlit).

Lancement :
    streamlit run app.py
"""
from __future__ import annotations

import asyncio
import os
import tempfile
from typing import List, Optional

import streamlit as st

from tendanz_rag.agent import RAGAgent
from tendanz_rag.config import describe, load_env
from tendanz_rag.mcp_client import MCPToolbox
from tendanz_rag.store import KnowledgeBase

load_env()  # .env -> os.environ

st.set_page_config(page_title="Tendanz — Agent RAG assurance", page_icon="📄", layout="wide")

DATA_DIR = os.getenv("TENDANZ_STORAGE", "storage")
PRODUCTS = ["", "AUTO", "MRH", "SNR", "SR", "GENERIQUE"]
PRODUCT_LABELS = {
    "": "Détection automatique",
    "AUTO": "Automobile",
    "MRH": "Multirisque habitation",
    "SNR": "Santé non responsable",
    "SR": "Santé responsable",
    "GENERIQUE": "Générique",
}

EXAMPLES = [
    "Qu'est-ce qu'un conducteur inexpérimenté ?",
    "Le bris de glace est-il couvert par le contrat habitation ? Avec quelle franchise ?",
    "Les dépassements d'honoraires sont-ils remboursés par le contrat santé responsable ?",
    "Quel est le délai de préavis pour résilier le contrat ?",
    "Mon client CT00031 a-t-il un jeune conducteur déclaré ?",
    "Contrat CT00021 : sinistre bris de glace de 900 €, permis depuis 1 an. Couvert et indemnisé combien ?",
]


@st.cache_resource(show_spinner="Chargement de la base de connaissances…")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase(DATA_DIR)


def run_agent(question: str, product: Optional[str], k: int):
    kb = get_kb()
    agent = RAGAgent(kb)
    return asyncio.run(agent.ask_async(question, product=product or None, k=k))


# ---------------------------------------------------------------------------
# Barre latérale : base de connaissances
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("📚 Base de connaissances")
    kb = get_kb()
    stats = kb.stats()
    c1, c2 = st.columns(2)
    c1.metric("Documents", stats["documents"])
    c2.metric("Extraits", stats["chunks"])

    for d in kb.documents():
        st.caption(f"• **{d['title']}** — {d['product']} — {d['n_chunks']} extraits"
                   + (f" — réf. {d['reference']}" if d["reference"] else ""))

    st.divider()
    st.subheader("➕ Ajouter une CG (PDF)")
    uploaded = st.file_uploader("Déposez un PDF : il devient interrogeable immédiatement.",
                                type=["pdf"], accept_multiple_files=False)
    col1, col2 = st.columns([1, 1])
    prod = col1.selectbox("Produit", PRODUCTS, format_func=lambda p: PRODUCT_LABELS[p], index=0)
    title = col2.text_input("Titre (optionnel)", value="")
    extract_tables = st.checkbox("Extraire les tableaux (plus lent)", value=False,
                                 help="Reconstruit les tableaux franchises / plafonds. Utile pour les CG MRH.")

    if uploaded is not None and st.button("Indexer le PDF", type="primary"):
        with st.spinner("Extraction du texte, OCR si nécessaire, découpage et vectorisation…"):
            tmp = os.path.join(tempfile.gettempdir(), uploaded.name)
            with open(tmp, "wb") as f:
                f.write(uploaded.getvalue())
            doc_id = os.path.splitext(uploaded.name)[0].lower().replace(" ", "-")
            try:
                res = kb.add_pdf(tmp, doc_id=doc_id, title=title or None,
                                 product=prod or None, extract_tables_flag=extract_tables)
                st.success(f"« {res['title']} » indexé : {res['chunks']} extraits"
                           + (f" (OCR : {res['ocr_pages']} pages)" if res.get("ocr_pages") else ""))
                st.cache_resource.clear()
            except Exception as exc:
                st.error(f"Échec de l'indexation : {exc}")

    st.divider()
    st.caption("Outil d'aide à la décision — les réponses ne remplacent pas les CG ni la décision du gestionnaire.")

# ---------------------------------------------------------------------------
# Zone principale
# ---------------------------------------------------------------------------

st.title("Tendanz — Agent RAG sur les Conditions Générales")
st.caption("Posez une question en langage naturel : l'agent cherche dans les CG, cite ses sources "
           "et interroge l'outil métier (serveur MCP) quand la question porte sur un contrat ou un calcul.")

with st.expander("Exemples de questions", expanded=False):
    for ex in EXAMPLES:
        st.markdown(f"- {ex}")

c1, c2 = st.columns([3, 1])
question = c1.text_input("Votre question", placeholder="Ex. : Le bris de glace est-il couvert par le contrat habitation ?")
k = c2.slider("Extraits récupérés", 3, 10, 6)

if st.button("Répondre", type="primary") and question.strip():
    with st.spinner("Recherche dans les CG et génération de la réponse…"):
        result = run_agent(question.strip(), None, k)

    if result.error:
        st.error(f"Erreur : {result.error}")
    if result.warnings:
        for w in result.warnings:
            st.warning(w)

    st.subheader("Réponse")
    st.markdown(result.answer or "_(aucune réponse)_")

    if result.tool_calls:
        st.subheader("🔧 Outil métier (MCP)")
        for tc in result.tool_calls:
            with st.expander(f"{tc['tool']} — {tc['arguments']}", expanded=False):
                st.code(tc["result"], language="json")

    if result.citations:
        st.subheader("📎 Sources citées")
        for cit in result.citations:
            with st.expander(f"[{cit.n}] {cit.doc_title} — page {cit.page} — {cit.section or 'texte'}", expanded=False):
                st.caption(f"Produit : {cit.product} — pertinence : {cit.score:.2f}")
                st.write(cit.excerpt)
