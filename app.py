"""Interface web : streamlit run app.py"""
from __future__ import annotations

import json
import os

import streamlit as st

from tendanz_rag.agent import AgentResult, RAGAgent
from tendanz_rag.config import describe, load_env
from tendanz_rag.store import KnowledgeBase, slug

load_env()
STORAGE = os.getenv("TENDANZ_STORAGE") or "storage"
PRODUCTS = {"": "Détection automatique", "AUTO": "Automobile", "MRH": "Multirisque habitation",
            "SR": "Santé responsable", "SNR": "Santé non responsable"}
EXAMPLES = [
    "Quel est le délai de préavis pour résilier le contrat ?",
    "Qu'est-ce qu'un conducteur inexpérimenté ?",
    "Contrat CT00011 : une tempête a causé 1 200 € de dégâts à la toiture. Quelle indemnité estimer ?",
    "Avant quelle date le client du contrat CT00091 doit-il résilier pour partir à l'échéance ?",
]

st.set_page_config(page_title="Agent CG assurance", page_icon=":material/policy:", layout="wide")


@st.cache_resource(show_spinner="Chargement de la base de connaissances...")
def get_kb() -> KnowledgeBase:
    return KnowledgeBase(STORAGE)


def render(r: AgentResult) -> None:
    if r.error:
        st.error(r.error)
    st.markdown(r.answer.replace("$", "\\$"))
    for w in r.warnings:
        st.warning(w)
    for n in r.notes:
        st.caption(n)
    if r.cited:
        with st.expander(f"Sources citées ({len(r.cited)})"):
            for s in r.cited:
                st.markdown(f"**{s.label}**")
                st.text(s.text)
    if r.tool_calls:
        with st.expander(f"Outils appelés ({len(r.tool_calls)})"):
            for c in r.tool_calls:
                st.markdown(f"**{c['tool']}**")
                st.json(c["arguments"], expanded=True)
                try:
                    st.json(json.loads(c["result"]), expanded=False)
                except ValueError:
                    st.caption(c["result"])


def index_upload(kb: KnowledgeBase, file, product: str, title: str) -> None:
    folder = os.path.join(STORAGE, "uploads")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, slug(file.name) + ".pdf")      # nom assaini, copie conservée
    with open(path, "wb") as f:
        f.write(file.getbuffer())
    try:
        with st.spinner("Lecture, découpage et indexation (plus long si le PDF est scanné)..."):
            res = kb.add_pdf(path, title=title.strip() or None, product=product or None)
    except Exception as exc:
        st.error(f"Indexation impossible : {exc}")
        return
    msg = f"« {res['title']} » est interrogeable : {res['chunks']} extraits, produit {res['product']}."
    if res["alerts"]:
        msg += " Consigne cachée retirée, page " + ", ".join(str(a["page"]) for a in res["alerts"]) + "."
    st.session_state["flash"] = msg
    st.session_state["upload_key"] = st.session_state.get("upload_key", 0) + 1
    st.rerun()


kb = get_kb()
turns = st.session_state.setdefault("turns", [])

with st.sidebar:
    st.header("Conditions Générales")
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    docs = kb.documents()
    for d in docs:
        left, right = st.columns([6, 1])
        left.markdown(f"**{d['title']}**  \n{d['n_pages']} pages, {d['n_chunks']} extraits")
        if right.button("", icon=":material/delete:", key=f"del_{d['doc_id']}", help="Retirer de la base"):
            kb.remove_document(d["doc_id"])
            st.rerun()
        if d["alerts"]:
            with st.expander(f"{len(d['alerts'])} consigne(s) cachée(s) retirée(s)"):
                for a in d["alerts"]:
                    st.caption(f"Page {a['page']}")
                    st.text(a["text"])
    if st.button("Indexer les nouveaux PDF du dossier Data", width="stretch"):
        with st.spinner("Indexation..."):
            added = kb.sync_directory("Data")
        st.session_state["flash"] = f"{len(added)} document(s) ajouté(s)."
        st.rerun()

    st.subheader("Ajouter une CG")
    up = st.file_uploader("Fichier PDF", type=["pdf"], key=f"up_{st.session_state.get('upload_key', 0)}")
    new_product = st.selectbox("Produit", list(PRODUCTS), format_func=PRODUCTS.get)
    new_title = st.text_input("Titre (facultatif)")
    if st.button("Indexer", type="primary", disabled=up is None, width="stretch"):
        index_upload(kb, up, new_product, new_title)

    st.subheader("Réglages")
    product = st.selectbox("Limiter la recherche à", list(PRODUCTS), format_func=PRODUCTS.get, key="scope")
    if st.button("Nouvelle conversation", width="stretch"):
        turns.clear()
        st.rerun()
    st.caption(f"Modèle : {describe()['modele']}")

st.title("Agent Conditions Générales")
st.caption("Réponses sourcées dans les CG, complétées par les Dispositions Particulières (données synthétiques). "
           "Outil d'aide : la décision revient au gestionnaire.")
if not docs:
    st.info("La base est vide : indexez le dossier Data ou ajoutez un PDF depuis la barre latérale.")

question = None
if not turns:
    for ex in EXAMPLES:
        if st.button(ex, key=ex):
            question = ex
for r in turns:
    st.chat_message("user").markdown(r.question)
    with st.chat_message("assistant"):
        render(r)

question = st.chat_input("Votre question") or question
if question:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"), st.spinner("Recherche dans les CG..."):
        result = RAGAgent(kb).ask(question, product=product or None, history=[t for t in turns if not t.error])
    turns.append(result)
    st.rerun()
