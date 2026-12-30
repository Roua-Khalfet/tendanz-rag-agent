"""Utiliser l'agent depuis le terminal.

    python cli.py init                      indexe les PDF de Data/ (déjà indexés : ignorés)
    python cli.py add chemin.pdf            ajoute une CG
    python cli.py ask "ma question"         pose une question
    python cli.py chat                      conversation (les questions de suivi gardent le contexte)
    python cli.py docs | alerts | remove <doc_id> | config
"""
from __future__ import annotations

import argparse
import os
import sys

from tendanz_rag.agent import AgentResult, RAGAgent
from tendanz_rag.config import describe, load_env
from tendanz_rag.store import KnowledgeBase

load_env()
PRODUCTS = ["AUTO", "MRH", "SR", "SNR"]


def _kb() -> KnowledgeBase:
    return KnowledgeBase(os.getenv("TENDANZ_STORAGE") or "storage")


def _show(r: AgentResult) -> None:
    print("\n" + r.answer)
    if r.error:
        print("\nErreur :", r.error)
    if r.cited:
        print("\nSources")
        for s in r.cited:
            print("  " + s.label)
    if r.tool_calls:
        print("\nOutils appelés")
        for c in r.tool_calls:
            print(f"  {c['tool']} {c['arguments']}")
    for w in r.warnings:
        print("\nAttention :", w)
    for n in r.notes:
        print("\nNote :", n)
    print()


def _added(res: dict) -> None:
    ocr = f", {res['ocr_pages']} page(s) lue(s) par OCR" if res["ocr_pages"] else ""
    print(f"{res['title']} ({res['product']}) : {res['chunks']} extraits{ocr}")
    for a in res["alerts"]:
        print(f"  consigne cachée retirée, page {a['page']}")


def cmd_init(a) -> None:
    print("Indexation de", a.folder, "(quelques minutes la première fois)...")
    kb = _kb()
    added = kb.sync_directory(a.folder)
    for r in added:
        _added(r)
    print("Base :", kb.stats() if added else f"rien de nouveau, {kb.stats()}")


def cmd_add(a) -> None:
    _added(_kb().add_pdf(a.path, doc_id=a.doc_id, title=a.title, product=a.product))


def cmd_docs(a) -> None:
    for d in _kb().documents():
        print(f"{d['doc_id']:<14} {d['product']:<6} {d['n_pages']:>3} p. {d['n_chunks']:>4} extraits  {d['title']}")


def cmd_alerts(a) -> None:
    for d in _kb().documents():
        for x in d["alerts"]:
            print(f"{d['doc_id']} p. {x['page']} : passage retiré -> « {x['text']} »")


def cmd_remove(a) -> None:
    print("Document retiré." if _kb().remove_document(a.doc_id) else "Document introuvable.")


def cmd_config(a) -> None:
    for k, v in describe().items():
        print(f"{k:<16} {v}")


def cmd_ask(a) -> None:
    _show(RAGAgent(_kb(), use_mcp=not a.no_mcp).ask(a.question, product=a.product, k=a.k))


def cmd_chat(a) -> None:
    agent, history = RAGAgent(_kb(), use_mcp=not a.no_mcp), []
    print("Posez vos questions (« quit » pour sortir).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if q.lower() in {"quit", "exit", "q"}:
            return
        if q:
            r = agent.ask(q, product=a.product, k=a.k, history=history)
            _show(r)
            if not r.error:
                history.append(r)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Agent RAG sur les Conditions Générales d'assurance")
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(func=fn)
        return s

    s = command("init", cmd_init, "indexer les PDF d'un dossier")
    s.add_argument("--folder", default="Data")
    s = command("add", cmd_add, "ajouter une CG (PDF)")
    s.add_argument("path")
    s.add_argument("--product", help="AUTO, MRH, SR, SNR ou autre ; détecté si absent")
    s.add_argument("--title")
    s.add_argument("--doc-id")
    command("docs", cmd_docs, "lister les documents")
    command("alerts", cmd_alerts, "consignes cachées retirées des documents")
    command("config", cmd_config, "configuration, sans secret")
    command("remove", cmd_remove, "retirer un document").add_argument("doc_id")
    for name, fn, help_ in (("ask", cmd_ask, "poser une question"), ("chat", cmd_chat, "conversation")):
        s = command(name, fn, help_)
        if name == "ask":
            s.add_argument("question")
        s.add_argument("--product", choices=PRODUCTS)
        s.add_argument("-k", type=int, default=6, help="nombre d'extraits")
        s.add_argument("--no-mcp", action="store_true", help="désactiver l'outil métier")
    a = p.parse_args()
    try:
        a.func(a)
    except (ValueError, OSError, RuntimeError) as exc:
        print("Erreur :", exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
