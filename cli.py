"""
CLI de l'agent Tendanz.

Exemples :
    python cli.py init                       # indexe Data/*.pdf
    python cli.py add Data/CG2SR.pdf --product SR --title "CG Santé Responsable"
    python cli.py ask "Le bris de glace est-il couvert ?"
    python cli.py chat                       # boucle interactive
    python cli.py docs                       # liste les documents indexés
"""
from __future__ import annotations

import argparse
import os
import sys

from tendanz_rag.agent import RAGAgent
from tendanz_rag.config import describe, load_env
from tendanz_rag.store import KnowledgeBase

load_env()  # .env -> os.environ

DATA_DIR = os.getenv("TENDANZ_STORAGE", "storage")


def cmd_init(args):
    kb = KnowledgeBase(DATA_DIR)
    folder = args.folder
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".pdf"))
    for f in files:
        res = kb.add_pdf(os.path.join(folder, f))
        print(f"✓ {f} -> {res['chunks']} extraits ({res['product']})")
    print("Base :", kb.stats())


def cmd_add(args):
    kb = KnowledgeBase(DATA_DIR)
    res = kb.add_pdf(args.path, doc_id=args.doc_id, title=args.title, product=args.product,
                     extract_tables_flag=not args.no_tables)
    print(res)


def cmd_config(args):
    for k, v in describe().items():
        print(f"{k:<20} {v}")


def cmd_docs(args):
    kb = KnowledgeBase(DATA_DIR)
    for d in kb.documents():
        print(f"{d['doc_id']:<20} {d['product']:<8} {d['n_chunks']:>4} extraits  {d['title']}")
    print(kb.stats())


def cmd_ask(args):
    kb = KnowledgeBase(DATA_DIR)
    agent = RAGAgent(kb, use_mcp=not args.no_mcp)
    r = agent.ask(args.question, product=args.product, k=args.k)
    print("\n" + (r.answer or f"[erreur] {r.error}"))
    if r.tool_calls:
        print("\n— Outil métier —")
        for tc in r.tool_calls:
            print(f"  {tc['tool']} {tc['arguments']}")
    if r.citations:
        print("\n— Sources —")
        for c in r.citations:
            print(f"  [{c.n}] {c.doc_title} p.{c.page} — {c.section or 'texte'}")
    for w in r.warnings:
        print("⚠", w)


def cmd_chat(args):
    kb = KnowledgeBase(DATA_DIR)
    agent = RAGAgent(kb, use_mcp=not args.no_mcp)
    print("Agent Tendanz prêt. Tapez 'quit' pour quitter.\n")
    while True:
        try:
            q = input("Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if not q:
            continue
        r = agent.ask(q, k=args.k)
        print("\n" + (r.answer or f"[erreur] {r.error}") + "\n")
        for c in r.citations:
            print(f"  [{c.n}] {c.doc_title} p.{c.page}")


def main():
    p = argparse.ArgumentParser(description="Tendanz — agent RAG assurance")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="indexer tous les PDF d'un dossier")
    s.add_argument("--folder", default="Data")
    s.set_defaults(func=cmd_init)

    s = sub.add_parser("add", help="ajouter un PDF")
    s.add_argument("path")
    s.add_argument("--product", default=None)
    s.add_argument("--title", default=None)
    s.add_argument("--doc-id", default=None)
    s.add_argument("--no-tables", action="store_true")
    s.set_defaults(func=cmd_add)

    s = sub.add_parser("docs", help="lister les documents indexés")
    s.set_defaults(func=cmd_docs)

    s = sub.add_parser("config", help="afficher la configuration (sans secret)")
    s.set_defaults(func=cmd_config)

    s = sub.add_parser("ask", help="poser une question")
    s.add_argument("question")
    s.add_argument("--product", default=None)
    s.add_argument("-k", type=int, default=6)
    s.add_argument("--no-mcp", action="store_true")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("chat", help="boucle interactive")
    s.add_argument("-k", type=int, default=6)
    s.add_argument("--no-mcp", action="store_true")
    s.set_defaults(func=cmd_chat)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
