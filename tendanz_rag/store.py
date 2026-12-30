"""
Base de connaissances : indexation, stockage persistant, recherche hybride.

Chaque document ajouté (depuis l'application ou la CLI) est immédiatement
interrogeable : les chunks et leurs vecteurs sont ajoutés à l'index en mémoire
puis persistés sur disque.

Recherche = fusion pondérée (RRF) de :
  1. une recherche vectorielle (embeddings multilingues) ;
  2. une recherche lexicale BM25 (robuste aux termes exacts : montants, articles).
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional

import numpy as np

from .chunker import Chunk, split_document
from .ingest import Document, extract_pdf, guess_product, normalize_for_search

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

_EMBEDDER = None
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer
        _EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _EMBEDDER


def embed_texts(texts: List[str]) -> np.ndarray:
    model = get_embedder()
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

# Longueur maximale d'un jeton d'un seul tenant : un mot OCR collé
# (« lescontratsindividuels ») est un jeton unique et ne peut plus être retrouvé
# par une requête normale. Au-delà de cette longueur on le découpe en morceaux.
_MAX_TOKEN = 24


def _tokens(text: str) -> List[str]:
    """Jetons BM25, avec découpe des mots collés par l'OCR.

    Un mot de plus de 24 lettres est découpé en tranches de 4 caractères qui se
    chevauchent : « lescontratsindividuels » donne « lesc, esc o… » — un mot de
    recherche comme « contrat » y est alors présent tel quel, sans réécrire le
    texte extrait.
    """
    out: List[str] = []
    for tok in re.findall(r"[a-z0-9]+", normalize_for_search(text)):
        if len(tok) > _MAX_TOKEN:
            out.extend(tok[i:i + 4] for i in range(0, len(tok) - 3))
        else:
            out.append(tok)
    return out


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_len: List[int] = []
        self.avgdl = 0.0
        self.df: Dict[str, int] = {}
        self.tf: List[Dict[str, int]] = []
        self.n = 0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return _tokens(text)

    def add(self, text: str):
        toks = self.tokenize(text)
        tf: Dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        self.tf.append(tf)
        self.doc_len.append(len(toks))
        self.n += 1
        for t in tf:
            self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(self.doc_len) / max(1, self.n)

    def scores(self, query: str) -> np.ndarray:
        q = self.tokenize(query)
        out = np.zeros(self.n, dtype=np.float32)
        if not q or self.n == 0:
            return out
        for i in range(self.n):
            s = 0.0
            dl = self.doc_len[i]
            for t in q:
                f = self.tf[i].get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (self.n - self.df.get(t, 0) + 0.5) / (self.df.get(t, 0) + 0.5))
                s += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / max(1, self.avgdl)))
            out[i] = s
        return out


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    score_vector: float
    score_lexical: float
    coverage: float = 0.0


# Mots vides français/anglais : sans filtre, « de / la / le / est » dominent BM25
# et ramènent des passages sans aucun terme métier en commun avec la question.
_STOPWORDS = {
    "au", "aux", "avec", "ce", "ces", "cet", "cette", "dans", "de", "des", "du", "elle", "en",
    "est", "et", "eux", "il", "ils", "je", "la", "le", "les", "leur", "leurs", "lui", "ma",
    "mais", "me", "mes", "moi", "mon", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas",
    "pour", "qu", "que", "qui", "sa", "se", "ses", "son", "sur", "ta", "te", "tes", "toi",
    "ton", "tu", "un", "une", "vos", "votre", "vous", "y", "a", "ai", "as", "sont", "ete",
    "etre", "avoir", "quel", "quelle", "quels", "quelles", "comment", "combien", "pourquoi",
    "the", "of", "and", "or", "in", "on", "is", "are", "to", "for", "with", "a", "an",
}


def content_terms(text: str) -> set:
    """Termes porteurs de sens (hors mots vides et mots très courts), singularisés.

    « glace » / « glaces », « vitre » / « vitres » : le pluriel des CG ne doit pas
    faire échouer le rapprochement avec la question.
    """
    out = set()
    for t in BM25.tokenize(text):
        if t in _STOPWORDS or len(t) <= 2:
            continue
        if len(t) > 3 and t.endswith(("s", "x")) and not t.endswith(("ss", "is")):
            t = t[:-1]
        out.add(t)
    return out


class KnowledgeBase:
    """Index en mémoire + persistance (fichiers .npz + JSON + SQLite)."""

    def __init__(self, data_dir: str = "storage"):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.db_path = os.path.join(self.data_dir, "kb.sqlite")
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS documents (
                   doc_id TEXT PRIMARY KEY,
                   title TEXT, product TEXT, reference TEXT,
                   n_pages INTEGER, n_chunks INTEGER,
                   added_at REAL, path TEXT, sha256 TEXT
               )"""
        )
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS chunks (
                   chunk_id TEXT PRIMARY KEY,
                   doc_id TEXT, doc_title TEXT, product TEXT,
                   page_start INTEGER, page_end INTEGER,
                   section TEXT, kind TEXT, text TEXT, embedding BLOB
               )"""
        )
        self._conn.commit()
        self._bm25 = BM25()
        self._chunks: List[Chunk] = []
        self._vectors: Optional[np.ndarray] = None
        self._load()

    # ---------------- persistance ----------------
    def _load(self):
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, doc_title, product, page_start, page_end, section, kind, text, embedding "
            "FROM chunks ORDER BY chunk_id"
        ).fetchall()
        vecs = []
        for r in rows:
            c = Chunk(chunk_id=r[0], doc_id=r[1], doc_title=r[2], product=r[3],
                      page_start=r[4], page_end=r[5], section=r[6], kind=r[7], text=r[8])
            self._chunks.append(c)
            self._bm25.add(c.text)
            vecs.append(np.frombuffer(r[9], dtype=np.float32))
        if vecs:
            self._vectors = np.vstack(vecs)
        else:
            self._vectors = None

    # ---------------- ajout ----------------
    def add_document(self, doc: Document, doc_id: str, title: Optional[str] = None,
                     product: Optional[str] = None, path: Optional[str] = None,
                     tables: Optional[List[dict]] = None) -> dict:
        """Indexe un document déjà extrait. Retourne un résumé.

        tables : blocs tabulaires (franchises, plafonds) rattachés à leur page,
        ajoutés au texte de la page avant découpage pour que la structure survive.
        """
        import hashlib

        title = title or doc.title or doc_id
        product = (product or doc.meta.get("product_guess") or guess_product(doc.full_text)).upper()
        pages = [{"page_no": p.page_no, "text": p.text} for p in doc.pages]
        for t in tables or []:
            for pg in pages:
                if pg["page_no"] == t["page"]:
                    pg["text"] = pg["text"] + "\n\n" + t["text"]
                    break
        chunks = split_document(doc_id=doc_id, doc_title=title, product=product, pages=pages)
        if not chunks:
            return {"doc_id": doc_id, "chunks": 0, "warning": "aucun contenu exploitable"}

        texts = [self._embed_input(c) for c in chunks]
        vecs = embed_texts(texts)

        for c, v in zip(chunks, vecs):
            self._conn.execute(
                "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                (c.chunk_id, c.doc_id, c.doc_title, c.product, c.page_start, c.page_end,
                 c.section, c.kind, c.text, v.astype(np.float32).tobytes()),
            )
        sha = hashlib.sha256(doc.full_text.encode("utf-8")).hexdigest()[:16]
        self._conn.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?)",
            (doc_id, title, product, doc.reference, doc.n_pages, len(chunks), time.time(), path or doc.path, sha),
        )
        self._conn.commit()

        self._chunks.extend(chunks)
        for c in chunks:
            self._bm25.add(c.text)
        self._vectors = vecs if self._vectors is None else np.vstack([self._vectors, vecs])
        return {
            "doc_id": doc_id, "title": title, "product": product, "reference": doc.reference,
            "pages": doc.n_pages, "chunks": len(chunks), "ocr_pages": doc.meta.get("ocr_pages", 0),
            "sha256": sha,
        }

    def add_pdf(self, path: str, doc_id: Optional[str] = None, title: Optional[str] = None,
                product: Optional[str] = None, extract_tables_flag: bool = True) -> dict:
        doc = extract_pdf(path)
        tables = []
        if extract_tables_flag:
            from .tables import extract_tables
            hint = {p.page_no: p.text for p in doc.pages}
            tables = extract_tables(path, page_hint=hint)
        if not doc_id:
            doc_id = re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(path))[0].lower()).strip("-")
        return self.add_document(doc, doc_id=doc_id, title=title, product=product, path=path,
                                 tables=tables)

    def add_text(self, text: str, doc_id: str, title: str, product: str = "GENERIQUE") -> dict:
        from .ingest import Page

        pages = [Page(page_no=1, text=text, method="manual")]
        doc = Document(path="<manuel>", pages=pages, title=title, doc_type="CG", reference="")
        doc.meta["product_guess"] = product
        return self.add_document(doc, doc_id=doc_id, title=title, product=product, path="<manuel>")

    def _embed_input(self, c: Chunk) -> str:
        head = f"{c.doc_title} | {c.product} | {c.section}"
        return f"{head}\n{c.text}"[:4000]

    # ---------------- suppression (rollback d'un ajout) ----------------
    def remove_document(self, doc_id: str):
        rows = self._conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,)).fetchall()
        ids = {r[0] for r in rows}
        self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
        self._conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        self._conn.commit()
        keep = [i for i, c in enumerate(self._chunks) if c.chunk_id not in ids]
        self._chunks = [self._chunks[i] for i in keep]
        if self._vectors is not None:
            self._vectors = self._vectors[keep] if keep else None
        # reconstruction BM25
        self._bm25 = BM25()
        for c in self._chunks:
            self._bm25.add(c.text)

    # ---------------- lecture ----------------
    def documents(self) -> List[dict]:
        rows = self._conn.execute(
            "SELECT doc_id, title, product, reference, n_pages, n_chunks, added_at FROM documents ORDER BY added_at"
        ).fetchall()
        return [
            {"doc_id": r[0], "title": r[1], "product": r[2], "reference": r[3],
             "n_pages": r[4], "n_chunks": r[5], "added_at": r[6]}
            for r in rows
        ]

    @property
    def n_chunks(self) -> int:
        return len(self._chunks)

    # ---------------- recherche ----------------
    def search(self, query: str, k: int = 6, product: Optional[str] = None,
               alpha: float = 0.65) -> List[SearchHit]:
        """Recherche hybride. alpha = poids de la similarité vectorielle."""
        if not self._chunks:
            return []
        qv = embed_texts([query])[0]
        vec_scores = (self._vectors @ qv).astype(np.float32)
        lex_scores = self._bm25.scores(query)

        # normalisation min-max (les deux scores sont sur des échelles différentes)
        def norm(a: np.ndarray) -> np.ndarray:
            if a.size == 0:
                return a
            lo, hi = float(a.min()), float(a.max())
            if hi - lo < 1e-9:
                return np.zeros_like(a)
            return (a - lo) / (hi - lo)

        # Le cosinus des vecteurs est compressé sur [0,45 ; 0,70] : sans étalement,
        # tous les extraits paraissent équivalents et la part sémantique ne trie rien.
        vn = norm(np.maximum(vec_scores, 0.0))
        ln = norm(lex_scores)
        combined = alpha * vn + (1 - alpha) * ln

        # Couverture lexicale : part des termes porteurs de sens de la question
        # réellement présents dans l'extrait (0 → 1).
        q_terms = content_terms(query)
        cover = np.zeros(len(self._chunks), dtype=np.float32)
        if q_terms:
            for i, c in enumerate(self._chunks):
                cover[i] = len(q_terms & content_terms(c.text)) / len(q_terms)
            # Texte collé par l'OCR : « lescontratsindividuels » ne donne aucun jeton
            # « contrat ». On recompte les termes de la question présents comme
            # sous-chaîne du texte débarrassé de ses espaces.
            for i, c in enumerate(self._chunks):
                if cover[i] >= 1.0:
                    continue
                flat = re.sub(r"[^a-z0-9]+", "", normalize_for_search(c.text))
                if len(flat) < len(c.text) * 0.85:      # texte normal : rien à rattraper
                    continue
                found = sum(1 for t in q_terms if t in flat)
                cover[i] = max(cover[i], found / len(q_terms))

        # Reclassement : un extrait qui ne reprend aucun terme métier de la question
        # est relégué derrière ceux qui la recouvrent (les vecteurs seuls ramènent
        # sinon des passages hors sujet au score proche). La couverture pèse plus
        # que le vecteur : dans des CG, la présence des termes de la garantie
        # (« bris des glaces ») prime sur la proximité sémantique du paragraphe.
        rerank = 0.55 * vn + 0.20 * ln + 0.55 * cover
        rerank[cover == 0] -= 0.35

        order = np.argsort(-rerank)
        hits: List[SearchHit] = []
        for i in order:
            c = self._chunks[int(i)]
            if product and c.product != product:
                continue
            hits.append(SearchHit(chunk=c, score=float(rerank[i]),
                                  score_vector=float(vec_scores[int(i)]),
                                  score_lexical=float(lex_scores[int(i)]),
                                  coverage=float(cover[i])))
            if len(hits) >= k:
                break
        return hits

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        for c in self._chunks:
            if c.chunk_id == chunk_id:
                return c
        return None

    def stats(self) -> dict:
        by_product: Dict[str, int] = {}
        for c in self._chunks:
            by_product[c.product] = by_product.get(c.product, 0) + 1
        return {"documents": len(self.documents()), "chunks": self.n_chunks, "by_product": by_product}
