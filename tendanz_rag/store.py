"""
Base de connaissances : index persistant (SQLite) et recherche hybride.

Un document ajouté est interrogeable à la question suivante, sans redémarrage. Si un
autre processus modifie `kb.sqlite` (CLI pendant que l'interface tourne), l'index en
mémoire est relu avant la recherche.

Deux étages :
  1. présélection = 0,55 vecteurs + 0,25 BM25 + 0,20 couverture des termes de la question
     (reformulations / termes exacts et sigles / extrait qui parle de TOUTE la question) ;
  2. reclassement par un cross-encoder multilingue, qui lit question et extrait ensemble.
Le gain du second étage se mesure avec `python tests/eval_retrieval.py --compare`.
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from .chunker import Chunk, split_document
from .ingest import Document, Page, extract_pdf, normalize

# e5-small : 512 jetons par extrait. MiniLM multilingue, essayé d'abord, coupe à
# 128 jetons : la fin des extraits (souvent la franchise) n'était pas vectorisée.
EMBED_MODEL = "intfloat/multilingual-e5-small"
SCHEMA_VERSION = 2
W_VECTOR, W_BM25, W_COVER = 0.55, 0.25, 0.20
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
W_RERANK, POOL = 0.5, 16

_EMBEDDER = None
_EMBED_LOCK = threading.Lock()


def _embed(texts: List[str], prefix: str) -> np.ndarray:
    global _EMBEDDER
    with _EMBED_LOCK:
        if _EMBEDDER is None:
            from sentence_transformers import SentenceTransformer
            _EMBEDDER = SentenceTransformer(EMBED_MODEL, device="cpu")
        vecs = _EMBEDDER.encode([prefix + t for t in texts], normalize_embeddings=True,
                                batch_size=16, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def embed_passages(texts: List[str]) -> np.ndarray:
    return _embed(texts, "passage: ")


def embed_query(text: str) -> np.ndarray:
    return _embed([text], "query: ")[0]


_RERANKER = None


def rerank(query: str, texts: List[str]) -> Optional[np.ndarray]:
    """Scores ramenés à [0, 1], ou None si le modèle est indisponible (hors ligne) : on garde l'étage 1."""
    global _RERANKER
    if _RERANKER is False:
        return None
    with _EMBED_LOCK:
        try:
            if _RERANKER is None:
                from sentence_transformers import CrossEncoder
                _RERANKER = CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)
            s = np.asarray(_RERANKER.predict([(query, t) for t in texts], batch_size=16, show_progress_bar=False))
        except Exception:
            _RERANKER = False
            return None
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else np.zeros(len(texts))


# --------------------------------------------------------------------------- lexical

_STOPWORDS = set("""
au aux avec ce ces cet cette dans de des du elle en est et eux il ils je la le les leur leurs lui ma mais me
mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos
votre vous sont ete etre avoir ont ai as quel quelle quels quelles comment combien pourquoi quand quoi dont si
plus sans sous entre fait faire peut dois doit client contrat contrats assurance
""".split())


def terms(text: str) -> List[str]:
    """Termes porteurs de sens, sans accents et sommairement singularisés."""
    out = []
    for t in re.findall(r"[a-z0-9]+", normalize(text)):
        if len(t) <= 2 and not t.isdigit() or t in _STOPWORDS:
            continue
        if len(t) > 4 and t[-1] in "sx" and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if docs else 1.0
        self.df: Counter = Counter(t for tf in self.tf for t in tf)
        self.k1, self.b = k1, b

    def idf(self, term: str) -> float:
        n, df = len(self.tf), self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: List[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / max(1.0, self.avg))
        for t in set(query):
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=np.float32)
            out += self.idf(t) * f * (self.k1 + 1) / (f + norm)
        return out

    def coverage(self, query: List[str]) -> np.ndarray:
        """Part de la question présente dans l'extrait, pondérée par la rareté des termes."""
        q = {t: self.idf(t) for t in set(query) if self.df.get(t)}
        total = sum(q.values())
        if not total:
            return np.zeros(len(self.tf), dtype=np.float32)
        return np.array([sum(w for t, w in q.items() if t in tf) / total for tf in self.tf], dtype=np.float32)


# --------------------------------------------------------------------------- index

@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    score_vector: float
    score_bm25: float


class KnowledgeBase:
    def __init__(self, data_dir: str = "storage"):
        os.makedirs(data_dir, exist_ok=True)
        self.data_dir = data_dir
        self.db_path = os.path.join(data_dir, "kb.sqlite")
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30.0)
        self._ensure_schema()
        self._load()

    def _ensure_schema(self) -> None:
        # L'index est dérivé des PDF : si son format ou le modèle change, on le reconstruit
        # plutôt que de mélanger des vecteurs incompatibles.
        with self._conn:
            if self._conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                self._conn.execute("DROP TABLE IF EXISTS documents")
                self._conn.execute("DROP TABLE IF EXISTS chunks")
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY, title TEXT, product TEXT, reference TEXT, n_pages INTEGER,
                n_chunks INTEGER, ocr_pages INTEGER, added_at REAL, path TEXT, sha256 TEXT, alerts TEXT)""")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, doc_id TEXT, doc_title TEXT, product TEXT, page_start INTEGER,
                page_end INTEGER, section TEXT, kind TEXT, text TEXT, embedding BLOB)""")

    # ---------------- chargement ----------------
    def _signature(self) -> tuple:
        return (self._conn.execute("PRAGMA data_version").fetchone()[0],
                *self._conn.execute("SELECT COUNT(*), COALESCE(MAX(added_at), 0) FROM documents").fetchone())

    def _load(self) -> None:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
            self._chunks = [Chunk(*r[:9]) for r in rows]
            self._vectors = np.vstack([np.frombuffer(r[9], dtype=np.float32) for r in rows]) if rows else None
            self._bm25 = BM25([terms(f"{c.section} {c.text}") for c in self._chunks])
            self._sig = self._signature()

    def reload_if_changed(self) -> bool:
        with self._lock:
            if self._signature() == self._sig:
                return False
            self._load()
            return True

    # ---------------- ajout / suppression ----------------
    def add_document(self, doc: Document, doc_id: str, title: Optional[str] = None,
                     product: Optional[str] = None) -> dict:
        """Indexe (ou réindexe) un document extrait. Transaction unique : jamais d'index à moitié écrit."""
        title, product = title or doc.title or doc_id, (product or doc.product or "AUTRE").upper()
        chunks = split_document(doc_id, title, product, doc.pages)
        if not chunks:
            raise ValueError("Aucun texte exploitable n'a été trouvé dans ce document.")
        vecs = embed_passages([f"{c.doc_title} — {c.section}\n{c.text}" for c in chunks])
        with self._lock, self._conn:
            replaced = bool(self._conn.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)).fetchone())
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)", [
                (c.chunk_id, c.doc_id, c.doc_title, c.product, c.page_start, c.page_end, c.section, c.kind,
                 c.text, v.tobytes()) for c, v in zip(chunks, vecs)])
            self._conn.execute("INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                doc_id, title, product, doc.reference, len(doc.pages), len(chunks), doc.ocr_pages, time.time(),
                doc.path, doc.sha256, json.dumps(doc.alerts, ensure_ascii=False)))
        self._load()
        return {"doc_id": doc_id, "title": title, "product": product, "chunks": len(chunks),
                "pages": len(doc.pages), "ocr_pages": doc.ocr_pages, "alerts": doc.alerts, "replaced": replaced}

    def add_pdf(self, path: str, doc_id: Optional[str] = None, title: Optional[str] = None,
                product: Optional[str] = None) -> dict:
        doc = extract_pdf(path)
        doc_id = doc_id or slug(path)
        same = self._conn.execute("SELECT doc_id FROM documents WHERE sha256=? AND doc_id<>?",
                                  (doc.sha256, doc_id)).fetchone()
        if same:
            raise ValueError(f"Ce PDF est déjà indexé sous l'identifiant « {same[0]} ».")
        return self.add_document(doc, doc_id, title, product)

    def add_text(self, text: str, doc_id: str, title: str, product: str = "AUTRE") -> dict:
        doc = Document(path="", pages=[Page(1, text)], title=title, product=product)
        return self.add_document(doc, doc_id)

    def sync_directory(self, folder: str = "Data") -> List[dict]:
        """Indexe les PDF du dossier qui ne le sont pas encore."""
        known = {d["doc_id"] for d in self.documents()}
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".pdf")) if os.path.isdir(folder) else []
        return [self.add_pdf(os.path.join(folder, n)) for n in names if slug(n) not in known]

    def remove_document(self, doc_id: str) -> bool:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            n = self._conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,)).rowcount
        self._load()
        return n > 0

    # ---------------- lecture ----------------
    def documents(self) -> List[dict]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM documents ORDER BY product, doc_id")
            cols = [c[0] for c in cur.description]
            docs = [dict(zip(cols, r)) for r in cur.fetchall()]
        for d in docs:
            d["alerts"] = json.loads(d["alerts"] or "[]")
        return docs

    def products(self) -> List[str]:
        self.reload_if_changed()
        return sorted({c.product for c in self._chunks})

    def contains_term(self, word: str) -> bool:
        """Vrai si le mot apparaît quelque part dans les CG indexées."""
        self.reload_if_changed()
        return all(self._bm25.df.get(t) for t in terms(word))

    def terms_missing_from(self, question: str, products: Iterable[str]) -> List[str]:
        """Mots de la question connus d'autres CG mais absents de celles visées.

        Exiger qu'ils existent ailleurs écarte les tournures de l'utilisateur (« touchera-t-il »).
        """
        scope = {p.upper() for p in products}
        present = {t for c, tf in zip(self._chunks, self._bm25.tf) if c.product in scope for t in tf}
        return [w for w in dict.fromkeys(re.findall(r"[^\W\d_]{6,}", question))
                if (t := terms(w)) and t[0] not in present and self._bm25.df.get(t[0])] if scope else []

    # ---------------- recherche ----------------
    def search(self, query: str, k: int = 6, products: Optional[Iterable[str]] = None,
               use_reranker: bool = True) -> List[SearchHit]:
        """Les k meilleurs extraits.

        Plusieurs produits possibles (question générale) : on réserve les places à parts égales.
        « Quel est le préavis ? » a une réponse différente par contrat ; un simple top-k
        ne montrait que le contrat auto.
        """
        with self._lock:
            self.reload_if_changed()
            if self._vectors is None:
                return []
            chunks, vectors, bm25 = self._chunks, self._vectors, self._bm25
        allowed = {p.upper() for p in products or []}
        idx = [i for i, c in enumerate(chunks) if not allowed or c.product in allowed]
        if not idx:
            return []
        q = terms(query)
        cos, lex, cover = vectors @ embed_query(query), bm25.scores(q), bm25.coverage(q)

        def norm(a: np.ndarray) -> np.ndarray:      # étalé sur les seuls extraits candidats
            lo, hi = float(a[idx].min()), float(a[idx].max())
            return (a - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(a)

        score = W_VECTOR * norm(cos) + W_BM25 * norm(lex) + W_COVER * cover
        order = sorted(idx, key=lambda i: -score[i])
        present = sorted({chunks[i].product for i in idx})
        by_product = {p: [i for i in order if chunks[i].product == p] for p in present}

        pool = [i for p in present for i in by_product[p][:max(POOL // len(present), 4)]]
        extra = rerank(query, [f"{chunks[i].section}\n{chunks[i].text}" for i in pool]) if use_reranker else None
        if extra is not None:
            for i, x in zip(pool, extra):
                score[i] += W_RERANK * float(x)
            order = sorted(pool, key=lambda i: -score[i])
        if len(present) > 1:
            k = max(k, len(present))
            per = k // len(present)
            first = [i for p in present for i in [j for j in order if chunks[j].product == p][:per]]
            order = sorted(first, key=lambda i: -score[i]) + [i for i in order if i not in first]
        return [SearchHit(chunks[i], float(score[i]), float(cos[i]), float(lex[i])) for i in order[:k]]

    def stats(self) -> dict:
        self.reload_if_changed()
        return {"documents": len(self.documents()), "chunks": len(self._chunks),
                "by_product": dict(Counter(c.product for c in self._chunks))}

    def close(self) -> None:
        self._conn.close()


def slug(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^a-z0-9]+", "-", normalize(stem)).strip("-") or "document"
