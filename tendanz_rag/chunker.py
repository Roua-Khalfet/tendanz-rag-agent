"""
Découpage des CG en chunks « métier » (articles, sections numérotées, glossaire).

Principe : on coupe d'abord sur la structure du document (titres d'articles,
sections numérotées), puis on recoupe les blocs trop longs avec chevauchement.
Chaque chunk conserve ses métadonnées : document, page, section, type.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# Titres structurants rencontrés dans les CG d'assurance
_HEADING_PATTERNS = [
    # "Article 9 - Résiliation du contrat" / "ARTICLE 11 EXCLUSIONS"
    re.compile(r"^(?:Article|ARTICLE|Art\.)\s+\d+\s*(?:[-–—:]|\s)\s*(.{3,120})$"),
    # "9.1. Cas et conditions de résiliation" / "5.2 - Résiliation par l'assuré"
    re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\s*[-–—.]?\s*(.{3,120})$"),
    # "> 3. Bris des glaces (risque D)" / "> Ce que nous garantissons"
    re.compile(r"^>\s*(.{3,120})$"),
    # "Titre II - Exposé des garanties"
    re.compile(r"^(?:Titre|TITRE|Chapitre|CHAPITRE|Section|SECTION)\s+[IVXLC\d]+\s*[-–—:]\s*(.{3,120})$"),
    # "2.11 Bris des glaces"
    re.compile(r"^(\d{1,2}\.\d{1,2})\s+(.{3,120})$"),
    # Glossaire : terme en majuscules sur sa ligne
    re.compile(r"^([A-ZÀ-ÖØ-Þ][A-ZÀ-ÖØ-Þ\s’'\-]{3,60})$"),
]

_NOISE = re.compile(r"^[\s\.\-–—_•·|]+$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    product: str
    page_start: int
    page_end: int
    section: str
    kind: str                      # "article" | "glossaire" | "tableau" | "texte"
    text: str
    meta: dict = field(default_factory=dict)

    @property
    def n_chars(self) -> int:
        return len(self.text)


def _looks_like_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 130:
        return False
    if _NOISE.match(s):
        return False
    if s.endswith(".") and not re.match(r"^\d", s):
        return False
    for pat in _HEADING_PATTERNS:
        if pat.match(s):
            return True
    return False


def _heading_label(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip())[:140]


def _is_toc_page(text: str) -> bool:
    """Les pages de sommaire (suite de points + numéro) ne doivent pas être indexées."""
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 5:
        return False
    dotted = sum(1 for l in lines if re.search(r"\.{5,}", l))
    return dotted >= max(4, int(0.4 * len(lines)))


def split_document(
    doc_id: str,
    doc_title: str,
    product: str,
    pages: List[dict],
    max_chars: int = 1600,
    min_chars: int = 220,
    overlap: int = 180,
) -> List[Chunk]:
    """pages: [{'page_no': int, 'text': str}, ...] -> liste de chunks."""
    # 1) Concaténation en conservant la page de chaque ligne
    lines: List[tuple] = []  # (page_no, line)
    for p in pages:
        text = p["text"]
        if _is_toc_page(text):
            continue
        for line in text.splitlines():
            lines.append((p["page_no"], line))

    # 2) Découpage sur les titres
    blocks: List[dict] = []
    cur = {"section": "", "page": None, "lines": []}
    for page_no, line in lines:
        if _looks_like_heading(line):
            if cur["lines"]:
                blocks.append(cur)
            cur = {"section": _heading_label(line), "page": page_no, "lines": [line]}
        else:
            if cur["page"] is None:
                cur["page"] = page_no
            cur["lines"].append(line)
    if cur["lines"]:
        blocks.append(cur)

    # 3) Recoupe les blocs trop longs + fusionne les blocs trop courts
    chunks: List[Chunk] = []
    buf_text = ""
    buf_section = ""
    buf_page_start = None
    buf_page_end = None

    def flush():
        nonlocal buf_text, buf_section, buf_page_start, buf_page_end
        txt = buf_text.strip()
        if len(txt) >= min_chars:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}:{len(chunks):04d}",
                    doc_id=doc_id,
                    doc_title=doc_title,
                    product=product,
                    page_start=buf_page_start or 1,
                    page_end=buf_page_end or buf_page_start or 1,
                    section=buf_section,
                    kind="article" if buf_section else "texte",
                    text=txt,
                )
            )
        buf_text = ""
        buf_section = ""
        buf_page_start = None
        buf_page_end = None

    for b in blocks:
        text = "\n".join(b["lines"]).strip()
        if not text:
            continue
        if len(text) <= max_chars:
            # petite section : on l'agrège au tampon courant
            if buf_text and len(buf_text) + len(text) > max_chars:
                flush()
            if not buf_text:
                buf_section = b["section"]
                buf_page_start = b["page"]
            buf_text += ("\n\n" if buf_text else "") + text
            buf_page_end = b["page"]
            if len(buf_text) >= max_chars:
                flush()
        else:
            flush()
            # découpe en fenêtres avec chevauchement
            start = 0
            while start < len(text):
                end = min(len(text), start + max_chars)
                if end < len(text):
                    cut = text.rfind("\n", start, end)
                    if cut > start + max_chars // 2:
                        end = cut
                piece = text[start:end].strip()
                if len(piece) >= min_chars:
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc_id}:{len(chunks):04d}",
                            doc_id=doc_id,
                            doc_title=doc_title,
                            product=product,
                            page_start=b["page"],
                            page_end=b["page"],
                            section=b["section"],
                            kind="article",
                            text=piece,
                        )
                    )
                if end >= len(text):
                    break
                start = max(end - overlap, start + 1)
    flush()
    return chunks
