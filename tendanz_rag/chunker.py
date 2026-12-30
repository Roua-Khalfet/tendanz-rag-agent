"""Découpe les CG en suivant leurs titres.

Chaque extrait garde le chemin de ses titres, par exemple « 2.11 Bris des glaces > Ce qui
est exclu ». Une exclusion sortie de son contexte ne dit plus de quelle garantie elle parle.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

_UP = "A-ZÀ-ÖØ-Þ"

# (niveau, motif). Un titre ferme ceux de même niveau et ceux qui sont en dessous.
_HEADINGS: List[Tuple[int, re.Pattern]] = [
    (0, re.compile(r"^(?:Titre|TITRE|Chapitre|CHAPITRE)\s+[IVXLC\d]+\b.{3,}$")),
    (2, re.compile(r"^(?:Article|ARTICLE)\s+\d+\.\d+\b.{3,}$")),
    (1, re.compile(r"^(?:Article|ARTICLE)\s+\d+\b.{3,}$")),
    (1, re.compile(rf"^\d{{1,2}}\s*[-–]\s*[{_UP}]{{3,}}.*$")),               # 5 - RÉSILIATION DU CONTRAT
    (1, re.compile(rf"^\d{{1,2}}\.\s+[{_UP}].{{8,}}\?$")),                    # 6. Que devez-vous faire … ?
    (2, re.compile(rf"^\d{{1,2}}\.\d{{1,2}}\s*[-–.]?\s*[{_UP}].{{2,}}$")),    # 2.11 Bris des glaces
    (3, re.compile(rf"^[a-z]\)\s+[{_UP}].{{4,70}}$")),                          # a) Résiliation par l'Adhérent
    (3, re.compile(r"^>\s*\S.{2,}$")),                                        # > Ce qui est exclu
    (4, re.compile(rf"^[{_UP}][{_UP}\s’'()\-]{{4,60}}$")),                    # GLOSSAIRE : TERME
]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    product: str
    page_start: int
    page_end: int
    section: str
    kind: str            # "texte" | "tableau"
    text: str


def heading_level(line: str) -> Optional[int]:
    s = line.strip()
    if not 3 < len(s) <= 130 or (s.endswith((".", ";", ",")) and not s.isupper()):
        return None
    for level, pat in _HEADINGS:
        if pat.match(s):
            return level
    return None


def _is_toc(text: str) -> bool:
    lines = [l for l in text.splitlines() if l.strip()]
    dotted = sum(bool(re.search(r"\.{5,}|(?:\. ){5,}", l)) for l in lines)
    return len(lines) >= 5 and dotted >= 0.35 * len(lines)


def _title_key(title: str) -> str:
    """Le sommaire écrit « 9. Tableau des franchises » et la page « 9. Le tableau des franchises »."""
    return re.sub(r"^(\d+\.)\s+(?:l[ea]s?\s+|l['’]\s*)?", r"\1 ", re.sub(r"\s+", " ", title).strip().lower())


def _toc_titles(pages: List) -> set:
    """Titres de chapitre relevés dans le sommaire.

    « 9. Le tableau des franchises » ressemble trop à un élément de liste numérotée pour être
    reconnu à sa seule forme.
    """
    return {_title_key(m.group(1))
            for p in pages if _is_toc(p.text)
            for m in re.finditer(r"^(\d{1,2}\.\s+\S.{3,90}?)\s*(?:\.{5,}|(?:\. ){5,})", p.text, re.M)}


def split_document(doc_id: str, doc_title: str, product: str, pages: List,
                   max_chars: int = 1400, overlap_lines: int = 2) -> List[Chunk]:
    chunks: List[Chunk] = []

    def emit(lines: List[Tuple[int, str]], section: str, kind: str = "texte"):
        text = "\n".join(l for _, l in lines).strip()
        if len(re.sub(r"\W", "", text)) < 25:
            return
        chunks.append(Chunk(f"{doc_id}:{len(chunks):04d}", doc_id, doc_title, product,
                            lines[0][0], lines[-1][0], section, kind, text))

    # D'abord, un bloc par titre : (niveau, chemin des titres, lignes)
    stack: List[Tuple[int, str]] = []
    blocks: List[Tuple[int, str, List[Tuple[int, str]]]] = []
    tables: List[Tuple[str, int, List[str]]] = []
    current: List[Tuple[int, str]] = []
    level = 9

    def path() -> str:
        return " > ".join(t for _, t in stack)[:220]

    chapters = _toc_titles(pages)
    for p in pages:
        if not _is_toc(p.text):
            for line in p.text.splitlines():
                if not line.strip():
                    continue
                lv = 1 if _title_key(line) in chapters else heading_level(line)
                if lv is not None:
                    if current:
                        blocks.append((level, path(), current))
                    stack = [s for s in stack if s[0] < lv]
                    # si le titre du chapitre 10 n'a pas été reconnu, 10.1 ne doit pas tomber dans le 8
                    num = re.match(r"(\d+)\.\d", line.strip())
                    if num and lv == 2:
                        stack = [s for s in stack if not re.match(r"\d", s[1]) or re.match(rf"{num[1]}\b", s[1])]
                    stack += [(lv, re.sub(r"^>\s*", "", line.strip()))]
                    current, level = [(p.page_no, line)], lv
                else:
                    current.append((p.page_no, line))
        for t in p.tables:
            tables.append((path(), p.page_no, t))
    if current:
        blocks.append((level, path(), current))

    # Puis on regroupe les petits blocs voisins et on recoupe les longs
    buf: List[Tuple[int, str]] = []
    buf_section = ""
    size = lambda ls: sum(len(l) + 1 for _, l in ls)
    for lv, section, lines in blocks:
        # sans mélanger deux garanties ou deux articles
        if buf and (size(buf) + size(lines) > max_chars or (lv <= 2 and size(buf) > 200)):
            emit(buf, buf_section)
            buf = []
        if size(lines) <= max_chars:
            if not buf or lv <= 2:      # sinon un court reste imposerait son titre à la suite
                buf_section = section
            buf += lines
            continue
        win: List[Tuple[int, str]] = []
        for ln in lines:
            if win and size(win) + len(ln[1]) > max_chars:
                emit(win, section)
                win = win[-overlap_lines:]
            win.append(ln)
        emit(win, section)
    if buf:
        emit(buf, buf_section)

    # Un tableau coupé en deux répète son en-tête
    for section, page_no, rows in tables:
        if not rows:
            continue
        head, part = rows[0], [(page_no, rows[0])]
        for r in rows[1:]:
            if len(part) > 1 and size(part) + len(r) > max_chars:
                emit(part, section, "tableau")
                part = [(page_no, head)]
            part.append((page_no, r))
        emit(part, section, "tableau")
    return chunks
