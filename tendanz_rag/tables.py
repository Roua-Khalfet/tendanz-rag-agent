"""
Récupération des tableaux (franchises, plafonds, niveaux de garantie)
qui, une fois le texte linéarisé, perdent leur structure en colonnes.

Chaque tableau est converti en lignes « en-tête : valeur » pour rester lisible
par le LLM et exploitable par la recherche.
"""
from __future__ import annotations

import re
from typing import List


def _clean(cell) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", str(cell)).strip()


def _table_to_rows(rows: List[List[str]]) -> List[str]:
    """Transforme une matrice de cellules en lignes textuelles 'libellé : valeur'."""
    out: List[str] = []
    header: List[str] = []
    for r in rows:
        cells = [_clean(c) for c in r]
        if not any(cells):
            continue
        if not header:
            header = cells
            out.append(" | ".join(c for c in cells if c))
            continue
        label_parts = [c for c in cells[:2] if c]
        values = cells[2:]
        pairs = []
        for h, v in zip(header[2:], values):
            if v:
                pairs.append(f"{h} : {v}" if h else v)
        line = " — ".join(label_parts)
        if pairs:
            line += " → " + " ; ".join(pairs)
        out.append(line.strip())
    return out


_TABLE_HINTS = re.compile(
    r"franchise|montant maximum|tableau des garanties|plafond|indemnisation|"
    r"garantie\s*\|?\s*montant|%|€",
    re.I,
)


def extract_tables(pdf_path: str, max_pages: int = 200, page_hint: dict | None = None) -> List[dict]:
    """Retourne [{'page': n, 'text': '...'}]. Ne lève jamais d'exception.

    La détection de tableaux est coûteuse sur les gros PDF : on ne la lance que
    sur les pages qui contiennent des indices (franchises, montants, %).
    page_hint : {page_no: texte} optionnel pour filtrer sans relire le PDF.
    """
    try:
        import pymupdf
    except Exception:
        return []
    out: List[dict] = []
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return []
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        txt = (page_hint or {}).get(i + 1) or page.get_text("text")[:4000]
        if not _TABLE_HINTS.search(txt):
            continue
        try:
            tabs = page.find_tables()
        except Exception:
            continue
        for t in tabs.tables:
            try:
                rows = t.extract()
            except Exception:
                continue
            if not rows or len(rows) < 2:
                continue
            lines = _table_to_rows(rows)
            if len(lines) >= 2:
                out.append({"page": i + 1, "text": "TABLEAU\n" + "\n".join(lines)})
    return out
