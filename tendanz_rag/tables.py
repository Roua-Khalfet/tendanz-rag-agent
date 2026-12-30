"""Extrait les tableaux (franchises, plafonds, délais, niveaux de garantie).

Chaque ligne doit se comprendre seule, par exemple « Consultation : AS 1 = 100% ; AS 2 = 125% ».
Si une partie du tableau est mal lue, on y renonce et son contenu reste dans le texte normal.
"""
from __future__ import annotations

import re
from typing import List, Optional


def _c(cell) -> str:
    s = re.sub(r"[\x00-\x08\x0b-\x1f\u00ad]", "", str(cell or ""))
    return re.sub(r"\s+", " ", s).strip()


def _grid_rows(page, tab, header: List[str]) -> List[str]:
    """Lit un tableau à niveaux (AS 1 à AS 6) d'après la position des mots.

    PyMuPDF fusionne les lignes sans bordure, mais l'abscisse d'une valeur suffit à savoir
    à quel niveau elle appartient.
    """
    cells = [c for c in tab.rows[0].cells]
    cols = [(cells[i][0], cells[i][2], h) for i, h in enumerate(header) if i and h and cells[i]]
    first_x = min(c[0] for c in cols)
    words = sorted(page.get_text("words", clip=tab.bbox), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: List[list] = []
    for w in words:
        cy = (w[1] + w[3]) / 2
        if rows and abs(cy - rows[-1][0]) < 4:
            rows[-1][1].append(w)
        else:
            rows.append([cy, [w]])
    out: List[str] = []
    for _, ws in rows[1:]:
        ws.sort(key=lambda w: w[0])
        label = " ".join(w[4] for w in ws if (w[0] + w[2]) / 2 < first_x)
        vals = {}
        for w in ws:
            cx = (w[0] + w[2]) / 2
            for x0, x1, name in cols:
                if x0 <= cx < x1:
                    vals[name] = (vals.get(name, "") + " " + w[4]).strip()
        if vals:
            txt = " ; ".join(f"{k} = {v}" for k, v in vals.items())
            out.append(f"{_c(label)} : {txt}" if label else f"(suite) {txt}")
        elif label:
            out.append(_c(label))
    return out


def _labelled_rows(raw: List[list]) -> Optional[List[str]]:
    """Tableau de trois colonnes ou plus : chaque valeur est écrite avec le titre de sa colonne.

    Une case vide a un sens (prestation non incluse, par exemple), il faut donc la garder.
    PyMuPDF la distingue d'une case fusionnée : "" pour la première, None pour la seconde.
    """
    if len(raw[0]) < 3:
        return None
    # La première ligne peut être un simple titre qui couvre tout le tableau
    start = next((i for i, r in enumerate(raw[:2]) if sum(bool(_c(c)) for c in r[1:]) >= 2), None)
    if start is None or start + 1 >= len(raw):
        return None
    header = [_c(c) for c in raw[start]]
    body = [[_c(c) for c in r] for r in raw[start + 1:] if None not in r[1:] and any(map(_c, r))]
    # Inutile d'alourdir un tableau qui se lit déjà bien
    if not all(header[1:]) or all(all(r[1:]) and len(set(r)) == len(r) for r in body):
        return None
    out = [" | ".join(filter(None, map(_c, r))) for r in raw[:start + 1]]
    for r in raw[start + 1:]:
        filled = [_c(c) for c in r if _c(c)]
        if not filled:
            continue
        if None in r[1:]:               # valeur commune à plusieurs colonnes
            out.append(" | ".join(filled))
            continue
        cells = [f"{h} = {_c(c) or '(case vide)'}" for h, c in zip(header, r) if h]
        out.append((f"{_c(r[0])} : " if not header[0] and _c(r[0]) else "") + " ; ".join(cells))
    return out


def extract_page_tables(page) -> List[dict]:
    """Tableaux de la page, avec leur zone et leurs lignes (la première est l'en-tête)."""
    import pymupdf

    out: List[dict] = []
    # Pas de traits sur la page, donc pas de tableau : on évite une détection lente
    strokes = sum(it[0] in ("l", "re") for d in page.get_drawings() for it in d["items"])
    if strokes < 20:
        return out
    # L'analyse de mise en page de PyMuPDF ajoute environ 1 s par page et trouve les mêmes
    # tableaux dans nos CG : on la coupe le temps de l'appel.
    layout = getattr(pymupdf, "_get_layout", None)
    try:
        if layout is not None:
            pymupdf._get_layout = None
        tabs = page.find_tables().tables
    except Exception:
        return out
    finally:
        if layout is not None:
            pymupdf._get_layout = layout
    for t in tabs:
        raw = t.extract()
        data = [[_c(c) for c in r] for r in raw]
        data = [r for r in data if any(r)]
        if len(data) < 2 or t.col_count < 2:
            continue
        header = data[0]
        levels, plain = [h for h in header[1:] if h], None
        if len(levels) >= 4 and all(len(h) <= 12 for h in levels):
            rows = ["Niveaux : " + " | ".join(levels) + (f" — {header[0]}" if header[0] else "")]
            rows += _grid_rows(page, t, header)
        else:
            plain = [" | ".join(dict.fromkeys(c for c in r if c)) for r in data]
            rows = _labelled_rows(raw) or plain
        inside = len(re.sub(r"\W", "", page.get_text("text", clip=t.bbox)))
        read = [c for r in data for c in r] if plain else rows      # sans compter les titres répétés
        got = len(re.sub(r"\W", "", " ".join(read)))
        if inside < 60 or got < 0.85 * inside:
            continue
        out.append({"bbox": pymupdf.Rect(t.bbox), "rows": rows})
    return out
