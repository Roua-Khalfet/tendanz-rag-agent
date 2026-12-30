"""
Extraction des tableaux d'une page (franchises, plafonds, délais, niveaux de garantie).

Chaque ligne devient autonome : « libellé : AS 1 = 100% ; AS 2 = 125% » ou
« circonstance | délai ». Un tableau n'est retenu que si presque tout le texte de sa
zone est récupéré ; sinon la zone reste dans le texte courant et rien n'est perdu.
"""
from __future__ import annotations

import re
from typing import List


def _c(cell) -> str:
    s = re.sub(r"[\x00-\x08\x0b-\x1f\u00ad]", "", str(cell or ""))
    return re.sub(r"\s+", " ", s).strip()


def _grid_rows(page, tab, header: List[str]) -> List[str]:
    """Tableau à niveaux (AS 1 … AS 6) : on relit les mots par position.

    Les lignes sans bordure sont fusionnées par le détecteur ; la position x des
    mots, elle, dit toujours à quel niveau appartient une valeur.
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


def extract_page_tables(page) -> List[dict]:
    """[{'bbox': Rect, 'rows': [str, ...]}] — la première ligne est l'en-tête."""
    import pymupdf

    out: List[dict] = []
    # Un tableau de CG est tracé : sans filets ni cadres, inutile de lancer la détection.
    strokes = sum(it[0] in ("l", "re") for d in page.get_drawings() for it in d["items"])
    if strokes < 20:
        return out
    # Le modèle de mise en page optionnel de PyMuPDF coûte ~1 s par page pour des
    # tableaux identiques sur nos CG (vérifié) : on s'en passe le temps de l'appel.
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
        data = [[_c(c) for c in r] for r in t.extract()]
        data = [r for r in data if any(r)]
        if len(data) < 2 or t.col_count < 2:
            continue
        header = data[0]
        levels = [h for h in header[1:] if h]
        if len(levels) >= 4 and all(len(h) <= 12 for h in levels):
            rows = ["Niveaux : " + " | ".join(levels) + (f" — {header[0]}" if header[0] else "")]
            rows += _grid_rows(page, t, header)
        else:
            rows = [" | ".join(dict.fromkeys(c for c in r if c)) for r in data]
        inside = len(re.sub(r"\W", "", page.get_text("text", clip=t.bbox)))
        got = len(re.sub(r"\W", "", " ".join(rows)))
        if inside < 60 or got < 0.85 * inside:
            continue
        out.append({"bbox": pymupdf.Rect(t.bbox), "rows": rows})
    return out
