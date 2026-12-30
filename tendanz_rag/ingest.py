"""Lit un PDF et en sort le texte page par page, dans l'ordre de lecture.

Les pages scannées passent par l'OCR. Les tableaux sont traités à part (voir tables.py) et
retirés du texte pour ne pas être indexés deux fois. Rien n'est propre à un assureur : les
en-têtes et pieds de page, par exemple, sont repérés parce qu'ils se répètent.
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Tuple

import pymupdf

from .guardrails import split_injections
from .tables import extract_page_tables


@dataclass
class Page:
    page_no: int                       # position dans le fichier, pas le numéro imprimé
    text: str
    method: str = "native"             # "native" | "ocr"
    tables: List[List[str]] = field(default_factory=list)   # un tableau est une liste de lignes


@dataclass
class Document:
    path: str
    pages: List[Page] = field(default_factory=list)
    title: str = ""
    reference: str = ""
    product: str = ""
    sha256: str = ""
    alerts: List[dict] = field(default_factory=list)        # phrases adressées aux IA, retirées

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text + "\n" + "\n".join("\n".join(t) for t in p.tables) for p in self.pages)

    @property
    def ocr_pages(self) -> int:
        return sum(p.method == "ocr" for p in self.pages)


# Texte

def normalize(text: str) -> str:
    """Minuscules, sans accents."""
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()


def clean_line(s: str) -> str:
    s = re.sub(r"[\u00a0\u2009\u202f\t]", " ", s)
    s = re.sub(r"[\x00-\x08\x0b-\x1f\u200b\ufeff]", "", s)
    for a, b in (("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi")):
        s = s.replace(a, b)
    s = re.sub(r"\u00ad(?=.)", "", s)              # trait d'union invisible
    return re.sub(r" {2,}", " ", s).strip()


def join_hyphenated(text: str) -> str:
    """Recolle les mots coupés en fin de ligne (« résilia- / tion »)."""
    return re.sub(r"(\w)[-\u00ad]\n([a-zà-ÿ])", r"\1\2", text).replace("\u00ad", "")


def order_lines(items: List[Tuple[float, float, float, float, str]], width: float) -> List[str]:
    """Remet des lignes (x0, y0, x1, y1, texte) dans l'ordre de lecture.

    Sur deux colonnes, l'ordre interne du PDF mélange parfois la gauche et la droite, et une
    exclusion se retrouvait sous la mauvaise garantie. On lit donc la colonne gauche puis la
    droite, en recommençant après chaque ligne qui occupe toute la largeur.
    """
    total = max(1, sum(len(i[4]) for i in items))

    def crossing(x: float) -> int:
        return sum(len(i[4]) for i in items if i[0] < x - 1 and i[2] > x + 1)

    # La séparation n'est pas toujours au centre exact, et un point d'écart suffisait à
    # mélanger les colonnes : on cherche l'endroit que le moins de texte traverse.
    mid = min((width * r / 200 for r in range(70, 131)), key=lambda x: (crossing(x), abs(x - width / 2)), default=0)
    left = sum(len(i[4]) for i in items if i[2] <= mid + 1)
    right = sum(len(i[4]) for i in items if i[0] >= mid - 1)
    cross = crossing(mid)
    two_cols = min(left, right) > 0.15 * total and cross < 0.25 * total

    def rows(group):
        """Recolle les morceaux d'une même ligne (texte justifié, puces)."""
        out: List[list] = []
        for it in sorted(group, key=lambda i: ((i[1] + i[3]) / 2, i[0])):
            cy, h = (it[1] + it[3]) / 2, max(1.0, it[3] - it[1])
            # à la même hauteur et côte à côte, sinon ce sont deux lignes serrées
            if out and abs(cy - out[-1][0]) < 0.45 * h and all(it[0] >= o[2] - 2 or it[2] <= o[0] + 2 for o in out[-1][1]):
                out[-1][1].append(it)
            else:
                out.append([cy, [it]])
        return [" ".join(i[4] for i in sorted(r[1], key=lambda i: i[0])) for r in out]

    if not two_cols:
        return rows(items) if cross > 0.5 * total else [i[4] for i in items]
    out: List[str] = []
    lcol, rcol = [], []
    for it in sorted(items, key=lambda i: i[1]):
        if it[0] < mid - 1 and it[2] > mid + 1:
            out += rows(lcol) + rows(rcol) + [it[4]]
            lcol, rcol = [], []
        elif it[0] >= mid - 1:
            rcol.append(it)
        else:
            lcol.append(it)
    return out + rows(lcol) + rows(rcol)


def _native_lines(page: "pymupdf.Page", skip: List["pymupdf.Rect"]):
    out = []
    for block in page.get_text("dict")["blocks"]:
        for ln in block.get("lines", []):
            txt = clean_line("".join(s["text"] for s in ln["spans"]))
            if not txt or abs(ln["dir"][1]) > 0.5:       # vide, ou écrit à la verticale dans la marge
                continue
            r = pymupdf.Rect(ln["bbox"])
            c = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
            if any(c in b for b in skip):
                continue
            out.append((r.x0, r.y0, r.x1, r.y1, txt))
    return out


# OCR

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as exc:
            raise RuntimeError("PDF scanné : installez l'OCR avec "
                               "« python -m pip install -r requirements.txt ».") from exc
        # Le modèle par défaut collait les mots (« lescontratsindividuels ») et perdait
        # les accents ; le modèle latin les conserve.
        _OCR = RapidOCR(params={
            "Rec.lang_type": LangRec.LATIN, "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE, "Global.log_level": "error"})
    return _OCR


def _ocr_lines(page: "pymupdf.Page"):
    import numpy as np

    pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1]
    res = _get_ocr()(img)
    if res.txts is None:
        return [], pix.width
    out = []
    for box, txt in zip(res.boxes, res.txts):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        if clean_line(txt):
            out.append((min(xs), min(ys), max(xs), max(ys), clean_line(txt)))
    return out, pix.width


# Métadonnées

PRODUCT_LABELS = {"AUTO": "Automobile", "MRH": "Multirisque habitation",
                  "SNR": "Santé non responsable", "SR": "Santé responsable"}


def guess_product(text: str, filename: str = "") -> str:
    """Devine le produit d'après le nom du fichier, sinon d'après le vocabulaire."""
    name = normalize(os.path.basename(filename))
    for pat, prod in ((r"snr|non.?responsable", "SNR"), (r"\dsr\b|(?:^|[^a-z])sr(?:[^a-z]|$)|sante.?responsable", "SR"),
                      (r"auto", "AUTO"), (r"mrh|habitation", "MRH")):
        if re.search(pat, name):
            return prod
    t = normalize(text)
    score = {
        "AUTO": len(re.findall(r"vehicule assure|automobile", t)),
        "MRH": len(re.findall(r"(?:multirisque|assurance|contrat) habitation|degats des eaux|\bmobilier", t)),
        "SANTE": len(re.findall(r"frais de sante|regime obligatoire|ticket moderateur", t)),
    }
    best = max(score, key=score.get)
    if score[best] < 5:
        return "AUTRE"
    if best == "SANTE":
        # les deux CG santé se ressemblent, seule cette clause les distingue
        return "SNR" if re.search(r"ne s.inscri\w+ pas.{0,160}contrats? responsables?", t, re.S) else "SR"
    return best


def _guess_reference(text: str) -> str:
    for pat in (r"\b(EQ\w+_NI_[\d/]+)", r"Référence\s*:\s*([A-Z0-9][\w\-/]{4,})", r"\b(GA[A-Z0-9]{3,8})\s*[-–]",
                r"convention\s*n\s*°?\s*(AC\s?\d+)"):
        m = re.search(pat, text)
        if m and re.search(r"\d", m.group(1)):
            return m.group(1)
    return ""


def _repeated_margin_lines(pages_lines: List[list], heights: List[float]) -> set:
    """En-têtes et pieds de page : lignes de marge présentes sur au moins 30 % des pages."""
    if len(pages_lines) < 4:
        return set()
    seen: Counter = Counter()
    for items, h in zip(pages_lines, heights):
        seen.update({re.sub(r"\d+", "#", i[4]) for i in items if i[1] < 0.09 * h or i[3] > 0.93 * h})
    return {k for k, n in seen.items() if n >= max(3, 0.3 * len(pages_lines))}


def extract_pdf(path: str) -> Document:
    with open(path, "rb") as f:
        raw = f.read()
    d = Document(path=path, sha256=hashlib.sha256(raw).hexdigest())
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        lines, widths, heights, metas = [], [], [], []
        for page in pdf:
            if len(page.get_text("text").strip()) < 100 and page.get_images():
                items, w = _ocr_lines(page)
                h, method, tables = w * page.rect.height / page.rect.width, "ocr", []
            else:
                found = extract_page_tables(page)
                items = _native_lines(page, [t["bbox"] for t in found])
                w, h, method = page.rect.width, page.rect.height, "native"
                tables = [t["rows"] for t in found]
            lines.append(items); widths.append(w); heights.append(h); metas.append((method, tables))

    margin = _repeated_margin_lines(lines, heights)
    raw_text = "\n".join(i[4] for items in lines for i in items)
    for n, (items, w, h, (method, tables)) in enumerate(zip(lines, widths, heights, metas), start=1):
        kept = [i for i in items
                if not ((i[1] < 0.09 * h or i[3] > 0.93 * h) and
                        (re.sub(r"\d+", "#", i[4]) in margin or re.fullmatch(r"[\d/ ]{1,8}", i[4])))]
        text, removed = split_injections("\n".join(order_lines(kept, w)))
        clean_tables = []
        for t in tables:
            rows = []
            for row in t:
                r, rem = split_injections(row)
                removed += rem
                if r:
                    rows.append(r)
            clean_tables.append(rows)
        d.alerts += [{"page": n, "text": r} for r in removed]
        d.pages.append(Page(page_no=n, text=join_hyphenated(text), method=method, tables=clean_tables))

    d.reference = _guess_reference(raw_text)
    d.product = guess_product(raw_text, path)
    d.title = f"CG {PRODUCT_LABELS[d.product]}" if d.product in PRODUCT_LABELS \
        else os.path.splitext(os.path.basename(path))[0]
    return d
