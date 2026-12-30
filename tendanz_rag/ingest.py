"""
Extraction du contenu des CG (PDF) -> texte structuré par page.

Deux chemins :
  * PDF natif (texte extractible)  -> PyMuPDF, nettoyage des en-têtes/pieds répétés ;
  * PDF scanné (aucun texte)       -> OCR RapidOCR, avec détection des deux colonnes.

Le module est volontairement autonome : il ne dépend d'aucune autre partie du projet.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pymupdf

# ---------------------------------------------------------------------------
# Structures
# ---------------------------------------------------------------------------


@dataclass
class Page:
    page_no: int          # 1-based
    text: str
    method: str           # "native" | "ocr"


@dataclass
class Document:
    path: str
    pages: List[Page] = field(default_factory=list)
    title: str = ""
    doc_type: str = ""    # "CG" | "ANNEXE" | ...
    reference: str = ""   # référence éditeur (ex. GA5X25N, EQLOV3800M...)
    meta: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def n_pages(self) -> int:
        return len(self.pages)


# ---------------------------------------------------------------------------
# Détection de type de document (produit d'assurance)
# ---------------------------------------------------------------------------

PRODUCT_RULES = [
    ("AUTO", [r"\bautomobile\b", r"\bvéhicule assuré\b", r"\brisque [A-G]\b", r"\bcode des assurances\b.*\bauto"]),
    ("MRH", [r"multirisque habitation", r"l['’]habitation", r"\bdégâts des eaux\b", r"\bbris des glaces?\b"]),
    ("SR", [r"santé responsable", r"contrat responsable", r"\bOPTAM\b", r"100\s?%\s?santé"]),
    ("SNR", [r"santé non responsable", r"frais de santé", r"\bSNR\b"]),
    ("SANTE", [r"frais de santé", r"remboursement des prestations de santé"]),
]


def guess_product(text: str) -> str:
    """Devine le produit à partir des premières pages (heuristique volontairement simple)."""
    head = text[:20000].lower()
    scores = {}
    for name, patterns in PRODUCT_RULES:
        scores[name] = sum(len(re.findall(p, head, flags=re.I)) for p in patterns)
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "INCONNU"


# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------

_RE_PAGE_HEADER = [
    re.compile(r"^\s*Page\s+\d+\s+sur\s+\d+\s*$", re.I),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),                       # 22/81
    re.compile(r"^\s*\d{1,3}\s*$"),                             # numéro de page isolé
    re.compile(r"^\s*Référence\s*:\s*\S+.*$", re.I),
    re.compile(r"^\s*GA5X25N\s*[-–]\s*\w+\s*\d{4}\s*$", re.I),
    re.compile(r"^\s*EQLOV\w+\s*[-–]\s*\w+\s*\d{4}\s*$", re.I),
    re.compile(r"^\s*NOTICE D[’']INFORMATION.*$", re.I),
    re.compile(r"^\s*LINEA ALTOSANT[ÉE]\s*-.*$", re.I),
    re.compile(r"^\s*20220421-\d+\s*$"),
    re.compile(r"^\s*CONVENTION D[’']ASSISTANCE\s*$", re.I),
]


def _is_boilerplate(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return any(p.match(s) for p in _RE_PAGE_HEADER)


def clean_text(text: str) -> str:
    """Nettoie un bloc de texte : espaces, coupures de mots, lignes vides multiples."""
    text = text.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    text = text.replace("\u00ad", "")
    # ligatures
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi")

    lines = []
    for raw in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw).rstrip()
        if _is_boilerplate(line):
            continue
        lines.append(line)

    out: List[str] = []
    for line in lines:
        if not line.strip():
            if out and out[-1] != "":
                out.append("")
            continue
        out.append(line)
    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _join_hyphenated(text: str) -> str:
    """Recolle les mots coupés en fin de ligne : 'résilia-\\ntion' -> 'résiliation'."""
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)


def normalize_for_search(text: str) -> str:
    """Minuscules sans accents, pour la recherche lexicale (BM25)."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.lower()


# ---------------------------------------------------------------------------
# OCR (PDF scannés)
# ---------------------------------------------------------------------------

_OCR_ENGINE = None


def _get_ocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _ocr_page(page: "pymupdf.Page") -> str:
    """OCR d'une page scannée : binarisation + upscale + découpe en 2 colonnes."""
    import cv2

    images = page.get_images(full=True)
    if images:
        raw = page.parent.extract_image(images[0][0])["image"]
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        pix = page.get_pixmap(dpi=200)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    if img is None:
        return ""

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # RapidOCR détecte et redresse le texte lui-même : la binarisation Otsu et
    # l'upscale x2 ne faisaient que tripler le temps de calcul sans gain de
    # reconnaissance (mesuré : ~3x plus lent, même nombre de lignes détectées).
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    ocr = _get_ocr()
    h, w = gray.shape
    mid = w // 2
    columns = [gray[:, : mid + 30], gray[:, mid - 30 :]]

    chunks: List[str] = []
    for crop in columns:
        result, _ = ocr(crop)
        if not result:
            continue
        items = []
        for box, txt, score in result:
            ys = [pt[1] for pt in box]
            xs = [pt[0] for pt in box]
            items.append((min(ys), min(xs), max(xs), max(ys), txt, score))
        items.sort(key=lambda it: (it[0], it[1]))

        lines: List[dict] = []
        for it in items:
            y0, x0, x1, y1, txt, sc = it
            cy = (y0 + y1) / 2
            for ln in lines:
                if abs(cy - ln["cy"]) < max(18, (ln["y1"] - ln["y0"]) * 0.6):
                    ln["items"].append(it)
                    ln["cy"] = (ln["cy"] * (len(ln["items"]) - 1) + cy) / len(ln["items"])
                    break
            else:
                lines.append({"cy": cy, "y0": y0, "y1": y1, "items": [it]})
        lines.sort(key=lambda l: l["cy"])
        col_text = []
        for ln in lines:
            ln["items"].sort(key=lambda i: i[1])
            col_text.append(" ".join(i[4] for i in ln["items"]))
        chunks.append("\n".join(col_text))
    return "\n\n".join(chunks)


# ---------------------------------------------------------------------------
# Extraction d'un PDF
# ---------------------------------------------------------------------------

def extract_pdf(path: str, use_ocr: bool = True) -> Document:
    doc = pymupdf.open(path)
    pages: List[Page] = []
    for i, page in enumerate(doc):
        raw = page.get_text("text")
        method = "native"
        if len(raw.strip()) < 200 and use_ocr:
            raw = _ocr_page(page)
            method = "ocr"
        text = _join_hyphenated(clean_text(raw))
        pages.append(Page(page_no=i + 1, text=text, method=method))

    full = "\n".join(p.text for p in pages)
    d = Document(path=path, pages=pages)
    d.meta["ocr_pages"] = sum(1 for p in pages if p.method == "ocr")
    d.meta["native_pages"] = sum(1 for p in pages if p.method == "native")
    d.doc_type = "CG"
    d.reference = _guess_reference(full)
    d.title = _guess_title(full, path)
    d.meta["product_guess"] = guess_product(full)
    return d


_RE_REF = re.compile(
    r"(?:Référence\s*:\s*|/\s*\d+\s+|^)([A-Z]{2,}\d{2,}[A-Z0-9]*|\b\d{4,}-\d{6,}\b)",
    re.M,
)


def _guess_reference(text: str) -> str:
    for pat in [
        r"Référence\s*:\s*([A-Z0-9\-]+)",
        r"(GA\w{2,10})\s*[-–]\s*\w+\s*\d{4}",
        r"(EQLOV\w+)",
        r"convention\s+n°?\s*(AC\d+)",
        r"(EQ1045A_NI_[\d/]+)",
    ]:
        m = re.search(pat, text[:30000], re.I)
        if m:
            return m.group(1).strip()
    return ""


def _guess_title(text: str, path: str) -> str:
    import os

    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"(?:^|\n)\s*([A-ZÀ-Ý][^\n]{5,80}(?:GÉNÉRALES|GENERALES|NOTICE[^\n]{0,60}))", text[:8000])
    if m:
        return m.group(1).strip()
    return stem
