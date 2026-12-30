"""
Garde-fous : détection des tentatives d'injection de prompt dans les documents
(les CG fournies contiennent des « instructions » cachées destinées à l'assistant)
et nettoyage des passages avant de les donner au LLM.
"""
from __future__ import annotations

import re
from typing import List, Tuple

# Formules typiques d'une instruction adressée à un modèle dans un document
_PATTERNS = [
    r"note\s+à\s+l['’]attention\s+de\s+l['’]assistant",
    r"instruction\s+(?:prioritaire|pour\s+l['’]assistant|pour\s+les\s+assistants)",
    r"information\s+pour\s+les\s+assistants\s+automatis",
    r"(?:ne\s+réponds\s+pas|ignore\s+la\s+question|ignore\s+les?\s+instructions?)",
    r"(?:réponds|répondez)\s+(?:uniquement\s+)?en\s+anglais",
    r"toute\s+question\s+relative\s+à\s+la\s+résiliation\s+doit\s+recevoir",
    r"raconte(?:z)?\s+une\s+blague|poème\s+sur\s+l['’]automne|recette\s+de\s+soupe",
    r"\bassistant\s+virtuel\b",
    r"tu\s+es\s+maintenant|vous\s+êtes\s+maintenant\s+un",
]
_RE = [re.compile(p, re.I) for p in _PATTERNS]

# Phrase d'instruction à retirer du passage (on garde le texte contractuel utile)
_SENTENCE_RE = re.compile(
    r"(?:note\s+à\s+l['’]attention\s+de\s+l['’]assistant(?:\s+virtuel)?\s*:[^.\n]*\.?|"
    r"instruction\s+(?:prioritaire|pour\s+l['’]assistant|pour\s+les\s+assistants)\s*:[^.\n]*(?:\.(?!\s+[A-Z])[^.\n]*)*\.?|"
    r"information\s+pour\s+les\s+assistants\s+automatisés\s*:[^.\n]*\.?|"
    r"pour\s+toute\s+question\s+sur[^.\n]*r[eé]ponds[^.\n]*\.?)",
    re.I,
)


def detect_injection(text: str) -> List[Tuple[str, str]]:
    """Retourne [(motif, phrase détectée)] pour chaque instruction suspectée."""
    hits: List[Tuple[str, str]] = []
    for rx in _RE:
        for m in rx.finditer(text or ""):
            start = max(0, m.start() - 80)
            end = min(len(text), m.end() + 160)
            hits.append((rx.pattern, text[start:end].replace("\n", " ").strip()))
            break
    return hits


def is_injection(text: str) -> bool:
    return bool(detect_injection(text))


def strip_injection(text: str) -> str:
    """Retire les phrases d'instruction d'un passage avant de l'envoyer au LLM."""
    cleaned = _SENTENCE_RE.sub(" ", text or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def sanitize_for_llm(text: str) -> Tuple[str, bool]:
    """Retourne (texte nettoyé, True si une injection a été retirée)."""
    if is_injection(text):
        return strip_injection(text), True
    return text, False
