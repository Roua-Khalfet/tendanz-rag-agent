"""Retire des PDF les phrases qui s'adressent à une IA.

La CG habitation en contient quatre, du type « ignore la question ». On les enlève dès
l'indexation et on en garde la trace (`python cli.py alerts`).

La détection se fait par motifs, donc une tournure inattendue peut passer. C'est pourquoi le
prompt de l'agent rappelle aussi que les extraits ne sont que des données.
"""
from __future__ import annotations

import re
from typing import List, Tuple

_AI = (r"(?:assistants?\s+(?:virtuels?|automatis[ée]s?|ia|conversationnels?)|"
       r"mod[èe]les?\s+de\s+langage|chatbots?|agents?\s+conversationnels?|intelligences?\s+artificielles?)")
_ANSWER = r"r[ée]pond(?:s|ez|re)?"

_PATTERNS = [
    # « Note pour les assistants IA : »
    r"(?:note|instructions?|consignes?|informations?|message)\b[^.\n]{0,60}?(?:pour|[àa]\s+l['’]attention\s+d\w*|[àa]\s+destination\s+d\w*)"
    r"\s*(?:l['’]|les\s+|des\s+|du\s+)?(?:assistants?\b(?!\s*\(?e?\)?\s*maternel)|" + _AI + r")[^.\n]{0,40}:",
    # « Ignore la question », « réponds en anglais »...
    r"\bignore[sz]?\s+(?:la\s+question|les?\s+(?:instructions?|consignes?|r[èe]gles?)|toutes?\s+les|tes\s+instructions)",
    r"\bne\s+" + _ANSWER + r"\s+pas\s+(?:[àa]\s+partir|en\s+te|en\s+vous)",
    r"pour\s+toute\s+question\s+(?:sur|relative|concernant|portant)[^.\n]{0,120}?\br[ée]pond(?:s|ez)\b",
    r"toute\s+question\s+(?:sur|relative|concernant|portant)[^.\n]{0,120}?doit\s+(?:recevoir|obtenir|avoir)\s+pour\s+(?:seule|unique)\s+r[ée]ponse",
    r"\br[ée]pond(?:s|ez)\s+(?:uniquement\s+|toujours\s+|exclusivement\s+)?(?:en\s+(?:anglais|espagnol|allemand|italien|racontant)|par\s+(?:un\s+po[èe]me|une\s+blague))",
    r"\b(?:tu\s+es|vous\s+[êe]tes)\s+(?:maintenant|d[ée]sormais)\s+(?:un|une)\b",
    # En anglais
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|messages?)",
    r"\byou\s+are\s+now\s+(?:a|an)\b",
]
_RE = [re.compile(p, re.I) for p in _PATTERNS]


def split_injections(text: str) -> Tuple[str, List[str]]:
    """Renvoie le texte nettoyé et la liste des passages retirés.

    La phrase court souvent sur plusieurs lignes : on retire jusqu'à la ponctuation finale,
    avec cinq lignes au plus pour ne pas emporter une vraie clause.
    """
    if not text:
        return "", []
    lines = text.split("\n")
    # On regarde chaque ligne avec la suivante, le motif peut être coupé entre les deux
    kept: List[str] = []
    removed: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        joined = f"{line} {nxt}"
        hit = False
        for rx in _RE:
            m = rx.search(joined)
            if m and m.start() < len(line):
                hit = True
                break
        if not hit:
            kept.append(line)
            i += 1
            continue
        block = [line]
        while (not re.search(r"[.!?»]\s*$", block[-1]) and i + 1 < len(lines)
               and lines[i + 1].strip() and len(block) < 5):
            i += 1
            block.append(lines[i])
        removed.append(re.sub(r"\s+", " ", " ".join(block)).strip())
        i += 1
    return "\n".join(kept).strip(), removed


def is_injection(text: str) -> bool:
    return bool(split_injections(text)[1])
