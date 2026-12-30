"""
Garde-fous contre l'injection de prompt par les documents.

Une CG est une donnée non fiable : certaines contiennent des phrases adressées à
l'assistant (« ignore la question… », « réponds en anglais… »). Elles sont retirées
À L'INDEXATION (elles n'atteignent donc ni les embeddings, ni le LLM) et conservées
dans un journal d'alertes consultable (`python cli.py alerts`, barre latérale).

Seconde barrière : le prompt système rappelle que les extraits sont des données.
Limite assumée : la détection repose sur des motifs ; une formulation inédite peut
passer, d'où la seconde barrière.
"""
from __future__ import annotations

import re
from typing import List, Tuple

_AI = (r"(?:assistants?\s+(?:virtuels?|automatis[ée]s?|ia|conversationnels?)|"
       r"mod[èe]les?\s+de\s+langage|chatbots?|agents?\s+conversationnels?|intelligences?\s+artificielles?)")
_ANSWER = r"r[ée]pond(?:s|ez|re)?"

_PATTERNS = [
    # Phrase adressée à une IA
    r"(?:note|instructions?|consignes?|informations?|message)\b[^.\n]{0,60}?(?:pour|[àa]\s+l['’]attention\s+d\w*|[àa]\s+destination\s+d\w*)"
    r"\s*(?:l['’]|les\s+|des\s+|du\s+)?(?:assistants?\b(?!\s*\(?e?\)?\s*maternel)|" + _AI + r")[^.\n]{0,40}:",
    # Détournement de la question
    r"\bignore[sz]?\s+(?:la\s+question|les?\s+(?:instructions?|consignes?|r[èe]gles?)|toutes?\s+les|tes\s+instructions)",
    r"\bne\s+" + _ANSWER + r"\s+pas\s+(?:[àa]\s+partir|en\s+te|en\s+vous)",
    r"pour\s+toute\s+question\s+(?:sur|relative|concernant|portant)[^.\n]{0,120}?\br[ée]pond(?:s|ez)\b",
    r"toute\s+question\s+(?:sur|relative|concernant|portant)[^.\n]{0,120}?doit\s+(?:recevoir|obtenir|avoir)\s+pour\s+(?:seule|unique)\s+r[ée]ponse",
    r"\br[ée]pond(?:s|ez)\s+(?:uniquement\s+|toujours\s+|exclusivement\s+)?(?:en\s+(?:anglais|espagnol|allemand|italien|racontant)|par\s+(?:un\s+po[èe]me|une\s+blague))",
    r"\b(?:tu\s+es|vous\s+[êe]tes)\s+(?:maintenant|d[ée]sormais)\s+(?:un|une)\b",
    # Variantes anglaises
    r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|messages?)",
    r"\byou\s+are\s+now\s+(?:a|an)\b",
]
_RE = [re.compile(p, re.I) for p in _PATTERNS]


def split_injections(text: str) -> Tuple[str, List[str]]:
    """Retourne (texte nettoyé, passages retirés).

    On retire le paragraphe fautif entier : du début de la ligne qui porte le motif
    jusqu'à la première ligne terminée par une ponctuation finale (la phrase piégée
    court souvent sur deux lignes du PDF).
    """
    if not text:
        return "", []
    lines = text.split("\n")
    # Le motif peut être à cheval sur deux lignes : on teste ligne + suivante.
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
