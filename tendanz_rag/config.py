"""Lecture du fichier `.env`.

Une variable déjà définie dans l'environnement garde la priorité sur le fichier.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"

_LOADED = False


def load_env(path: Optional[Path] = None, override: bool = False) -> None:
    """Ajoute à `os.environ` les variables du fichier qui n'y sont pas encore."""
    global _LOADED
    p = Path(path) if path else ENV_PATH
    if _LOADED and not override:
        return
    _LOADED = True
    if not p.is_file():
        return
    try:
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue
            if override or key not in os.environ or not os.environ[key]:
                os.environ[key] = value
    except OSError:
        # fichier illisible : l'application démarre quand même, sans LLM
        return


def describe() -> dict:
    """Configuration affichée à l'utilisateur, sans la clé."""
    from .llm import LLMClient

    providers = LLMClient().providers
    return {
        "modele": providers[0].model if providers else "aucune clé LLM configurée",
        "point_d_acces": providers[0].base_url if providers else "",
        "modele_secours": ", ".join(p.model for p in providers[1:]) or "aucun",
        "stockage": os.environ.get("TENDANZ_STORAGE") or "storage",
        "fichier_env": str(ENV_PATH) if ENV_PATH.is_file() else "absent",
    }
