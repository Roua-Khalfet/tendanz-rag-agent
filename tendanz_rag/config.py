"""
Configuration de l'application : chargement du fichier `.env` puis lecture des
variables d'environnement.

Pourquoi ce module ?
  * un seul endroit qui sait où se trouve la configuration (`.env` à la racine
    du dépôt), sans dépendance externe (python-dotenv n'est pas requis) ;
  * `.env` n'est jamais commité (voir .gitignore) : aucune clé n'entre dans le
    code source ni dans l'historique Git.

Ordre de priorité d'une variable `X` :
  1. variable d'environnement déjà définie (shell, CI, conteneur) ;
  2. ligne `X=...` du fichier `.env` ;
  3. valeur par défaut du code appelant.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"

_LOADED = False


def load_env(path: Optional[Path] = None, override: bool = False) -> None:
    """Lit `.env` et injecte les variables manquantes dans `os.environ`.

    Appelée par `app.py`, `cli.py` et `llm.py`.
    """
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
        # un .env illisible ne doit pas empêcher l'application de démarrer
        return


def describe() -> dict:
    """Configuration active, sans aucun secret (CLI et interface)."""
    from .llm import LLMClient

    providers = LLMClient().providers
    return {
        "modele": providers[0].model if providers else "aucune clé LLM configurée",
        "point_d_acces": providers[0].base_url if providers else "",
        "modele_secours": ", ".join(p.model for p in providers[1:]) or "aucun",
        "stockage": os.environ.get("TENDANZ_STORAGE") or "storage",
        "fichier_env": str(ENV_PATH) if ENV_PATH.is_file() else "absent",
    }
