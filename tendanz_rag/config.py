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

    Appelée automatiquement à l'import des modules qui en ont besoin
    (`llm.py`, `store.py`, `business.py`, `app.py`).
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


def get(name: str, default: str = "") -> str:
    """Variable d'environnement (après chargement du `.env`)."""
    load_env()
    return os.environ.get(name, default)


def describe() -> dict:
    """Résumé sans secret : ce qui est configuré et d'où ça vient (pour l'UI/CLI)."""
    load_env()
    key = os.environ.get("LLM_API_KEY") or ""
    fallback = os.environ.get("ABACUS_API_KEY") or ""
    source = "LLM_API_KEY" if key else ("ABACUS_API_KEY" if fallback else "aucune")
    active = key or fallback
    fb_key = os.environ.get("LLM_FALLBACK_API_KEY") or ""
    return {
        "llm_key_source": source,
        "llm_key_preview": (active[:2] + "***") if active else "(aucune clé)",
        "llm_base_url": os.environ.get("LLM_BASE_URL") or os.environ.get("ABACUSAI_BOT_ABACUS_V1")
        or "https://routellm.abacus.ai/v1",
        "llm_model": os.environ.get("LLM_MODEL") or "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "llm_fallback_key_source": "LLM_FALLBACK_API_KEY" if fb_key else "aucune",
        "llm_fallback_key_preview": (fb_key[:2] + "***") if fb_key else "(aucune clé)",
        "llm_fallback_base_url": os.environ.get("LLM_FALLBACK_BASE_URL") or "",
        "llm_fallback_model": os.environ.get("LLM_FALLBACK_MODEL") or "",
        "storage": os.environ.get("TENDANZ_STORAGE", "storage"),
        "env_file": str(ENV_PATH) if ENV_PATH.is_file() else "(absent)",
    }
