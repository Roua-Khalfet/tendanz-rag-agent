"""
Client LLM pour toute API compatible OpenAI (Groq, OpenAI, vLLM, Ollama…).

Fournisseurs lus dans `.env` : LLM_* (principal) et LLM_FALLBACK_*
(secours). LLM_FALLBACK_MODEL accepte plusieurs modèles séparés par des virgules. Sans clé
de secours, la clé et l'adresse du principal sont réutilisées : chez Groq les quotas sont
comptés par modèle, un autre modèle prend donc le relais.

Quota atteint (HTTP 429) : une attente courte est respectée (le modèle principal répond
mieux) ; au-delà, on tente le secours, puis on attend le délai demandé.
"""
from __future__ import annotations

import os
import re
import time
from typing import Callable, List, Optional

import requests

from .config import load_env

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
SHORT_WAIT_S = 12        # sous ce délai, on attend le modèle principal plutôt que de basculer
MAX_WAIT_S = 65          # attente totale acceptée sur quota avant d'abandonner


class LLMError(RuntimeError):
    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after


class Provider:
    def __init__(self, prefix: str, parent: Optional["Provider"] = None, model: str = ""):
        env = lambda name: (os.getenv(f"{prefix}_{name}") or "").strip()
        self.model = model or env("MODEL") or ("" if parent else DEFAULT_MODEL)
        self.api_key = env("API_KEY") or (parent.api_key if parent else "")
        self.base_url = (env("BASE_URL") or (parent.base_url if parent else DEFAULT_BASE_URL)).rstrip("/")
        self.reasoning = env("REASONING").lower()
        try:
            self.max_tokens = int(env("MAX_TOKENS") or 1500)
        except ValueError:
            self.max_tokens = 1500

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.model)

    def __repr__(self) -> str:      # jamais de clé dans un repr ou un message d'erreur
        return f"{self.model} @ {self.base_url}"


class LLMClient:
    def __init__(self, timeout: int = 60, sleep: Callable[[float], None] = time.sleep):
        load_env()
        primary = Provider("LLM")
        backups = [m.strip() for m in (os.getenv("LLM_FALLBACK_MODEL") or "").split(",") if m.strip()]
        self.providers: List[Provider] = [p for p in [primary] + [Provider("LLM_FALLBACK", primary, m) for m in backups]
                                          if p.configured]
        self.timeout, self._sleep = timeout, sleep
        self.last_provider: Optional[str] = None

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    def _post(self, p: Provider, messages: List[dict], tools: Optional[List[dict]], temperature: float) -> dict:
        payload = {"model": p.model, "messages": messages, "temperature": temperature, "max_tokens": p.max_tokens}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        if p.reasoning in {"low", "medium", "high"}:
            payload["reasoning_effort"] = p.reasoning
        try:
            r = requests.post(f"{p.base_url}/chat/completions", json=payload, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {p.api_key}"})
        except requests.RequestException as exc:
            raise LLMError(f"{p!r} injoignable ({type(exc).__name__})") from exc
        if r.status_code == 429:
            raise LLMError(f"{p!r} : quota atteint (429)", retry_after=_retry_after(r))
        if r.status_code >= 400:
            raise LLMError(f"{p!r} a répondu {r.status_code} : {r.text[:200]}")
        try:
            msg = r.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{p!r} : réponse inattendue") from exc
        if not (msg.get("content") or "").strip() and not msg.get("tool_calls"):
            raise LLMError(f"{p!r} : réponse vide (max_tokens trop faible ?)")
        return msg

    def complete(self, messages: List[dict], tools: Optional[List[dict]] = None, temperature: float = 0.0) -> dict:
        """Message assistant complet : `content` et/ou `tool_calls`."""
        if not self.providers:
            raise LLMError("aucune clé LLM configurée (LLM_API_KEY dans le fichier .env)")
        waited = 0.0
        while True:
            errors: List[LLMError] = []
            for p in self.providers:
                try:
                    msg = self._post(p, messages, tools, temperature)
                    self.last_provider = p.model
                    return msg
                except LLMError as exc:
                    errors.append(exc)
                    if exc.retry_after is not None and exc.retry_after <= SHORT_WAIT_S:
                        break
            waits = [e.retry_after for e in errors if e.retry_after is not None]
            pause = min(waits) + 0.5 if waits else None
            if pause is None or waited + pause > MAX_WAIT_S:
                raise LLMError(" | ".join(str(e) for e in errors))
            self._sleep(pause)
            waited += pause


def _retry_after(r) -> float:
    try:
        return float(r.headers.get("retry-after"))
    except (TypeError, ValueError):
        m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", r.text or "")
        if not m:
            return 10.0
        return int(m.group(1) or 0) * 60 + float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
