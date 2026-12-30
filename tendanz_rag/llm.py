"""
Client LLM compatible OpenAI (Abacus AI, Groq, OpenAI, vLLM, Ollama...).

La configuration vient des variables d'environnement (ou du fichier `.env`) :

    Fournisseur principal
      LLM_BASE_URL   ex. https://api.groq.com/openai/v1
      LLM_API_KEY    clé API
      LLM_MODEL      ex. openai/gpt-oss-120b

    Fournisseur de secours (optionnel) — utilisé si le principal échoue
    (clé absente, 4xx/5xx, réseau, quota)
      LLM_FALLBACK_BASE_URL
      LLM_FALLBACK_API_KEY
      LLM_FALLBACK_MODEL

Aucune clé n'est écrite dans le code : elles ne vivent que dans `.env`
(jamais commité) ou dans l'environnement du poste.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import requests

from .config import load_env

# Valeurs par défaut : Abacus AI (route LLM) — remplacées par `.env` si présent.
DEFAULT_BASE_URL = "https://routellm.abacus.ai/v1"
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"


class LLMError(RuntimeError):
    pass


def _extra_params() -> dict:
    """Réglages propres au fournisseur de secours (facultatifs).

    Les modèles de raisonnement (gpt-oss, qwen3...) consomment leurs jetons
    dans un champ `reasoning` distinct de `content` : avec un `max_tokens`
    faible, `content` revient vide. Deux réglages suffisent :
      * LLM_FALLBACK_REASONING  low | medium | high  -> effort de raisonnement
      * LLM_FALLBACK_MAX_TOKENS  plancher de jetons par appel
    """
    extra: dict = {}
    effort = (os.getenv("LLM_FALLBACK_REASONING") or "").strip().lower()
    if effort in {"low", "medium", "high"}:
        extra["reasoning_effort"] = effort
    try:
        floor = int(os.getenv("LLM_FALLBACK_MAX_TOKENS") or "0")
    except ValueError:
        floor = 0
    if floor > 0:
        extra["_max_tokens_floor"] = floor
    return extra


class _Provider:
    """Un fournisseur : point d'entrée + clé + modèle."""

    def __init__(self, base_url: str, api_key: str, model: str, name: str = "principal",
                 extra: Optional[dict] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.name = name
        self.extra = dict(extra or {})

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def label(self) -> str:
        return f"{self.name}:{self.model} @ {self.base_url}"

    def __repr__(self) -> str:  # jamais de clé dans un repr
        return f"<Provider {self.name} {self.model} {self.base_url} key={self.api_key[:2]}***>"


class LLMClient:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None, timeout: int = 90):
        load_env()  # .env -> os.environ (sans écraser ce qui est déjà défini)

        # --- fournisseur principal -------------------------------------------
        primary = _Provider(
            base_url=(base_url or os.getenv("LLM_BASE_URL")
                      or os.getenv("ABACUSAI_BOT_ABACUS_V1") or DEFAULT_BASE_URL),
            api_key=(api_key or os.getenv("LLM_API_KEY") or os.getenv("ABACUS_API_KEY") or ""),
            model=(model or os.getenv("LLM_MODEL") or DEFAULT_MODEL),
            name="principal",
        )
        # --- fournisseur de secours ------------------------------------------
        fallback = _Provider(
            base_url=os.getenv("LLM_FALLBACK_BASE_URL") or "",
            api_key=os.getenv("LLM_FALLBACK_API_KEY") or "",
            model=os.getenv("LLM_FALLBACK_MODEL") or "",
            name="secours",
            extra=_extra_params(),
        )

        self.providers: List[_Provider] = [p for p in (primary, fallback) if p.configured]
        self.timeout = timeout
        self.last_provider: Optional[str] = None
        self.last_error: Optional[str] = None

    # -- compatibilité avec le reste du code --------------------------------
    @property
    def base_url(self) -> str:
        return self.providers[0].base_url if self.providers else DEFAULT_BASE_URL

    @property
    def model(self) -> str:
        return self.providers[0].model if self.providers else DEFAULT_MODEL

    @property
    def api_key(self) -> str:
        return self.providers[0].api_key if self.providers else ""

    @property
    def configured(self) -> bool:
        return bool(self.providers)

    # -- appel --------------------------------------------------------------
    def _post(self, provider: _Provider, payload: dict) -> str:
        try:
            r = requests.post(
                f"{provider.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {provider.api_key}",
                         "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Appel LLM impossible ({provider.label()}) : {exc}") from exc
        if r.status_code >= 400:
            raise LLMError(
                f"Le fournisseur {provider.label()} a répondu {r.status_code} : {r.text[:300]}"
            )
        try:
            data = r.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise LLMError(f"Réponse LLM inattendue ({provider.label()}) : {str(data)[:300]}") from exc

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.1,
             max_tokens: int = 1200) -> str:
        """Appelle le fournisseur principal, puis le secours s'il échoue.

        L'ordre est celui de `self.providers` : principal d'abord, secours
        seulement si le premier n'a pas répondu correctement.
        """
        if not self.providers:
            raise LLMError(
                "Aucune clé LLM configurée. Renseignez LLM_API_KEY "
                "(et éventuellement LLM_BASE_URL / LLM_MODEL), "
                "ou LLM_FALLBACK_API_KEY pour un fournisseur de secours."
            )
        errors: List[str] = []
        for provider in self.providers:
            extra = dict(provider.extra)
            floor = int(extra.pop("_max_tokens_floor", 0))
            payload = {
                "model": provider.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max(max_tokens, floor) if floor else max_tokens,
            }
            payload.update(extra)
            try:
                text = self._post(provider, payload)
                self.last_provider = provider.label()
                self.last_error = None
                return text
            except LLMError as exc:
                errors.append(str(exc))
                self.last_error = str(exc)
                continue  # fournisseur suivant
        raise LLMError(" | ".join(errors))

    def chat_json(self, messages: List[Dict[str, str]], temperature: float = 0.0,
                  max_tokens: int = 800) -> dict:
        raw = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        return parse_json_block(raw)


def parse_json_block(raw: str) -> dict:
    """Extrait le premier objet JSON valide d'une réponse LLM (tolère les ```json)."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text.strip("`")
        text = text.lstrip("json").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return {}
