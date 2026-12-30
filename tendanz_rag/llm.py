"""
Client LLM compatible OpenAI (Abacus AI, OpenAI, Groq, vLLM...).

La configuration vient des variables d'environnement :
    LLM_BASE_URL   ex. https://routellm.abacus.ai/v1
    LLM_API_KEY    clé API
    LLM_MODEL      ex. deepseek-ai/DeepSeek-V4.1-Flash-1214

Aucune clé n'est écrite dans le code.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import requests

from .config import load_env


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model: Optional[str] = None, timeout: int = 90):
        load_env()  # .env -> os.environ (sans écraser ce qui est déjà défini)
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or os.getenv("ABACUSAI_BOT_ABACUS_V1")
                         or "https://routellm.abacus.ai/v1").rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("ABACUS_API_KEY") or ""
        self.model = model or os.getenv("LLM_MODEL") or "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.1,
             max_tokens: int = 1200) -> str:
        if not self.api_key:
            raise LLMError(
                "Aucune clé LLM configurée. Renseignez LLM_API_KEY (et éventuellement LLM_BASE_URL / LLM_MODEL)."
            )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            r = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Appel LLM impossible : {exc}") from exc
        if r.status_code >= 400:
            raise LLMError(f"Le fournisseur LLM a répondu {r.status_code} : {r.text[:300]}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise LLMError(f"Réponse LLM inattendue : {str(data)[:300]}") from exc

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
