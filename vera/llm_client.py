"""Multi-provider deterministic LLM client with strict timeout budget."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional
from urllib import request as urlrequest

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "gemini": "gemini-3.5-flash-lite",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.1-70b-versatile",
    "openrouter": "openai/gpt-4o-mini",
    "ollama": "llama3",
}


class LLMClient:
    """Lightweight, zero-bloat LLM caller with temperature=0 and timeout safety."""

    def __init__(self) -> None:
        self.provider, self.api_key, self.model = self._resolve_config()
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.timeout_s = float(os.getenv("LLM_TIMEOUT_SECONDS", "12"))

    def _resolve_config(self) -> tuple[str, str, str]:
        explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        explicit_key = os.getenv("LLM_API_KEY", "").strip()
        explicit_model = os.getenv("LLM_MODEL", "").strip()

        key_map = [
            ("openai", os.getenv("OPENAI_API_KEY", "").strip()),
            ("gemini", (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()),
            ("anthropic", os.getenv("ANTHROPIC_API_KEY", "").strip()),
            ("deepseek", os.getenv("DEEPSEEK_API_KEY", "").strip()),
            ("groq", os.getenv("GROQ_API_KEY", "").strip()),
            ("openrouter", os.getenv("OPENROUTER_API_KEY", "").strip()),
        ]

        if explicit_provider == "none":
            return "none", "", "deterministic-hybrid"

        if explicit_provider:
            key = explicit_key or dict(key_map).get(explicit_provider, "")
            model = explicit_model or DEFAULT_MODELS.get(explicit_provider, "gpt-4o-mini")
            if explicit_provider == "ollama" or key:
                return explicit_provider, key, model

        for prov, key in key_map:
            if key:
                return prov, key, explicit_model or DEFAULT_MODELS[prov]

        return "none", "", "deterministic-hybrid"

    @property
    def is_available(self) -> bool:
        return self.provider != "none" and (self.provider == "ollama" or bool(self.api_key))

    def complete_json(self, system_prompt: str, user_prompt: str) -> Optional[dict[str, Any]]:
        """Call the configured LLM at temperature=0 and parse JSON object."""
        if not self.is_available:
            return None
        try:
            raw = self._call_provider(system_prompt, user_prompt)
            if not raw:
                return None
            match = re.search(r"\{[\s\S]*\}", raw)
            if not match:
                return None
            return json.loads(match.group())
        except Exception:
            return None

    def _call_provider(self, system_prompt: str, user_prompt: str) -> str:
        if self.provider == "openai":
            return self._openai_compat(
                "https://api.openai.com/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                system_prompt,
                user_prompt,
            )
        if self.provider == "deepseek":
            return self._openai_compat(
                "https://api.deepseek.com/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                system_prompt,
                user_prompt,
            )
        if self.provider == "groq":
            return self._openai_compat(
                "https://api.groq.com/openai/v1/chat/completions",
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                system_prompt,
                user_prompt,
            )
        if self.provider == "openrouter":
            return self._openai_compat(
                "https://openrouter.ai/api/v1/chat/completions",
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://magicpin.com",
                },
                system_prompt,
                user_prompt,
            )
        if self.provider == "anthropic":
            body = json.dumps(
                {
                    "model": self.model,
                    "max_tokens": 700,
                    "temperature": 0.0,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
            ).encode("utf-8")
            req = urlrequest.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "x-api-key": self.api_key,
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                },
            )
            resp = urlrequest.urlopen(req, timeout=self.timeout_s)
            data = json.loads(resp.read().decode("utf-8"))
            return data["content"][0]["text"]
        if self.provider == "gemini":
            body = json.dumps(
                {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"parts": [{"text": user_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 700},
                }
            ).encode("utf-8")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
            req = urlrequest.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            )
            resp = urlrequest.urlopen(req, timeout=self.timeout_s)
            data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"]
        if self.provider == "ollama":
            body = json.dumps(
                {
                    "model": self.model,
                    "prompt": f"{system_prompt}\n\n{user_prompt}",
                    "stream": False,
                    "options": {"temperature": 0.0},
                }
            ).encode("utf-8")
            req = urlrequest.Request(
                f"{self.ollama_url}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            resp = urlrequest.urlopen(req, timeout=self.timeout_s)
            data = json.loads(resp.read().decode("utf-8"))
            return data["response"]
        return ""

    def _openai_compat(
        self, url: str, headers: dict[str, str], system_prompt: str, user_prompt: str
    ) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 700,
            }
        ).encode("utf-8")
        req = urlrequest.Request(url, data=body, headers=headers)
        resp = urlrequest.urlopen(req, timeout=self.timeout_s)
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]
