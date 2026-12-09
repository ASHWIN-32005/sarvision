"""
groq_client.py
===============
Thin, defensive wrapper around the official Groq Python SDK.

Responsibilities:
    * Read GROQ_API_KEY from the environment (via config.py — never hard-coded).
    * Construct a Groq client lazily (so importing this module never requires
      a valid key — only calling it does).
    * Fail gracefully with a clear, user-facing message if the key is missing,
      invalid, or the API call otherwise fails — WITHOUT ever leaking the key
      itself into the UI, logs, or exception text.

This module has no knowledge of land-cover classes, grounding rules, or
prompt construction — that lives in chatbot.py. This file is purely
"how do we safely talk to Groq".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from groq import Groq, APIError, APIConnectionError, AuthenticationError

from . import config

logger = logging.getLogger(__name__)


class GroqConfigurationError(RuntimeError):
    """Raised when the Groq API key is missing or clearly invalid."""


@dataclass
class ChatResult:
    success: bool
    reply: str
    error: Optional[str] = None


_client: Optional[Groq] = None


def _redact(text: str) -> str:
    """Defensive redaction in case an SDK error ever echoes back the key."""
    key = config.GROQ_API_KEY
    if key and key in text:
        text = text.replace(key, "***REDACTED***")
    return text


def get_client() -> Groq:
    """Lazily construct (and cache) the Groq client.

    Raises
    ------
    GroqConfigurationError if GROQ_API_KEY is missing / placeholder.
    """
    global _client
    if not config.has_valid_groq_key():
        raise GroqConfigurationError(
            "GROQ_API_KEY is not set (or is still a placeholder). "
            "Add a real key to your local .env file as:\n"
            "    GROQ_API_KEY=your_actual_key\n"
            "The key is never read from source code or the UI."
        )
    if _client is None:
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def chat_completion(
    system_prompt: str,
    user_message: str,
    history: Optional[list[dict]] = None,
    temperature: float = 0.2,
    max_tokens: int = 500,
) -> ChatResult:
    """Send a grounded chat request to Groq and return a safe, structured result.

    Parameters
    ----------
    system_prompt : the grounding / guardrail system prompt (built in chatbot.py)
    user_message  : the user's latest question
    history       : optional prior turns as [{"role": "user"/"assistant", "content": str}, ...]
    """
    try:
        client = get_client()
    except GroqConfigurationError as exc:
        return ChatResult(success=False, reply="", error=str(exc))

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reply = response.choices[0].message.content
        return ChatResult(success=True, reply=reply)

    except AuthenticationError:
        return ChatResult(
            success=False,
            reply="",
            error=(
                "Groq rejected the configured API key (authentication failed). "
                "Double-check GROQ_API_KEY in your .env file."
            ),
        )
    except APIConnectionError:
        return ChatResult(
            success=False,
            reply="",
            error="Could not reach the Groq API. Check your network connection and try again.",
        )
    except APIError as exc:
        return ChatResult(
            success=False,
            reply="",
            error=_redact(f"Groq API error: {getattr(exc, 'message', str(exc))}"),
        )
    except Exception as exc:  # noqa: BLE001 - last-resort graceful failure
        logger.exception("Unexpected error calling Groq API")
        return ChatResult(success=False, reply="", error=_redact(f"Unexpected chatbot error: {exc}"))
