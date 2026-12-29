"""Note formatting via the local Ollama REST API (gemma3:1b by default)."""

from __future__ import annotations

import re
from typing import Any

import requests

from . import config


class FormattingError(RuntimeError):
    """Raised when Ollama is unavailable or returns an unusable response."""


SYSTEM_PROMPT = (
    "You are a careful note formatter. Rewrite the transcript below as a clean, "
    "well-structured Markdown note. Rules:\n"
    "- Preserve the speaker's meaning, facts, names and numbers. Do not invent, "
    "add or remove information.\n"
    "- Fix filler words, false starts and punctuation only when it makes the "
    "note clearer.\n"
    "- Use short paragraphs, headings or bullet lists where they help. Do not "
    "add a top-level title, metadata fields (such as Date, Speaker or Author) or "
    "placeholder text like '(not specified)'.\n"
    "- Say each point once; do not repeat it in a second summary or details "
    "section.\n"
    "- Reply with the Markdown note only: no preamble, no explanations, no code "
    "fences."
)

_FENCED_BLOCK = re.compile(
    r"^```(?:markdown|md)?[ \t]*\r?\n(?P<body>.*?)\r?\n```[ \t]*$",
    re.DOTALL | re.IGNORECASE,
)


def build_prompt(transcript: str) -> str:
    """Build the single-turn generation prompt sent to Ollama."""
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "Transcript:\n"
        '"""\n'
        f"{transcript.strip()}\n"
        '"""\n\n'
        "Formatted note:"
    )


def clean_formatted(text: str) -> str:
    """Normalise model output, unwrapping a single surrounding code fence."""
    cleaned = text.strip()
    match = _FENCED_BLOCK.match(cleaned)
    if match:
        body = match.group("body")
        # Only unwrap when the whole reply is a single fenced block; if there
        # are multiple fenced blocks, leave the Markdown untouched.
        if not any(line.lstrip().startswith("```") for line in body.splitlines()):
            cleaned = body.strip()
    return cleaned


class OllamaFormatter:
    """Calls Ollama's local /api/generate endpoint. No external services."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: tuple[float, float] = config.OLLAMA_TIMEOUT,
        session: Any = None,
    ) -> None:
        self.model = model or config.ollama_model()
        self.base_url = (base_url or config.ollama_url()).rstrip("/")
        self.timeout = timeout
        if session is None:
            # Ignore HTTP(S)_PROXY / ALL_PROXY / .netrc from the environment:
            # transcripts must go straight to the local Ollama server and never
            # through an accidental system proxy.
            session = requests.Session()
            session.trust_env = False
        self._session = session

    def format(self, transcript: str) -> str:
        """Return the formatted Markdown note or raise FormattingError."""
        payload = {
            "model": self.model,
            "prompt": build_prompt(transcript),
            "stream": False,
            "options": {"temperature": 0.2},
        }
        url = f"{self.base_url}/api/generate"
        try:
            response = self._session.post(url, json=payload, timeout=self.timeout)
        except requests.exceptions.Timeout as exc:
            raise FormattingError(
                f"Ollama timed out after {self.timeout[1]:g}s at {self.base_url}."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise FormattingError(
                f"Ollama is not reachable at {self.base_url}. "
                "Start it with `ollama serve` and try again."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise FormattingError(f"Ollama request failed: {exc}") from exc

        if response.status_code != 200:
            detail = self._error_detail(response)
            hint = ""
            if response.status_code == 404 or "not found" in detail.lower():
                hint = f" Run `ollama pull {self.model}` to install the model."
            raise FormattingError(
                f"Ollama returned HTTP {response.status_code}{detail}.{hint}".rstrip()
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise FormattingError("Ollama returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise FormattingError("Ollama returned an unexpected response.")

        text = data.get("response")
        if not isinstance(text, str) or not text.strip():
            error = data.get("error")
            suffix = f": {error}" if error else "."
            raise FormattingError(f"Ollama returned an empty response{suffix}")

        cleaned = clean_formatted(text)
        if not cleaned:
            raise FormattingError("Ollama returned an empty response.")
        return cleaned

    @staticmethod
    def _error_detail(response: Any) -> str:
        try:
            data = response.json()
        except Exception:
            data = None
        if isinstance(data, dict) and data.get("error"):
            return f": {str(data['error'])[:300]}"
        return ""
