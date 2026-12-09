"""Gemini chatbot backend using the official `google-genai` Python SDK."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_MODEL = "gemini-2.5-flash"
AVAILABLE_MODELS = [
    "gemini-2.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
]


def _is_valid_key(value: str | None) -> bool:
    """Return True if value looks like a configured API key rather than a placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not (lowered.startswith("your_") or "placeholder" in lowered or lowered == "none")


def get_api_key(api_key: str | None = None) -> str:
    """Resolve and validate the Gemini API key from argument, env, or .env file."""
    candidate = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not _is_valid_key(candidate):
        load_dotenv(dotenv_path=ENV_PATH, override=True)
        candidate = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not _is_valid_key(candidate):
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it in .env or open Settings in the UI."
        )
    return candidate.strip()


def is_configured(api_key: str | None = None) -> bool:
    """Return True if a usable Gemini API key is available."""
    try:
        get_api_key(api_key)
        return True
    except ValueError:
        return False


def _build_contents(prompt: str, history: list[dict[str, Any]] | None) -> list[types.Content]:
    """Convert chat history and the latest user prompt into Gemini SDK Content objects."""
    contents: list[types.Content] = []
    for item in history or []:
        text = str(item.get("content", "")).strip()
        if not text:
            continue
        raw_role = str(item.get("role", "user")).lower()
        role = "model" if raw_role in {"assistant", "model"} else "user"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt)]))
    return contents


def chat(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send a chat turn to Gemini via `google-genai` and return reply + metadata."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise ValueError("Prompt cannot be empty.")

    key = get_api_key(api_key)
    selected_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    client = genai.Client(api_key=key)

    config_kwargs: dict[str, Any] = {
        "temperature": float(temperature),
        "max_output_tokens": int(max_tokens),
    }
    if system_prompt and system_prompt.strip():
        config_kwargs["system_instruction"] = system_prompt.strip()

    contents = _build_contents(cleaned_prompt, history)
    started = time.perf_counter()
    response = client.models.generate_content(
        model=selected_model,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )
    latency_ms = round((time.perf_counter() - started) * 1000)

    reply_text = (response.text or "").strip()
    if not reply_text:
        reply_text = "No text response was returned by Gemini."

    usage_meta = getattr(response, "usage_metadata", None)
    usage = {
        "prompt_tokens": getattr(usage_meta, "prompt_token_count", None) if usage_meta else None,
        "completion_tokens": (
            getattr(usage_meta, "candidates_token_count", None) if usage_meta else None
        ),
        "total_tokens": getattr(usage_meta, "total_token_count", None) if usage_meta else None,
    }

    return {
        "reply": reply_text,
        "provider": "gemini_sdk",
        "model": selected_model,
        "latency_ms": latency_ms,
        "usage": usage,
    }


def _run_cli() -> None:
    """Run a standalone terminal chat demo using the Gemini SDK backend."""
    print(f"Gemini SDK Chat Demo (model: {os.getenv('GEMINI_MODEL', DEFAULT_MODEL)})")
    print("Type 'exit' or 'quit' to stop.\n")
    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_input:
            continue
        try:
            result = chat(user_input, history=history)
            print(f"\nGemini ({result['latency_ms']} ms): {result['reply']}\n")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": result["reply"]})
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    _run_cli()
