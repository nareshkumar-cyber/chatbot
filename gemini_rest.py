"""Gemini chatbot backend using direct HTTPS REST calls (`requests`)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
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


def _build_payload(
    prompt: str,
    history: list[dict[str, Any]] | None,
    system_prompt: str | None,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Construct the JSON body for Gemini REST `generateContent`."""
    contents: list[dict[str, Any]] = []
    for item in history or []:
        text = str(item.get("content", "")).strip()
        if not text:
            continue
        raw_role = str(item.get("role", "user")).lower()
        role = "model" if raw_role in {"assistant", "model"} else "user"
        contents.append({"role": role, "parts": [{"text": text}]})

    contents.append({"role": "user", "parts": [{"text": prompt}]})

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": float(temperature),
            "maxOutputTokens": int(max_tokens),
        },
    }
    if system_prompt and system_prompt.strip():
        payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}
    return payload


def chat(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    api_key: str | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Send a chat turn to Gemini via the v1beta REST endpoint and return reply + metadata."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise ValueError("Prompt cannot be empty.")

    key = get_api_key(api_key)
    selected_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    url = f"{BASE_URL}/{selected_model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": key,
    }
    payload = _build_payload(
        prompt=cleaned_prompt,
        history=history,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    started = time.perf_counter()
    response = requests.post(url, headers=headers, json=payload, timeout=timeout)
    latency_ms = round((time.perf_counter() - started) * 1000)

    try:
        data = response.json()
    except ValueError as exc:
        response.raise_for_status()
        raise RuntimeError(f"Invalid JSON from Gemini REST API: {exc}") from exc

    if response.status_code >= 400:
        err_msg = data.get("error", {}).get("message") or f"HTTP {response.status_code}"
        raise RuntimeError(f"Gemini REST error: {err_msg}")

    candidates = data.get("candidates") or []
    parts_text: list[str] = []
    if candidates:
        parts = candidates[0].get("content", {}).get("parts") or []
        parts_text = [part.get("text", "") for part in parts if part.get("text")]

    reply_text = "\n".join(parts_text).strip()
    if not reply_text:
        finish_reason = candidates[0].get("finishReason") if candidates else "UNKNOWN"
        reply_text = f"No text response returned by Gemini REST (finishReason: {finish_reason})."

    usage_meta = data.get("usageMetadata") or {}
    usage = {
        "prompt_tokens": usage_meta.get("promptTokenCount"),
        "completion_tokens": usage_meta.get("candidatesTokenCount"),
        "total_tokens": usage_meta.get("totalTokenCount"),
    }

    return {
        "reply": reply_text,
        "provider": "gemini_rest",
        "model": selected_model,
        "latency_ms": latency_ms,
        "usage": usage,
    }


def _run_cli() -> None:
    """Run a standalone terminal chat demo using the Gemini REST backend."""
    print(f"Gemini REST Chat Demo (model: {os.getenv('GEMINI_MODEL', DEFAULT_MODEL)})")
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
            print(f"\nGemini REST ({result['latency_ms']} ms): {result['reply']}\n")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": result["reply"]})
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    _run_cli()
