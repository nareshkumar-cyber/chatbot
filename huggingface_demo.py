"""Hugging Face chatbot backend powered by `huggingface_hub.InferenceClient`."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import InferenceClient

ENV_PATH = Path(__file__).resolve().parent / ".env"
DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
AVAILABLE_MODELS = [
    "Qwen/Qwen3.5-9B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-4-31B-it",
]


def _is_valid_key(value: str | None) -> bool:
    """Return True if value looks like a configured token rather than a placeholder."""
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    return not (lowered.startswith("your_") or "placeholder" in lowered or lowered == "none")


def get_api_key(api_key: str | None = None) -> str:
    """Resolve and validate the Hugging Face access token from argument, env, or .env file."""
    candidate = api_key or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not _is_valid_key(candidate):
        load_dotenv(dotenv_path=ENV_PATH, override=True)
        candidate = api_key or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not _is_valid_key(candidate):
        raise ValueError(
            "HF_TOKEN is not configured. Add it in .env or open Settings in the UI."
        )
    return candidate.strip()


def is_configured(api_key: str | None = None) -> bool:
    """Return True if a usable Hugging Face token is available."""
    try:
        get_api_key(api_key)
        return True
    except ValueError:
        return False


def _build_messages(
    prompt: str,
    history: list[dict[str, Any]] | None,
    system_prompt: str | None,
) -> list[dict[str, str]]:
    """Build OpenAI-style chat messages for Hugging Face `chat_completion`."""
    messages: list[dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    for item in history or []:
        text = str(item.get("content", "")).strip()
        if not text:
            continue
        raw_role = str(item.get("role", "user")).lower()
        role = "assistant" if raw_role in {"assistant", "model"} else "user"
        messages.append({"role": role, "content": text})

    messages.append({"role": "user", "content": prompt})
    return messages


def chat(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    api_key: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send a chat turn to a Hugging Face model via `InferenceClient.chat_completion`."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise ValueError("Prompt cannot be empty.")

    token = get_api_key(api_key)
    selected_model = (model or os.getenv("HF_MODEL") or DEFAULT_MODEL).strip()
    client = InferenceClient(api_key=token, timeout=timeout)

    messages = _build_messages(cleaned_prompt, history, system_prompt)
    safe_temp = max(0.01, float(temperature))

    started = time.perf_counter()
    try:
        completion = client.chat_completion(
            model=selected_model,
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=safe_temp,
        )
    except Exception as exc:
        if "402" in str(exc) or "Payment Required" in str(exc):
            raise RuntimeError(
                "Hugging Face inference credits exhausted (HTTP 402). "
                "Use a free Gemini model or add Hugging Face credits."
            ) from exc
        raise
    latency_ms = round((time.perf_counter() - started) * 1000)

    reply_text = ""
    if getattr(completion, "choices", None):
        message = completion.choices[0].message
        reply_text = (getattr(message, "content", None) or "").strip()

    if not reply_text:
        reply_text = "No response content was returned by Hugging Face."

    usage_meta = getattr(completion, "usage", None)
    usage = {
        "prompt_tokens": getattr(usage_meta, "prompt_tokens", None) if usage_meta else None,
        "completion_tokens": (
            getattr(usage_meta, "completion_tokens", None) if usage_meta else None
        ),
        "total_tokens": getattr(usage_meta, "total_tokens", None) if usage_meta else None,
    }

    return {
        "reply": reply_text,
        "provider": "huggingface",
        "model": selected_model,
        "latency_ms": latency_ms,
        "usage": usage,
    }


def _run_cli() -> None:
    """Run a standalone terminal chat demo using Hugging Face InferenceClient."""
    print(f"Hugging Face Chat Demo (model: {os.getenv('HF_MODEL', DEFAULT_MODEL)})")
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
            print(f"\nHugging Face ({result['latency_ms']} ms): {result['reply']}\n")
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": result["reply"]})
        except Exception as exc:
            print(f"\nError: {exc}\n")


if __name__ == "__main__":
    _run_cli()
