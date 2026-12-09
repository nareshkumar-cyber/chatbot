"""AuraChat — Unified Chatbot server serving templates/static UI and AI backends."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import mimetypes
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from dotenv import load_dotenv, set_key

import gemini_rest
import gemini_sdk

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
ENV_PATH = BASE_DIR / ".env"

STATIC_CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

load_dotenv(dotenv_path=ENV_PATH, override=False)

_SETTINGS_LOCK = threading.Lock()


PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini_sdk": {
        "name": "Gemini SDK",
        "subtitle": "google-genai official SDK",
        "models": gemini_sdk.AVAILABLE_MODELS,
        "default_model": gemini_sdk.DEFAULT_MODEL,
        "is_configured": gemini_sdk.is_configured,
        "chat": gemini_sdk.chat,
    },
    "gemini_rest": {
        "name": "Gemini REST",
        "subtitle": "Direct v1beta HTTPS API",
        "models": gemini_rest.AVAILABLE_MODELS,
        "default_model": gemini_rest.DEFAULT_MODEL,
        "is_configured": gemini_rest.is_configured,
        "chat": gemini_rest.chat,
    },
}


def get_status_payload() -> dict[str, Any]:
    """Return provider metadata and current key configuration booleans (never raw secrets)."""
    provider_list: list[dict[str, Any]] = []
    for pid, meta in PROVIDERS.items():
        configured = bool(meta["is_configured"]())
        provider_list.append(
            {
                "id": pid,
                "name": meta["name"],
                "subtitle": meta["subtitle"],
                "configured": configured,
                "models": meta["models"],
                "default_model": meta["default_model"],
            }
        )

    return {
        "providers": provider_list,
        "recommended_provider": "gemini_sdk",
    }


def _update_api_keys(
    gemini_key: str | None,
    hf_token: str | None,
    save_to_env: bool = False,
) -> dict[str, Any]:
    """Update runtime environment keys and optionally persist them to .env."""
    with _SETTINGS_LOCK:
        if gemini_key is not None and gemini_key.strip():
            cleaned_gemini = gemini_key.strip()
            os.environ["GEMINI_API_KEY"] = cleaned_gemini
            if save_to_env:
                set_key(str(ENV_PATH), "GEMINI_API_KEY", cleaned_gemini, quote_mode="never")
        if hf_token is not None and hf_token.strip():
            cleaned_hf = hf_token.strip()
            os.environ["HF_TOKEN"] = cleaned_hf
            if save_to_env:
                set_key(str(ENV_PATH), "HF_TOKEN", cleaned_hf, quote_mode="never")
    return get_status_payload()


class ChatbotHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving templates, static assets, and JSON API endpoints."""

    def log_message(self, format: str, *args: Any) -> None:
        """Emit concise server logs for API calls only."""
        if args and str(args[0]).startswith(("POST /api/", "GET /api/")):
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 2_000_000:
            raise ValueError("Request payload is too large.")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _serve_static(self, req_path: str) -> None:
        rel_path = unquote(req_path[len("/static/") :]).lstrip("/")
        static_root = STATIC_DIR.resolve()
        target = (static_root / rel_path).resolve()
        if not target.is_relative_to(static_root) or not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static file not found"})
            return

        content_type = STATIC_CONTENT_TYPES.get(target.suffix.lower())
        if not content_type:
            guessed, _ = mimetypes.guess_type(str(target))
            content_type = guessed or "application/octet-stream"
        self._send_bytes(
            HTTPStatus.OK,
            content_type,
            target.read_bytes(),
            cache_control="no-cache",
        )

    def do_GET(self) -> None:
        req_path = urlsplit(self.path).path
        if req_path == "/":
            index_file = TEMPLATES_DIR / "index.html"
            if not index_file.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Template index.html not found"})
                return
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                index_file.read_bytes(),
            )
            return

        if req_path.startswith("/static/"):
            self._serve_static(req_path)
            return

        if req_path == "/api/status":
            self._send_json(HTTPStatus.OK, get_status_payload())
            return

        if req_path == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        req_path = urlsplit(self.path).path
        if req_path == "/api/chat":
            try:
                body = self._read_json()
                provider_id = str(body.get("provider", "gemini_sdk")).strip()
                provider = PROVIDERS.get(provider_id)
                if not provider:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Unknown provider: {provider_id}"},
                    )
                    return

                message = str(body.get("message", "")).strip()
                if not message:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message cannot be empty."})
                    return

                history = body.get("history")
                if history is not None and not isinstance(history, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "history must be a list."})
                    return

                model = str(body.get("model") or provider["default_model"]).strip()
                system_prompt = str(body.get("system_prompt") or "").strip() or None
                temperature = float(body.get("temperature", 0.7))

                result = provider["chat"](
                    prompt=message,
                    history=history,
                    model=model,
                    system_prompt=system_prompt,
                    temperature=temperature,
                )
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return

        if req_path == "/api/settings":
            try:
                body = self._read_json()
                status = _update_api_keys(
                    gemini_key=body.get("gemini_api_key"),
                    hf_token=body.get("hf_token"),
                    save_to_env=bool(body.get("save_to_env", False)),
                )
                self._send_json(HTTPStatus.OK, status)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})


def _create_server(host: str, port: int) -> ThreadingHTTPServer:
    """Bind ThreadingHTTPServer on requested port, or fall back to an ephemeral free port."""
    try:
        return ThreadingHTTPServer((host, port), ChatbotHandler)
    except OSError:
        if port == 0:
            raise
        return ThreadingHTTPServer((host, 0), ChatbotHandler)


def main() -> None:
    """Start the AuraChat web server and optionally open the browser."""
    parser = argparse.ArgumentParser(description="Run the AuraChat web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("PORT", "8000")),
        help="Bind port (default: 8000)",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    server = _create_server(args.host, args.port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"

    status = get_status_payload()
    summary = ", ".join(
        f"{p['name']}={'ready' if p['configured'] else 'needs key'}"
        for p in status["providers"]
    )
    print(f"GeminiChat running at {url}")
    print(f"Providers: {summary}")
    print("Press Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down AuraChat...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
