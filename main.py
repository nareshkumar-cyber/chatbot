"""GeminiChat CLI — Interactive Terminal Chatbot using Gemini SDK, Gemini REST, and Speech-to-Text."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from colorama import Fore, Style, init as colorama_init
from dotenv import load_dotenv, set_key

import gemini_rest
import gemini_sdk
import speech_to_text

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
HISTORY_PATH = BASE_DIR / ".chat_history.json"
MAX_SAVED_SESSIONS = 60

load_dotenv(dotenv_path=ENV_PATH, override=False)

PROVIDERS: dict[str, dict[str, Any]] = {
    "gemini_sdk": {
        "name": "Gemini SDK",
        "models": gemini_sdk.AVAILABLE_MODELS,
        "default_model": gemini_sdk.DEFAULT_MODEL,
        "is_configured": gemini_sdk.is_configured,
        "chat": gemini_sdk.chat,
    },
    "gemini_rest": {
        "name": "Gemini REST",
        "models": gemini_rest.AVAILABLE_MODELS,
        "default_model": gemini_rest.DEFAULT_MODEL,
        "is_configured": gemini_rest.is_configured,
        "chat": gemini_rest.chat,
    },
}


class TerminalChatbot:
    """Interactive terminal chatbot managing sessions, models, tokens, history, and voice."""

    def __init__(
        self,
        provider_id: str = "gemini_sdk",
        model: str | None = None,
        history_path: Path = HISTORY_PATH,
    ) -> None:
        if provider_id not in PROVIDERS:
            raise ValueError(f"Unknown provider: {provider_id}")
        self.provider_id = provider_id
        self.model = model or PROVIDERS[provider_id]["default_model"]
        self.history_path = history_path
        self.session_id: str | None = None
        self.history: list[dict[str, str]] = []
        self.tokens = {"prompt": 0, "completion": 0, "total": 0}
        self.saved_sessions = self._load_saved_sessions()

    def _load_saved_sessions(self) -> list[dict[str, Any]]:
        if not self.history_path.is_file():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _persist_saved_sessions(self) -> None:
        trimmed = self.saved_sessions[:MAX_SAVED_SESSIONS]
        self.saved_sessions = trimmed
        self.history_path.write_text(
            json.dumps(trimmed, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _save_current_session(self) -> None:
        if not self.history:
            return
        if not self.session_id:
            self.session_id = f"cli_{int(time.time() * 1000)}"
        first_user = next((m["content"] for m in self.history if m.get("role") == "user"), "Chat")
        entry = {
            "id": self.session_id,
            "title": first_user[:90],
            "updated_at": time.time(),
            "provider": self.provider_id,
            "model": self.model,
            "tokens": dict(self.tokens),
            "history": list(self.history),
        }
        self.saved_sessions = [s for s in self.saved_sessions if s.get("id") != self.session_id]
        self.saved_sessions.insert(0, entry)
        self._persist_saved_sessions()

    @property
    def provider_name(self) -> str:
        return str(PROVIDERS[self.provider_id]["name"])

    def print_banner(self) -> None:
        stt = speech_to_text.get_status()
        key_ok = PROVIDERS[self.provider_id]["is_configured"]()
        key_badge = f"{Fore.GREEN}ready" if key_ok else f"{Fore.YELLOW}needs GEMINI_API_KEY"
        stt_badge = (
            f"{Fore.GREEN}ready"
            if stt["available"]
            else f"{Fore.YELLOW}unavailable"
        )
        mic_badge = f"{Fore.GREEN}ready" if stt["server_mic"] else f"{Fore.YELLOW}file-only"

        print(f"\n{Fore.CYAN}{Style.BRIGHT}=== GeminiChat Terminal ===")
        print(
            f"{Fore.WHITE}Provider: {Fore.CYAN}{self.provider_name} ({key_badge}{Fore.CYAN})  "
            f"{Fore.WHITE}| Model: {Fore.MAGENTA}{self.model}"
        )
        print(
            f"{Fore.WHITE}Speech-to-Text: {stt_badge}  "
            f"{Fore.WHITE}| Mic: {mic_badge}  "
            f"{Fore.WHITE}| Saved Chats: {Fore.CYAN}{len(self.saved_sessions)}"
        )
        print(
            f"{Fore.LIGHTBLACK_EX}Commands: /model, /provider, /voice, /audio <path>, "
            "/history, /search <text>, /load <n>, /tokens, /new, /key, /help, /exit\n"
        )

    def print_help(self) -> None:
        print(f"\n{Fore.CYAN}{Style.BRIGHT}Available Commands:")
        cmds = [
            ("/model [n|name]", "List or switch between free Gemini Flash models"),
            ("/provider [sdk|rest]", "Switch backend between Gemini SDK and Gemini REST"),
            ("/voice", "Record from microphone, find spoken words, and ask Gemini"),
            ("/audio <file>", "Transcribe a local audio file and ask Gemini"),
            ("/history", "Show saved previous conversations"),
            ("/search <keyword>", "Search previous prompts and replies"),
            ("/load <n>", "Load conversation #n from history to view & continue"),
            ("/tokens", "Show cumulative session token usage"),
            ("/new  (or /clear)", "Start a fresh conversation"),
            ("/key", "Set or update GEMINI_API_KEY in .env"),
            ("/exit (or /quit)", "Quit the terminal chatbot"),
        ]
        for cmd, desc in cmds:
            print(f"  {Fore.CYAN}{cmd:<22}{Fore.WHITE}{desc}")
        print()

    def ask(self, prompt: str) -> dict[str, Any]:
        """Send a prompt to the active provider, record history and tokens, and return result."""
        provider = PROVIDERS[self.provider_id]
        result = provider["chat"](
            prompt=prompt,
            history=self.history[-16:],
            model=self.model,
        )
        self.history.append({"role": "user", "content": prompt})
        self.history.append({"role": "assistant", "content": result["reply"]})

        usage = result.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        self.tokens["prompt"] += in_tok
        self.tokens["completion"] += out_tok
        self.tokens["total"] += tot_tok
        self._save_current_session()
        return result

    def print_reply(self, result: dict[str, Any]) -> None:
        usage = result.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("completion_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        print(
            f"\n{Fore.CYAN}{Style.BRIGHT}Gemini [{result['model']} · {self.provider_name}]:"
            f"{Style.RESET_ALL}\n{result['reply']}\n"
        )
        print(
            f"{Fore.LIGHTBLACK_EX}[{result['latency_ms']} ms | "
            f"Tokens: In {in_tok}, Out {out_tok}, Total {tot_tok} | "
            f"Session Total: {self.tokens['total']}]\n"
        )

    def handle_model_command(self, arg: str) -> None:
        models: list[str] = PROVIDERS[self.provider_id]["models"]
        if not arg:
            print(f"\n{Fore.CYAN}Working Free Models:")
            for idx, m in enumerate(models, start=1):
                mark = f" {Fore.GREEN}*" if m == self.model else ""
                print(f"  {Fore.WHITE}{idx}. {m}{mark}")
            print(f"{Fore.LIGHTBLACK_EX}Use '/model <number>' or '/model <name>' to switch.\n")
            return

        if arg.isdigit():
            choice = int(arg) - 1
            if 0 <= choice < len(models):
                self.model = models[choice]
                print(f"{Fore.GREEN}Switched model to: {self.model}\n")
                return
        elif arg in models:
            self.model = arg
            print(f"{Fore.GREEN}Switched model to: {self.model}\n")
            return
        print(f"{Fore.RED}Invalid model '{arg}'. Available: {', '.join(models)}\n")

    def handle_provider_command(self, arg: str) -> None:
        cleaned = arg.strip().lower()
        aliases = {
            "sdk": "gemini_sdk",
            "gemini_sdk": "gemini_sdk",
            "rest": "gemini_rest",
            "gemini_rest": "gemini_rest",
        }
        if not cleaned:
            print(
                f"\n{Fore.CYAN}Providers: {Fore.WHITE}1. sdk (Gemini SDK)  "
                f"2. rest (Gemini REST)\n"
                f"{Fore.LIGHTBLACK_EX}Active: {self.provider_name}. Use '/provider sdk' or '/provider rest'.\n"
            )
            return
        target = aliases.get(cleaned)
        if not target:
            print(f"{Fore.RED}Unknown provider '{arg}'. Use 'sdk' or 'rest'.\n")
            return
        self.provider_id = target
        if self.model not in PROVIDERS[target]["models"]:
            self.model = PROVIDERS[target]["default_model"]
        print(f"{Fore.GREEN}Switched provider to: {self.provider_name} ({self.model})\n")

    def handle_history_command(self, query: str = "") -> None:
        q = query.strip().lower()
        matches: list[tuple[int, dict[str, Any], str]] = []
        for idx, session in enumerate(self.saved_sessions, start=1):
            title = str(session.get("title", "Chat"))
            hist = session.get("history") or []
            snippet = ""
            if q:
                if q in title.lower():
                    snippet = title
                else:
                    hit = next(
                        (m.get("content", "") for m in hist if q in str(m.get("content", "")).lower()),
                        "",
                    )
                    if not hit:
                        continue
                    snippet = hit.replace("\n", " ")[:80]
            matches.append((idx, session, snippet))

        if not matches:
            msg = f"No saved chats matching '{query}'." if q else "No previous search history yet."
            print(f"{Fore.YELLOW}{msg}\n")
            return

        heading = f"Search Results for '{query}':" if q else "Previous Chat History:"
        print(f"\n{Fore.CYAN}{heading}")
        for idx, session, snippet in matches[:20]:
            ts = session.get("updated_at")
            when = datetime.fromtimestamp(ts).strftime("%b %d %H:%M") if ts else ""
            tok = int((session.get("tokens") or {}).get("total") or 0)
            model = session.get("model", "")
            print(
                f"  {Fore.WHITE}{idx}. {session.get('title', 'Chat')} "
                f"{Fore.LIGHTBLACK_EX}[{model} | {tok} tok | {when}]"
            )
            if snippet and snippet != session.get("title"):
                print(f"     {Fore.LIGHTBLACK_EX}-> {snippet}")
        print(f"{Fore.LIGHTBLACK_EX}Use '/load <number>' to restore a conversation.\n")

    def handle_load_command(self, arg: str) -> None:
        if not arg.isdigit():
            print(f"{Fore.YELLOW}Usage: /load <number> (run /history first)\n")
            return
        idx = int(arg) - 1
        if not (0 <= idx < len(self.saved_sessions)):
            print(f"{Fore.RED}History #{arg} not found.\n")
            return
        chosen = self.saved_sessions[idx]
        self.session_id = chosen.get("id")
        self.history = [dict(m) for m in (chosen.get("history") or [])]
        tok = chosen.get("tokens") or {}
        self.tokens = {
            "prompt": int(tok.get("prompt") or 0),
            "completion": int(tok.get("completion") or 0),
            "total": int(tok.get("total") or 0),
        }
        if chosen.get("provider") in PROVIDERS:
            self.provider_id = chosen["provider"]
        if chosen.get("model"):
            self.model = chosen["model"]

        print(f"\n{Fore.GREEN}Loaded conversation: {chosen.get('title', 'Chat')}")
        for msg in self.history:
            role_label = f"{Fore.GREEN}You" if msg.get("role") == "user" else f"{Fore.CYAN}Gemini"
            print(f"{role_label}: {Fore.WHITE}{msg.get('content', '')}")
        print()

    def handle_voice_command(self) -> None:
        if not speech_to_text.get_status()["server_mic"]:
            print(
                f"{Fore.YELLOW}Live terminal mic capture requires 'sounddevice' and 'numpy'.\n"
                f"{Fore.LIGHTBLACK_EX}Run with system Python ('python main.py') or use '/audio <path.wav>'.\n"
            )
            return

        print(f"{Fore.CYAN}Starting microphone... Speak now, then press Enter to stop & ask.")
        info = speech_to_text.start_mic_recording()
        print(f"{Fore.GREEN}Listening on {info['device']}... (press Enter when done)")
        input()
        print(f"{Fore.LIGHTBLACK_EX}Finding words in your speech...")
        stt_res = speech_to_text.stop_mic_recording()
        spoken = (stt_res.get("text") or "").strip()
        if not spoken:
            print(f"{Fore.YELLOW}No intelligible words were detected in the recording.\n")
            return
        print(
            f"{Fore.GREEN}You (voice · {stt_res['model']} · {stt_res['latency_ms']} ms): "
            f"{Fore.WHITE}{spoken}"
        )
        result = self.ask(spoken)
        self.print_reply(result)

    def handle_audio_command(self, path_arg: str) -> None:
        cleaned = path_arg.strip().strip('"').strip("'")
        if not cleaned:
            print(f"{Fore.YELLOW}Usage: /audio <path-to-audio-file>\n")
            return
        audio_path = Path(cleaned)
        if not audio_path.is_file():
            print(f"{Fore.RED}Audio file not found: {audio_path}\n")
            return

        print(f"{Fore.LIGHTBLACK_EX}Transcribing {audio_path.name}...")
        stt_res = speech_to_text.transcribe_audio(audio_path.read_bytes(), filename=audio_path.name)
        spoken = (stt_res.get("text") or "").strip()
        if not spoken:
            print(f"{Fore.YELLOW}No intelligible words were detected in {audio_path.name}.\n")
            return
        print(
            f"{Fore.GREEN}Transcript ({stt_res['model']} · {stt_res['latency_ms']} ms): "
            f"{Fore.WHITE}{spoken}"
        )
        result = self.ask(spoken)
        self.print_reply(result)

    def handle_key_command(self) -> None:
        new_key = input("Enter GEMINI_API_KEY (leave blank to cancel): ").strip()
        if not new_key:
            print(f"{Fore.LIGHTBLACK_EX}Cancelled.\n")
            return
        os.environ["GEMINI_API_KEY"] = new_key
        save = input("Save to .env file? [Y/n]: ").strip().lower()
        if save in {"", "y", "yes"}:
            set_key(str(ENV_PATH), "GEMINI_API_KEY", new_key, quote_mode="never")
            print(f"{Fore.GREEN}Saved GEMINI_API_KEY to .env.\n")
        else:
            print(f"{Fore.GREEN}Updated GEMINI_API_KEY for this terminal session.\n")

    def dispatch_command(self, line: str) -> bool:
        """Execute a slash command; return False if the user wants to exit."""
        parts = line.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/exit", "/quit", "exit", "quit"}:
            print(f"{Fore.CYAN}Goodbye!")
            return False
        if cmd in {"/help", "/?"}:
            self.print_help()
        elif cmd in {"/model", "/models"}:
            self.handle_model_command(arg)
        elif cmd in {"/provider", "/backend"}:
            self.handle_provider_command(arg)
        elif cmd == "/tokens":
            print(
                f"\n{Fore.CYAN}Session Tokens: {Fore.WHITE}In {self.tokens['prompt']} | "
                f"Out {self.tokens['completion']} | Total {self.tokens['total']}\n"
            )
        elif cmd == "/history":
            self.handle_history_command()
        elif cmd == "/search":
            self.handle_history_command(arg)
        elif cmd == "/load":
            self.handle_load_command(arg)
        elif cmd in {"/new", "/clear"}:
            self.session_id = None
            self.history = []
            self.tokens = {"prompt": 0, "completion": 0, "total": 0}
            print(f"{Fore.GREEN}Started a fresh conversation.\n")
        elif cmd == "/voice":
            self.handle_voice_command()
        elif cmd == "/audio":
            self.handle_audio_command(arg)
        elif cmd == "/key":
            self.handle_key_command()
        else:
            print(f"{Fore.YELLOW}Unknown command '{cmd}'. Type /help for available commands.\n")
        return True

    def run_interactive(self) -> None:
        """Start the interactive terminal chat loop."""
        self.print_banner()
        while True:
            try:
                user_input = input(f"{Fore.GREEN}{Style.BRIGHT}You > {Style.RESET_ALL}").strip()
            except (EOFError, KeyboardInterrupt):
                print(f"\n{Fore.CYAN}Goodbye!")
                break

            if not user_input:
                continue

            try:
                if user_input.startswith("/") or user_input.lower() in {"exit", "quit"}:
                    if not self.dispatch_command(user_input):
                        break
                    continue

                print(f"{Fore.LIGHTBLACK_EX}Thinking...", end="\r", flush=True)
                result = self.ask(user_input)
                print(" " * 20, end="\r", flush=True)
                self.print_reply(result)
            except KeyboardInterrupt:
                print(f"\n{Fore.YELLOW}Cancelled.\n")
            except Exception as exc:
                print(f"\n{Fore.RED}Error: {exc}\n")


def main() -> None:
    """Parse CLI flags and launch the terminal chatbot."""
    colorama_init(autoreset=True)
    parser = argparse.ArgumentParser(description="GeminiChat — Terminal Chatbot")
    parser.add_argument(
        "--provider",
        choices=["sdk", "rest", "gemini_sdk", "gemini_rest"],
        default="gemini_sdk",
        help="Backend provider (default: sdk)",
    )
    parser.add_argument("--model", default=None, help="Gemini Flash model ID")
    parser.add_argument("-p", "--ask", default=None, help="Send one prompt and exit")
    args = parser.parse_args()

    provider_map = {
        "sdk": "gemini_sdk",
        "gemini_sdk": "gemini_sdk",
        "rest": "gemini_rest",
        "gemini_rest": "gemini_rest",
    }
    bot = TerminalChatbot(provider_id=provider_map[args.provider], model=args.model)

    if args.ask:
        result = bot.ask(args.ask)
        bot.print_reply(result)
        return

    bot.run_interactive()


if __name__ == "__main__":
    main()
