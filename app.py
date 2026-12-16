"""
Folio — real-world RAG & live web assistant (Streamlit + OpenAI/Groq/OpenRouter)

Install:
    pip install streamlit openai groq pypdf scikit-learn numpy requests beautifulsoup4 pillow selenium

Run:
    streamlit run app.py

API key (first match wins):
    Sidebar field, Streamlit secrets, or environment variables.
    Supports OpenAI (OPENAI_API_KEY / sk-...), Groq (GROQ_API_KEY / gsk_...),
    and OpenRouter (OPENROUTER_API_KEY / sk-or-...).

Live answer sources (used when documents don't contain the answer):
    system clock + IANA timezones, Open-Meteo weather, gold/silver rate pages,
    Bing + Wikipedia + optional headless Chrome, and verified image search.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import urllib.parse
from dataclasses import asdict, dataclass
from typing import Generator, Iterable

import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from web_tools import (
    WebSource,
    clean_image_query,
    current_time_context,
    fetch_live_web,
    fetch_verified_image_bytes,
    live_rate_sources,
    live_time_source,
    live_weather_source,
    search_images,
)

# ---------------------------------------------------------------------------
# Design plan (frontend-design skill)
# Product: a research desk for asking questions against uploaded sources,
#          with automatic live web & image retrieval when needed.
# Audience: analysts, students, and everyday users who need cited answers.
# Color (Color Hunt): forest #546B41, sage #99AD7A, sand #DCCCAC, cream #FFF8EC.
# Type: Source Sans 3 (UI) + Source Serif 4 (retrieved passages).
# Layout: left corpus drawer, left-aligned reading column, citations as the
#         one loud element. Quiet chrome. Motion only on retrieve/generate.
# Copy: sentence case, specific verbs, empty states that tell the next action.
# ---------------------------------------------------------------------------

PAGE_TITLE = "Folio"
OPENAI_MODELS = [
    "gpt-4.1-mini",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4o",
]
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "qwen/qwen3-32b",
    "moonshotai/kimi-k2-instruct",
    "openai/gpt-oss-120b",
]
OPENROUTER_MODELS = [
    "openai/gpt-4o-mini",
    "meta-llama/llama-3.3-70b-instruct",
    "openrouter/auto",
    "openai/gpt-4.1-mini",
    "deepseek/deepseek-chat",
    "anthropic/claude-haiku-4.5",
]
SEARCH_MODES = [
    "Auto (Documents → Live Web)",
    "Documents only",
    "Live Web only",
]
BROWSER_MODES = {
    "Fast HTTP + Chrome fallback": "auto",
    "Headless Chrome (Selenium)": "browser",
}
ALLOWED_EXT = {".pdf", ".txt", ".md", ".csv", ".json", ".py", ".log"}
SYSTEM_PROMPT = (
    "You are Folio, a helpful real-world AI research assistant. "
    "You can answer from uploaded documents, live web pages retrieved for the user, "
    "live clock/weather/rate data provided in the prompt, and general reasoning. "
    "When retrieved document passages or live web passages are provided, base factual claims "
    "on them and cite source filenames or source titles/URLs. "
    "When live passages contain a current time, weather reading, or gold/silver rate, "
    "state that exact live figure clearly and mention the source and observation date/time. "
    "When verified images are displayed alongside your reply, acknowledge and briefly describe "
    "the subject without claiming you cannot show images. "
    "Do not invent citations or fabricate live figures. "
    "Write in clear professional prose. Do not use emoji."
)


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    index: int
    url: str = ""


def load_css() -> str:
    return """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,300;1,400&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap');

      :root {
        --forest: #546B41;
        --sage: #99AD7A;
        --sand: #DCCCAC;
        --cream: #FFF8EC;
        --canvas: #FFF8EC;
        --paper: #E8EFDC;
        --ink: #1A2614;
        --muted: #3A492E;
        --rule: #DCCCAC;
        --prussian: #546B41;
        --prussian-deep: #2E3F21;
        --passage: #E4ECD4;
        --brass: #99AD7A;
        --danger: #8B2E2E;
        --danger-bg: #F4E4D8;
        --ok: #546B41;
        --radius: 10px;
        --font-ui: "Source Sans 3", "Segoe UI", sans-serif;
        --font-doc: "Source Serif 4", Georgia, serif;
      }

      html, body, .stApp, [data-testid="stAppViewContainer"],
      [data-testid="stAppViewContainer"] > .main, .stMain, section.main {
        background: var(--canvas) !important;
        color: var(--ink) !important;
        font-family: var(--font-ui);
        color-scheme: light;
      }

      html, .stApp {
        --primary-color: #546B41;
        --background-color: #FFF8EC;
        --secondary-background-color: #DCCCAC;
        --text-color: #2A3722;
      }

      [data-testid="stHeader"] { background: transparent !important; }
      [data-testid="stBottom"],
      [data-testid="stBottom"] > div,
      [data-testid="stBottomBlockContainer"] {
        background: var(--canvas) !important;
      }

      [data-testid="stChatInput"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
      }
      [data-testid="stChatInput"] > div {
        background: var(--passage) !important;
        border: 2px solid var(--forest) !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 10px rgba(26, 38, 20, 0.1) !important;
        min-height: 64px !important;
        display: flex !important;
        align-items: center !important;
        padding: 0.45rem 0.7rem !important;
        transition: border-color 140ms ease, box-shadow 140ms ease;
      }
      [data-testid="stChatInput"] > div:focus-within {
        border-color: var(--prussian-deep) !important;
        box-shadow: 0 4px 14px rgba(84, 107, 65, 0.22) !important;
      }
      [data-testid="stChatInput"] > div > div,
      [data-testid="stChatInput"] [data-baseweb="textarea"],
      [data-testid="stChatInput"] [data-baseweb="base-input"],
      [data-testid="stChatInput"] textarea,
      [data-testid="stChatInputTextArea"] {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: var(--ink) !important;
        caret-color: var(--forest) !important;
        font-family: var(--font-ui) !important;
        font-size: 1.05rem !important;
        line-height: 1.5 !important;
      }
      [data-testid="stChatInput"] textarea,
      [data-testid="stChatInputTextArea"] {
        min-height: 44px !important;
        padding: 0.5rem 0.35rem !important;
        font-weight: 500 !important;
      }
      [data-testid="stChatInput"] textarea::placeholder,
      [data-testid="stChatInputTextArea"]::placeholder {
        color: #2B3B20 !important;
        font-weight: 500 !important;
        opacity: 0.92 !important;
      }
      [data-testid="stChatInputSubmitButton"],
      [data-testid="stChatInputStopButton"] {
        background: var(--forest) !important;
        color: var(--cream) !important;
        border: none !important;
        border-radius: 10px !important;
        min-width: 40px !important;
        height: 40px !important;
        transition: background-color 120ms ease, opacity 120ms ease;
      }
      [data-testid="stChatInputSubmitButton"]:hover:not(:disabled),
      [data-testid="stChatInputStopButton"]:hover:not(:disabled) {
        background: var(--prussian-deep) !important;
        color: var(--cream) !important;
      }
      [data-testid="stChatInputSubmitButton"]:disabled {
        background: #B9CBA0 !important;
        color: var(--ink) !important;
        opacity: 1 !important;
      }
      #MainMenu { visibility: hidden; }
      footer { visibility: hidden; }

      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 6rem;
        max-width: 1120px;
      }

      [data-testid="stSidebar"],
      [data-testid="stSidebar"] > div:first-child,
      [data-testid="stSidebarContent"] {
        background: var(--sand) !important;
        border-right: 1px solid #c9b896;
      }
      [data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
      }

      h1, h2, h3, h4 {
        font-family: var(--font-ui);
        font-weight: 800 !important;
        letter-spacing: -0.02em;
        text-wrap: balance;
        color: var(--ink);
      }

      p, li {
        color: var(--ink);
        font-weight: 400;
      }
      label, strong, b {
        color: var(--ink);
        font-weight: 700;
      }

      .folio-masthead {
        display: grid;
        grid-template-columns: 1fr auto;
        gap: 1rem;
        align-items: end;
        border-bottom: 1px solid var(--rule);
        padding-bottom: 1.15rem;
        margin-bottom: 1.35rem;
      }
      .folio-wordmark {
        font-size: 2.05rem;
        font-weight: 800 !important;
        line-height: 1.1;
        margin: 0;
      }
      .folio-lede {
        margin: 0.4rem 0 0;
        color: var(--muted);
        max-width: 52ch;
        font-weight: 400 !important;
        line-height: 1.5;
      }
      .folio-meta {
        text-align: right;
        font-variant-numeric: tabular-nums;
        color: var(--muted);
        font-size: 0.92rem;
        font-weight: 400;
        line-height: 1.5;
      }
      .folio-meta strong {
        display: block;
        color: var(--ink);
        font-weight: 700;
      }

      .folio-empty {
        background: var(--passage);
        border: 1.5px solid var(--sage);
        border-radius: var(--radius);
        padding: 1.75rem 1.85rem;
        min-height: 155px;
        max-width: 64ch;
        display: flex;
        flex-direction: column;
        justify-content: center;
      }
      .folio-empty h3 {
        margin: 0 0 0.5rem;
        font-size: 1.28rem;
        font-weight: 800 !important;
        color: var(--ink);
      }
      .folio-empty p {
        margin: 0;
        color: var(--ink);
        font-weight: 400 !important;
        font-size: 1.04rem;
        line-height: 1.6;
      }

      .folio-source-badge {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 700;
        color: var(--forest);
        background: var(--passage);
        border: 1px solid var(--sage);
        border-radius: 999px;
        padding: 0.14rem 0.65rem;
        margin-bottom: 0.45rem;
      }

      .folio-cite {
        background: var(--passage);
        border-left: 3px solid var(--prussian);
        padding: 0.85rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.45rem 0;
      }
      .folio-cite .src {
        font-size: 0.82rem;
        font-weight: 700;
        color: var(--prussian);
        margin-bottom: 0.3rem;
      }
      .folio-cite .src a {
        color: var(--prussian-deep);
        text-decoration: underline;
        text-underline-offset: 2px;
      }
      .folio-cite .body {
        font-family: var(--font-doc);
        font-size: 0.95rem;
        font-weight: 400;
        line-height: 1.55;
        color: var(--ink);
        display: -webkit-box;
        -webkit-line-clamp: 5;
        -webkit-box-orient: vertical;
        overflow: hidden;
        overflow-wrap: anywhere;
      }

      .folio-banner {
        border-radius: var(--radius);
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        border: 1px solid var(--rule);
        background: var(--paper);
        color: var(--ink);
        font-weight: 400;
        line-height: 1.5;
      }
      .folio-banner strong.folio-banner-head {
        display: block;
        font-weight: 800;
        font-size: 1rem;
        color: var(--ink);
        margin-bottom: 0.25rem;
      }
      .folio-banner.warn {
        background: var(--danger-bg);
        border-color: #E3C4C4;
        color: var(--danger);
      }
      .folio-banner.ok {
        border-color: var(--sage);
        background: var(--passage);
        color: var(--ink);
      }

      [data-testid="stImage"] img {
        border-radius: 10px;
        border: 1px solid var(--rule);
      }

      .stChatMessage {
        background: transparent !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
      }
      [data-testid="stChatMessage"] {
        max-width: 72ch;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        margin-left: auto;
      }

      .stButton > button[data-testid="stBaseButton-primary"],
      button[kind="primary"],
      button[data-testid="stBaseButton-primary"] {
        background: var(--forest) !important;
        color: var(--cream) !important;
        border: 1px solid var(--prussian-deep) !important;
        border-radius: 8px;
        font-weight: 600;
        font-family: var(--font-ui);
        transition: background-color 120ms ease, border-color 120ms ease;
      }
      .stButton > button[data-testid="stBaseButton-primary"] p,
      button[kind="primary"] p,
      button[data-testid="stBaseButton-primary"] p {
        color: var(--cream) !important;
      }
      .stButton > button[data-testid="stBaseButton-primary"]:hover,
      button[kind="primary"]:hover,
      button[data-testid="stBaseButton-primary"]:hover {
        background: var(--prussian-deep) !important;
        color: var(--cream) !important;
        border-color: var(--prussian-deep) !important;
      }
      div[data-testid="stSlider"] [role="slider"],
      .stSlider [role="slider"] {
        background-color: var(--forest) !important;
      }
      div[data-baseweb="slider"] div[role="progressbar"] {
        background-color: var(--sage) !important;
      }
      .stButton > button:focus-visible {
        outline: 2px solid var(--sage);
        outline-offset: 2px;
      }
      button[kind="secondary"],
      button[data-testid="stBaseButton-secondary"] {
        background: var(--passage) !important;
        color: var(--ink) !important;
        border: 1px solid var(--forest) !important;
        border-radius: 8px;
        font-weight: 600;
      }
      button[kind="secondary"] p,
      button[data-testid="stBaseButton-secondary"] p {
        color: var(--ink) !important;
      }

      .stTextInput input, .stTextArea textarea, .stSelectbox [data-baseweb="select"] {
        border-radius: 8px;
      }
      [data-testid="stSidebar"] [data-baseweb="input"] > div,
      [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: var(--passage) !important;
        border-color: var(--forest) !important;
        color: var(--ink) !important;
        border-radius: 8px !important;
      }

      [data-testid="stFileUploader"] {
        background: var(--passage) !important;
        border: 1px dashed var(--forest);
        border-radius: var(--radius);
        padding: 0.4rem;
      }
      [data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
        border: none !important;
      }

      @media (prefers-reduced-motion: reduce) {
        * {
          animation: none !important;
          transition: none !important;
        }
      }

      @media (max-width: 768px) {
        .folio-masthead {
          grid-template-columns: 1fr;
        }
        .folio-meta { text-align: left; }
      }
    </style>
    """


def resolve_api_key(manual: str) -> str:
    if manual and manual.strip():
        return manual.strip()
    for name in ("OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        try:
            secret = st.secrets[name]
            if secret:
                return str(secret).strip()
        except Exception:
            pass
    for name in ("OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def detect_provider(api_key: str) -> str:
    key = (api_key or "").strip()
    if key.startswith("sk-or-"):
        return "openrouter"
    if key.startswith("gsk_"):
        return "groq"
    if key.startswith("sk-"):
        return "openai"
    # Unknown/custom keys: check which configured secret exists.
    try:
        if st.secrets.get("OPENAI_API_KEY"):
            return "openai"
        if st.secrets.get("OPENROUTER_API_KEY") and not st.secrets.get("GROQ_API_KEY"):
            return "openrouter"
    except Exception:
        pass
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("GROQ_API_KEY"):
        return "openrouter"
    return "groq"


def get_llm_client(api_key: str, provider: str):
    if not api_key:
        return None
    if provider in {"openai", "openrouter"}:
        try:
            from openai import OpenAI
        except ImportError:
            st.session_state.last_error = "The openai package is missing. Install it with pip install openai."
            return None
        try:
            if provider == "openrouter":
                return OpenAI(
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1",
                    default_headers={
                        "HTTP-Referer": "https://localhost",
                        "X-Title": "Folio",
                    },
                )
            return OpenAI(api_key=api_key)
        except Exception as exc:
            label = "OpenRouter" if provider == "openrouter" else "OpenAI"
            st.session_state.last_error = f"Could not start the {label} client. {exc}"
            return None
    try:
        from groq import Groq
    except ImportError:
        st.session_state.last_error = "The groq package is missing. Install it with pip install groq."
        return None
    try:
        return Groq(api_key=api_key)
    except Exception as exc:
        st.session_state.last_error = f"Could not start the Groq client. {exc}"
        return None


def _configured_key(name: str) -> str:
    try:
        secret = st.secrets[name]
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    return os.environ.get(name, "").strip()


FALLBACK_MODELS = {
    "openrouter": "openai/gpt-4o-mini",
    "openai": "gpt-4.1-mini",
    "groq": "llama-3.3-70b-versatile",
}


def get_fallback_llm(primary_provider: str, primary_key: str):
    """Return (provider, client, model) for a configured backup provider, or None."""
    for name, prov in (
        ("OPENROUTER_API_KEY", "openrouter"),
        ("GROQ_API_KEY", "groq"),
        ("OPENAI_API_KEY", "openai"),
    ):
        key = _configured_key(name)
        if not key or key == primary_key or prov == primary_provider:
            continue
        client = get_llm_client(key, prov)
        if client is not None:
            return prov, client, FALLBACK_MODELS[prov]
    return None


def read_pdf(data: bytes, name: str) -> list[tuple[str, int]]:
    try:
        from pypdf import PdfReader
    except ImportError:
        st.session_state.last_error = "Install pypdf to index PDF files: pip install pypdf"
        return []
    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[str, int]] = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                continue
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append((text, i))
        if not pages:
            st.session_state.last_error = (
                f"{name} has no extractable text. It may be a scanned image PDF."
            )
        return pages
    except Exception as exc:
        st.session_state.last_error = f"Could not read {name}. {exc}"
        return []


def read_text_file(data: bytes, name: str) -> list[tuple[str, int]]:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            text = ""
    else:
        st.warning(f"{name} could not be decoded as text.")
        return []
    text = text.strip()
    return [(text, 1)] if text else []


def extract_pages(uploaded) -> list[tuple[str, int]]:
    name = uploaded.name
    ext = os.path.splitext(name)[1].lower()
    data = uploaded.getvalue()
    if ext == ".pdf":
        return read_pdf(data, name)
    if ext in ALLOWED_EXT:
        return read_text_file(data, name)
    return []


def chunk_pages(
    pages: Iterable[tuple[str, int]],
    source: str,
    size: int = 900,
    overlap: int = 150,
    start_index: int = 0,
    url: str = "",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    size = max(1, int(size))
    # Overlap of half the chunk size or more would advance by very few characters
    # per step (and blow up the chunk count), so cap it.
    overlap = max(0, min(int(overlap), size // 2))
    idx = start_index
    for text, page in pages:
        if len(text) <= size:
            chunks.append(Chunk(text=text, source=source, page=page, index=idx, url=url))
            idx += 1
            continue
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(text=piece, source=source, page=page, index=idx, url=url))
                idx += 1
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def file_fingerprint(files) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(str(len(f.getvalue())).encode())
    return h.hexdigest()


def build_index(files, chunk_size: int, overlap: int) -> tuple[list[Chunk], TfidfVectorizer | None, np.ndarray | None]:
    chunks: list[Chunk] = []
    try:
        for f in files:
            ext = os.path.splitext(f.name)[1].lower()
            if ext not in ALLOWED_EXT:
                st.session_state.last_error = (
                    f"Skipped {f.name}: use PDF, TXT, MD, CSV, JSON, PY, or LOG."
                )
                continue
            pages = extract_pages(f)
            chunks.extend(
                chunk_pages(pages, f.name, size=chunk_size, overlap=overlap, start_index=len(chunks))
            )
        if not chunks:
            st.session_state.last_error = "No text was extracted. Add a file that contains selectable text."
            return [], None, None
        vectorizer = TfidfVectorizer(
            max_features=24000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform([c.text for c in chunks])
        st.session_state.last_error = ""
        return chunks, vectorizer, matrix
    except Exception as exc:
        st.session_state.last_error = f"Indexing failed. {exc}"
        return [], None, None


def retrieve(
    query: str,
    chunks: list[Chunk],
    vectorizer: TfidfVectorizer | None,
    matrix,
    k: int,
) -> list[tuple[Chunk, float]]:
    if not chunks or vectorizer is None or matrix is None:
        return []
    try:
        q = vectorizer.transform([query])
        scores = cosine_similarity(q, matrix).flatten()
        k = min(k, len(chunks))
        top = np.argsort(scores)[::-1][:k]
        results: list[tuple[Chunk, float]] = []
        for i in top:
            score = float(scores[i])
            if score <= 0:
                continue
            results.append((chunks[int(i)], score))
        return results
    except Exception as exc:
        st.session_state.last_error = f"Retrieval failed. {exc}"
        return []


def rank_web_sources(query: str, sources: list[WebSource], k: int) -> list[tuple[Chunk, float]]:
    """Chunk live web pages and select the most relevant passages via TF-IDF."""
    web_chunks: list[Chunk] = []
    lead_chunks: list[Chunk] = []
    for src in sources:
        if not src.text:
            continue
        created = chunk_pages(
            [(src.text, 1)],
            source=src.title,
            size=900,
            overlap=150,
            start_index=len(web_chunks),
            url=src.url,
        )
        if created:
            if src.via in {"search", "wikipedia"} or len(lead_chunks) < 2:
                lead_chunks.append(created[0])
            web_chunks.extend(created)

    if not web_chunks:
        return []

    ranked: list[tuple[Chunk, float]] = []
    try:
        vec = TfidfVectorizer(max_features=16000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        mat = vec.fit_transform([c.text for c in web_chunks])
        scores = cosine_similarity(vec.transform([query]), mat).flatten()
        for idx in np.argsort(scores)[::-1][: max(k, 4)]:
            sc = float(scores[idx])
            if sc > 0:
                ranked.append((web_chunks[int(idx)], sc))
    except ValueError:
        pass

    # Always keep instant/Wikipedia lead summaries if TF-IDF missed short numeric lines
    seen_indices = {c.index for c, _ in ranked}
    for lead in lead_chunks:
        if lead.index not in seen_indices:
            ranked.append((lead, 0.25))
            seen_indices.add(lead.index)

    if not ranked:
        ranked = [(c, 0.2) for c in web_chunks[: max(k, 3)]]

    return ranked[: max(k, 4)]


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for chunk, score in hits:
        header = (
            f"[web source: {chunk.source} | url: {chunk.url} | relevance {score:.3f}]"
            if chunk.url
            else f"[source: {chunk.source} | page {chunk.page} | relevance {score:.3f}]"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def render_citations(hits: list[tuple[Chunk, float]], label: str = "Retrieved passages") -> None:
    if not hits:
        return
    st.caption(label)
    for chunk, score in hits:
        if chunk.url:
            domain = urllib.parse.urlparse(chunk.url).netloc or "web"
            src_html = (
                f'<a href="{html.escape(chunk.url)}" target="_blank" '
                f'rel="noopener noreferrer">{html.escape(chunk.source)}</a> '
                f'· {html.escape(domain)} · {score:.2f}'
            )
        else:
            src_html = f"{html.escape(chunk.source)} · page {chunk.page} · {score:.2f}"
        st.markdown(
            f"""
            <div class="folio-cite">
              <div class="src">{src_html}</div>
              <div class="body">{html.escape(chunk.text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_image_bytes(url: str, fallback_url: str, source_url: str) -> bytes | None:
    return fetch_verified_image_bytes(url, fallback_url=fallback_url, referer=source_url)


def render_images(images: list[dict], preloaded: dict[str, bytes] | None = None) -> None:
    if not images:
        return
    cols = st.columns(min(len(images), 2))
    for idx, item in enumerate(images):
        url = item.get("url", "")
        fallback_url = item.get("fallback_url", "")
        source_url = item.get("source_url", "")
        title = item.get("title", "")
        data = (preloaded or {}).get(url) or get_cached_image_bytes(url, fallback_url, source_url)
        if not data:
            continue
        with cols[idx % len(cols)]:
            st.image(data, caption=title[:90] if title else None, width="stretch")
            if source_url:
                domain = urllib.parse.urlparse(source_url).netloc or "source"
                st.caption(f"[Image source ({domain})]({source_url})")


def has_image_intent(prompt: str) -> bool:
    low = prompt.lower().strip()
    if re.search(r"\b(images?|photos?|pics?|pictures?|portraits?|wallpapers?|screenshots?)\b", low):
        return True
    if re.match(r"^(?:\d+[.)]?\s*)?(?:show|display)\s+(?:me\s+)?(?:an?\s+|the\s+)?[a-z]", low):
        if not re.search(r"\b(code|table|list|steps|summary|explain|how|why|difference|time)\b", low):
            return True
    return False


def is_pure_local_time_query(prompt: str) -> bool:
    low = prompt.lower().strip()
    if not re.search(r"\b(time|clock|date|day)\b", low):
        return False
    if re.search(r"\b(now|current|correct|today)\b", low):
        # If asking about another specific city/country, let live web verify its timezone
        if re.search(r"\b(in|at)\s+(?!local|my)\w+", low):
            return False
        return True
    return False


def needs_live_web_heuristic(prompt: str) -> bool:
    low = prompt.lower()
    live_terms = (
        "today", "now", "current", "latest", "live", "rate", "price", "gold",
        "silver", "weather", "forecast", "news", "score", "stock", "exchange",
        "who is", "what is", "where is", "when is", "when was", "capital of",
        "president", "prime minister", "population", "biography", "born",
    )
    return any(re.search(rf"\b{re.escape(t)}\b", low) for t in live_terms)


def _strip_json_fences(raw: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def plan_query(
    client,
    model: str,
    prompt: str,
    doc_hits: list[tuple[Chunk, float]],
    has_docs: bool,
    history: list[dict],
    search_mode: str,
    allow_images: bool,
    now_str: str,
    fallback_client=None,
    fallback_model: str = "",
) -> dict:
    """Decide whether uploaded documents answer the query or whether live web/images are needed."""
    explicit_img = allow_images and has_image_intent(prompt)
    local_time_only = is_pure_local_time_query(prompt)

    if search_mode == "Documents only":
        return {
            "answer_from_docs": bool(doc_hits),
            "needs_web": False,
            "web_query": "",
            "needs_image": False,
            "image_query": "",
        }

    # Heuristic baseline used if LLM planner call is skipped or fails
    plan = {
        "answer_from_docs": bool(doc_hits) and search_mode != "Live Web only" and not explicit_img and not local_time_only,
        "needs_web": (not doc_hits or search_mode == "Live Web only") and not local_time_only and needs_live_web_heuristic(prompt),
        "web_query": prompt.strip(),
        "needs_image": explicit_img,
        "image_query": clean_image_query(prompt) if explicit_img else "",
    }

    if client is None:
        return plan

    doc_excerpt = ""
    if search_mode != "Live Web only" and doc_hits:
        doc_excerpt = "\n\n".join(
            f"[{c.source} p.{c.page} score={s:.2f}] {c.text[:480]}"
            for c, s in doc_hits[:3]
        )

    recent_turns = "\n".join(
        f"{m['role']}: {m['content'][:200]}"
        for m in history[-4:]
        if m.get("role") in {"user", "assistant"}
    )

    router_prompt = (
        f"Current local date & time: {now_str}\n"
        f"Search mode: {search_mode}\n"
        f"Documents indexed: {'yes' if has_docs else 'no'}\n"
        f"Recent conversation:\n{recent_turns or '(none)'}\n\n"
        f"Top retrieved document passages:\n{doc_excerpt or '(none)'}\n\n"
        f"User question: {prompt}\n\n"
        "Return ONLY one JSON object with keys:\n"
        '{"answer_from_docs": bool, "needs_web": bool, "web_query": str, "needs_image": bool, "image_query": str}\n'
        "Rules:\n"
        "1. Set answer_from_docs=true ONLY if Search mode allows documents, document passages are present, "
        "AND those passages directly contain the answer to the user's question (not for live rates, today's news, current time, or image requests).\n"
        "2. If answer_from_docs=false, set needs_web=true whenever live web facts, current prices/rates/weather/news, foreign city times, "
        "or general factual verification would help. Set needs_web=false for pure local current time/date, math/IQ puzzles, coding, or greetings.\n"
        "3. Set needs_image=true if the user asks to show, display, or give an image/photo/picture of something. "
        "Put a clean descriptive subject in image_query (e.g. 'Vijay Tamil actor', 'APJ Abdul Kalam', 'cumulus cloud sky'), resolving pronouns from conversation if needed."
    )

    attempts = [(client, model)]
    if fallback_client is not None:
        attempts.append((fallback_client, fallback_model))
    for idx, (active_client, active_model) in enumerate(attempts):
        try:
            resp = active_client.chat.completions.create(
                model=active_model,
                messages=[
                    {"role": "system", "content": "Output valid JSON only."},
                    {"role": "user", "content": router_prompt},
                ],
                temperature=0.0,
                max_tokens=200,
            )
            raw = resp.choices[0].message.content or ""
            parsed = json.loads(_strip_json_fences(raw))
            plan["answer_from_docs"] = bool(parsed.get("answer_from_docs", False))
            plan["needs_web"] = bool(parsed.get("needs_web", False))
            plan["web_query"] = str(parsed.get("web_query") or prompt).strip()
            plan["needs_image"] = bool(parsed.get("needs_image", False))
            plan["image_query"] = str(parsed.get("image_query") or "").strip()
            if idx > 0:
                st.session_state.used_fallback = True
            break
        except Exception:
            continue

    # Deterministic safety guards
    if search_mode == "Live Web only" or not has_docs or not doc_hits:
        plan["answer_from_docs"] = False

    if not allow_images:
        plan["needs_image"] = False
        plan["image_query"] = ""
    elif explicit_img:
        plan["needs_image"] = True
        if not plan["image_query"]:
            plan["image_query"] = clean_image_query(prompt)

    if plan["needs_image"] and not plan["image_query"]:
        plan["image_query"] = clean_image_query(prompt)

    if local_time_only and not plan["answer_from_docs"]:
        plan["needs_web"] = False
    elif not plan["answer_from_docs"] and needs_live_web_heuristic(prompt) and not plan["needs_web"]:
        plan["needs_web"] = True
        if not plan["web_query"]:
            plan["web_query"] = prompt.strip()

    return plan


def llm_stream(client, model: str, messages: list[dict], temperature: float) -> Generator[str, None, None]:
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for event in stream:
        delta = event.choices[0].delta.content if event.choices else None
        if delta:
            yield delta


def init_state() -> None:
    defaults = {
        "messages": [],
        "chunks": [],
        "vectorizer": None,
        "matrix": None,
        "fingerprint": "",
        "confirm_clear": False,
        "last_error": "",
        "used_fallback": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def chunks_from_state() -> list[Chunk]:
    out: list[Chunk] = []
    for item in st.session_state.chunks:
        if isinstance(item, Chunk):
            out.append(item)
        else:
            out.append(Chunk(**item))
    return out


def persist_chunks(chunks: list[Chunk]) -> None:
    st.session_state.chunks = [asdict(c) for c in chunks]


st.set_page_config(
    page_title=PAGE_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

init_state()
st.markdown(load_css(), unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Corpus")
    st.caption("Upload files to check first before falling back to the live web.")
    uploads = st.file_uploader(
        "Source files",
        type=["pdf", "txt", "md", "csv", "json", "py", "log"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    chunk_size = st.slider("Chunk size", min_value=400, max_value=1600, value=900, step=50)
    overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=150, step=25)
    if overlap > chunk_size // 2:
        st.caption(f"Overlap is capped at {chunk_size // 2} for this chunk size.")
    top_k = st.slider("Passages to retrieve", min_value=2, max_value=10, value=4)

    index_clicked = st.button("Index documents", width="stretch", type="primary")

    st.markdown("### Retrieval")
    search_mode = st.selectbox("Answer source", SEARCH_MODES, index=0)
    browser_label = st.selectbox("Live browser engine", list(BROWSER_MODES.keys()), index=0)
    browser_mode = BROWSER_MODES[browser_label]
    allow_images = st.checkbox("Display web images when requested", value=True)

    st.markdown("### Access")
    api_key_input = st.text_input(
        "OpenAI, Groq, or OpenRouter API key",
        type="password",
        placeholder="sk-…, gsk_…, or sk-or-…",
        help=(
            "Stored only in this browser session. Also reads OPENAI_API_KEY, "
            "GROQ_API_KEY, or OPENROUTER_API_KEY from Streamlit secrets or the environment."
        ),
    )
    api_key = resolve_api_key(api_key_input)
    provider = detect_provider(api_key)
    if provider == "openrouter":
        model_options = OPENROUTER_MODELS
    elif provider == "openai":
        model_options = OPENAI_MODELS
    else:
        model_options = GROQ_MODELS

    st.markdown("### Model")
    provider_label = {"openrouter": "OpenRouter", "openai": "OpenAI", "groq": "Groq"}.get(provider, "Groq")
    model = st.selectbox(
        f"{provider_label} model",
        model_options,
        index=0,
        key=f"model_{provider}",
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
    fallback_info = get_fallback_llm(provider, api_key) if api_key else None
    if fallback_info:
        fallback_display = {"openrouter": "OpenRouter", "openai": "OpenAI", "groq": "Groq"}.get(
            fallback_info[0], fallback_info[0]
        )
        st.caption(
            f"Fallback: {fallback_display} ({fallback_info[2]}) is used automatically "
            "if the selected provider fails or runs out of credits."
        )

    st.markdown("### Session")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.confirm_clear = True
    if st.session_state.confirm_clear:
        st.caption("This removes chat history. The document index stays.")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Confirm clear", width="stretch"):
                st.session_state.messages = []
                st.session_state.confirm_clear = False
                st.rerun()
        with col_b:
            if st.button("Keep history", width="stretch"):
                st.session_state.confirm_clear = False
                st.rerun()

client = get_llm_client(api_key, provider)
if fallback_info:
    fallback_provider, fallback_client, fallback_model = fallback_info
else:
    fallback_provider, fallback_client, fallback_model = "", None, ""

if not uploads and st.session_state.fingerprint:
    st.session_state.chunks = []
    st.session_state.vectorizer = None
    st.session_state.matrix = None
    st.session_state.fingerprint = ""

if uploads and (index_clicked or file_fingerprint(uploads) != st.session_state.fingerprint):
    with st.spinner("Indexing documents…"):
        try:
            chunks, vectorizer, matrix = build_index(uploads, chunk_size, overlap)
            persist_chunks(chunks)
            st.session_state.vectorizer = vectorizer
            st.session_state.matrix = matrix
            st.session_state.fingerprint = file_fingerprint(uploads)
        except Exception as exc:
            st.session_state.last_error = f"Indexing failed. {exc}"

chunks = chunks_from_state()
sources = sorted({c.source for c in chunks})

if st.session_state.last_error:
    st.markdown(
        f"<div class='folio-banner warn'>{html.escape(st.session_state.last_error)}</div>",
        unsafe_allow_html=True,
    )

left, right = st.columns([0.72, 0.28], gap="large")
with left:
    st.markdown(
        f"""
        <div class="folio-masthead">
          <div>
            <p class="folio-wordmark">{PAGE_TITLE}</p>
            <p class="folio-lede">Checks your uploaded documents first. When the answer isn't there—or no files are loaded—Folio retrieves live answers and images from the web.</p>
          </div>
          <div class="folio-meta">
            <strong>{len(chunks):,} passages</strong>
            {len(sources)} source file{"s" if len(sources) != 1 else ""} indexed
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    if not api_key:
        st.markdown(
            "<div class='folio-banner warn'><strong class='folio-banner-head'>API key required</strong>Add an OpenAI key (OPENAI_API_KEY), Groq key (GROQ_API_KEY), or OpenRouter key (OPENROUTER_API_KEY) in secrets, the environment, or the sidebar before sending a question.</div>",
            unsafe_allow_html=True,
        )
    elif not chunks:
        st.markdown(
            "<div class='folio-banner ok'><strong class='folio-banner-head'>Live web mode ready</strong>Ask anything directly, or upload files in the sidebar to search documents first.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='folio-banner ok'><strong class='folio-banner-head'>Documents indexed</strong>Questions check your files first, then fall back to live web & images.</div>",
            unsafe_allow_html=True,
        )

if not st.session_state.messages:
    st.markdown(
        """
        <div class="folio-empty">
          <h3>Ask anything — with or without documents</h3>
          <p>Upload PDFs or text files to answer from your database first. If your documents don't contain the answer—or no files are uploaded—Folio searches the live web, checks current time, answers IQ questions, and displays requested images.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

for message in st.session_state.messages:
    role = message["role"]
    with st.chat_message(role):
        if role == "assistant" and message.get("source_badge"):
            st.markdown(
                f"<div class='folio-source-badge'>{html.escape(message['source_badge'])}</div>",
                unsafe_allow_html=True,
            )
        st.markdown(message["content"])
        if role == "assistant" and message.get("images"):
            render_images(message["images"])
        if role == "assistant" and message.get("hits"):
            hits = []
            for item in message["hits"]:
                chunk = Chunk(**item["chunk"]) if isinstance(item.get("chunk"), dict) else item["chunk"]
                hits.append((chunk, item["score"]))
            cite_label = "Live web sources" if any(c.url for c, _ in hits) else "Retrieved document passages"
            render_citations(hits, label=cite_label)

prompt = st.chat_input("Ask a question, check live rates/time, or request an image…")

if prompt:
    if not client and not (allow_images and has_image_intent(prompt)):
        st.session_state.last_error = (
            "Add an OpenAI, Groq, or OpenRouter API key in the sidebar, then send the question again."
        )
        st.rerun()

    st.session_state.last_error = ""
    st.session_state.used_fallback = False
    now_str = current_time_context()
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if m.get("role") in {"user", "assistant"}
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    has_docs = bool(chunks)
    doc_hits: list[tuple[Chunk, float]] = []
    if has_docs and search_mode != "Live Web only":
        doc_hits = retrieve(prompt, chunks, st.session_state.vectorizer, st.session_state.matrix, top_k)

    plan = plan_query(
        client=client,
        model=model,
        prompt=prompt,
        doc_hits=doc_hits,
        has_docs=has_docs,
        history=history,
        search_mode=search_mode,
        allow_images=allow_images,
        now_str=now_str,
        fallback_client=fallback_client,
        fallback_model=fallback_model,
    )

    if st.session_state.used_fallback and fallback_client is not None:
        client, model = fallback_client, fallback_model

    if search_mode == "Documents only" and not doc_hits:
        answer = (
            "No matching passages were found in your uploaded documents. "
            "Switch Answer source to Auto (Documents → Live Web) in the sidebar to retrieve live answers from the web."
        )
        with st.chat_message("assistant"):
            st.markdown("<div class='folio-source-badge'>Documents only</div>", unsafe_allow_html=True)
            st.markdown(answer)
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "hits": [],
                "images": [],
                "source_badge": "Documents only",
            }
        )
        st.stop()

    active_hits: list[tuple[Chunk, float]] = []
    img_results = []
    preloaded_img_bytes: dict[str, bytes] = {}
    badge_parts: list[str] = []

    if plan["answer_from_docs"] and doc_hits:
        active_hits = doc_hits
        badge_parts.append("From uploaded documents")
    else:
        if has_docs and search_mode == "Auto (Documents → Live Web)":
            prefix = "Checked documents (no answer) → "
        else:
            prefix = ""

        # Deterministic live sources: clock/timezone, weather API, gold/silver rate pages.
        # These always win over generic web search when the question matches.
        direct_sources: list[WebSource] = []
        direct_intent = bool(
            re.search(
                r"\b(gold|silver|weather|temperature|forecast|rainfall|rain|humidity|sunrise|sunset|time|clock|date)\b",
                prompt,
                re.I,
            )
        )
        if direct_intent:
            with st.spinner("Fetching live data…"):
                rate_sources = live_rate_sources(prompt)
                if rate_sources:
                    direct_sources.extend(rate_sources)
                else:
                    for src in (live_time_source(prompt), live_weather_source(prompt)):
                        if src is not None:
                            direct_sources.append(src)

        if direct_sources:
            active_hits = rank_web_sources(prompt, direct_sources, top_k)
            if not active_hits:
                active_hits = [
                    (Chunk(text=s.text, source=s.title, page=1, index=i, url=s.url), 1.0)
                    for i, s in enumerate(direct_sources)
                ]
            via_set = {s.via for s in direct_sources}
            if "rate" in via_set:
                badge_parts.append(f"{prefix}Live rate lookup")
            elif "weather" in via_set:
                badge_parts.append(f"{prefix}Live weather")
            elif "clock" in via_set:
                badge_parts.append(f"{prefix}Live clock")
            else:
                badge_parts.append(f"{prefix}Live web retrieval")
        elif plan["needs_web"]:
            with st.spinner("Searching live web and reading pages…"):
                web_sources = fetch_live_web(
                    plan["web_query"] or prompt,
                    browser_mode=browser_mode,
                    max_pages=3,
                )
            active_hits = rank_web_sources(prompt, web_sources, top_k)
            if active_hits:
                badge_parts.append(f"{prefix}Live web retrieval")
            else:
                badge_parts.append(f"{prefix}Live clock & reasoning")
        elif not plan["needs_image"]:
            badge_parts.append(f"{prefix}Live clock & reasoning")

    if plan["needs_image"]:
        with st.spinner("Fetching verified images…"):
            img_results, preloaded_img_bytes = search_images(plan["image_query"] or prompt, max_images=2)
        if img_results:
            badge_parts.append("Live images")

    if st.session_state.used_fallback and fallback_provider:
        fallback_label = {"openrouter": "OpenRouter", "openai": "OpenAI", "groq": "Groq"}.get(
            fallback_provider, fallback_provider.title()
        )
        badge_parts.append(f"{fallback_label} fallback")

    source_badge = " · ".join(badge_parts) if badge_parts else "Assistant"
    image_dicts = [asdict(img) for img in img_results]

    with st.chat_message("assistant"):
        st.markdown(
            f"<div class='folio-source-badge'>{html.escape(source_badge)}</div>",
            unsafe_allow_html=True,
        )

        if not client:
            if img_results:
                answer = f"Showing retrieved images for **{plan['image_query']}**. Add an OpenAI, Groq, or OpenRouter API key in the sidebar for full conversational answers."
            else:
                answer = "Could not find matching images. Add an OpenAI, Groq, or OpenRouter API key in the sidebar for conversational answers."
            st.markdown(answer)
            render_images(image_dicts, preloaded=preloaded_img_bytes)
        else:
            context = format_context(active_hits)
            img_note = ""
            if img_results:
                img_desc = "; ".join(f"{im.title} ({im.source_url or im.url})" for im in img_results)
                img_note = (
                    f"\n\nVerified images displayed to the user right below your reply: {img_desc}. "
                    "Briefly acknowledge or identify what the displayed image(s) show."
                )

            if active_hits and plan["answer_from_docs"]:
                user_payload = (
                    f"Current local date & time: {now_str}\n\n"
                    f"Question:\n{prompt}\n\n"
                    f"Retrieved document passages:\n{context}\n\n"
                    "Write a clear answer grounded in the document passages and cite filenames."
                    f"{img_note}"
                )
            elif active_hits:
                user_payload = (
                    f"Current local date & time: {now_str}\n\n"
                    f"Question:\n{prompt}\n\n"
                    f"Retrieved live web passages:\n{context}\n\n"
                    "Write a clear, accurate, readable answer using these live web passages. "
                    "Cite the source titles or URLs."
                    f"{img_note}"
                )
            else:
                user_payload = (
                    f"Current local date & time: {now_str}\n\n"
                    f"Question:\n{prompt}\n"
                    "Answer accurately using the current date/time above (if asking about today or the current time) "
                    "or clear reasoning."
                    f"{img_note}"
                )

            api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            api_messages.extend(history[-10:])
            api_messages.append({"role": "user", "content": user_payload})

            try:
                answer = st.write_stream(
                    llm_stream(client, model, api_messages, temperature)
                )
            except Exception as exc:
                if fallback_client is not None and client is not fallback_client:
                    try:
                        st.session_state.used_fallback = True
                        answer = st.write_stream(
                            llm_stream(fallback_client, fallback_model, api_messages, temperature)
                        )
                    except Exception as fallback_exc:
                        answer = (
                            f"Both the primary provider and the fallback could not complete the request. "
                            f"Primary: {exc} Fallback: {fallback_exc} "
                            "Check API credits, the model name, and the API key, then send the question again."
                        )
                        st.session_state.last_error = answer
                        st.markdown(answer)
                else:
                    answer = (
                        f"The model provider could not complete the request. {exc} "
                        "Check API credits, the model name, and the API key, then send the question again."
                    )
                    st.session_state.last_error = answer
                    st.markdown(answer)

            render_images(image_dicts, preloaded=preloaded_img_bytes)
            cite_label = "Live web sources" if any(c.url for c, _ in active_hits) else "Retrieved document passages"
            render_citations(active_hits, label=cite_label)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer if isinstance(answer, str) else str(answer),
            "hits": [{"chunk": asdict(c), "score": s} for c, s in active_hits],
            "images": image_dicts,
            "source_badge": source_badge,
        }
    )
