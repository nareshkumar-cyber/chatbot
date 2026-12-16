"""
Live web, headless-browser, clock, and image retrieval helpers for Folio.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from bs4 import BeautifulSoup
from PIL import Image

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

WIKI_HEADERS = {
    "User-Agent": "FolioResearchAssistant/1.0 (https://localhost; contact@example.com)"
}

STOP_IMAGE_WORDS = {
    "please", "give", "the", "me", "a", "an", "show", "display", "find", "fetch",
    "get", "send", "need", "want", "image", "images", "picture", "pictures",
    "photo", "photos", "pic", "pics", "portrait", "wallpaper", "wallpapers",
    "of", "for", "with", "to", "up", "page", "hd", "best", "latest", "can", "you",
}

GENERIC_SUBJECT_WORDS = {
    "actor", "actress", "singer", "leader", "president", "scientist", "player",
    "person", "man", "woman", "indian", "tamil", "hindi", "movie", "star",
}

# Filler words that make search engines return dictionary/definition pages
# instead of live results (e.g. "current gold rate" -> "electric current").
QUERY_FILLERS = {
    "what", "whats", "what's", "what\u2019s", "is", "are", "was", "were", "the",
    "a", "an", "correct", "current", "currently", "now", "tell", "me", "please",
    "kindly", "can", "could", "would", "you", "give", "show", "display", "do",
    "does", "did", "know", "exact", "actual", "right", "today's", "todays",
    "brief", "briefly", "about",
}

CITY_TIMEZONES = {
    "india": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "madras": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "bombay": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "new delhi": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "kolkata": "Asia/Kolkata",
    "calcutta": "Asia/Kolkata",
    "pune": "Asia/Kolkata",
    "ahmedabad": "Asia/Kolkata",
    "jaipur": "Asia/Kolkata",
    "kochi": "Asia/Kolkata",
    "coimbatore": "Asia/Kolkata",
    "madurai": "Asia/Kolkata",
    "tokyo": "Asia/Tokyo",
    "london": "Europe/London",
    "paris": "Europe/Paris",
    "berlin": "Europe/Berlin",
    "moscow": "Europe/Moscow",
    "dubai": "Asia/Dubai",
    "doha": "Asia/Qatar",
    "riyadh": "Asia/Riyadh",
    "singapore": "Asia/Singapore",
    "kuala lumpur": "Asia/Kuala_Lumpur",
    "hong kong": "Asia/Hong_Kong",
    "beijing": "Asia/Shanghai",
    "shanghai": "Asia/Shanghai",
    "karachi": "Asia/Karachi",
    "dhaka": "Asia/Dhaka",
    "colombo": "Asia/Colombo",
    "kathmandu": "Asia/Kathmandu",
    "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne",
    "new york": "America/New_York",
    "chicago": "America/Chicago",
    "los angeles": "America/Los_Angeles",
    "san francisco": "America/Los_Angeles",
    "toronto": "America/Toronto",
    "vancouver": "America/Vancouver",
}

WIKI_CACHE: dict[tuple[str, int], tuple[float, list[dict]]] = {}
WIKI_CACHE_TTL = 600

BAD_CLOCK_CONTEXT = re.compile(
    r"\b(time complexity|time travel|time table|timetable|time series|time value|"
    r"time zone difference|time management|time converter|how long|how much time|"
    r"how many times?|run time|runtime|response time|delivery time|processing time)\b",
    re.I,
)

CLOCK_TIME_RE = re.compile(
    r"\b(what(?:'s| is)?\s+(?:the\s+)?(?:(?:correct|current|exact|local)\s+)?time|"
    r"time\s+(?:now|is it|right now)|current\s+time|correct\s+time|local\s+time|"
    r"time\s+(?:now\s+)?(?:in|at)\s+[a-z]|what(?:'s| is)?\s+(?:the\s+)?clock)\b",
    re.I,
)
CLOCK_DATE_RE = re.compile(
    r"\b(today'?s\s+date|date\s+today|what(?:'s| is)?\s+(?:the\s+)?(?:date|day)"
    r"(?:\s+today)?|what\s+day\s+is\s+(?:it|today)|current\s+(?:date|day)|"
    r"which\s+day\s+is\s+(?:it|today)|today'?s\s+day)\b",
    re.I,
)


def clean_web_query(raw: str) -> str:
    """Remove conversational filler so search engines see the factual keywords."""
    tokens = re.findall(r"[A-Za-z0-9₹$%.,'+\-]+", raw or "")
    kept = [t for t in tokens if t.lower() not in QUERY_FILLERS]
    cleaned = " ".join(kept).strip(" ?.,")
    return cleaned or (raw or "").strip()


def _format_clock(moment: datetime, label: str) -> str:
    offset = moment.strftime("%z")
    if len(offset) == 5:
        offset = f"{offset[:3]}:{offset[3:]}"
    tz_name = moment.tzname() or "Local"
    return (
        f"Live time for {label}: {moment.strftime('%A, %d %B %Y, %I:%M:%S %p')} "
        f"({tz_name}, UTC{offset})."
    )


@lru_cache(maxsize=64)
def geocode_timezone(place: str) -> tuple[str, str]:
    """Resolve a place name to (IANA timezone, display name) using Open-Meteo geocoding."""
    key = place.strip().lower()
    if key in CITY_TIMEZONES:
        return CITY_TIMEZONES[key], place.strip().title()
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": place.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=8,
        )
        if r.status_code == 200:
            results = r.json().get("results") or []
            if results:
                top = results[0]
                tz = top.get("timezone") or ""
                label = ", ".join(
                    part for part in (top.get("name"), top.get("admin1"), top.get("country")) if part
                )
                if tz:
                    return tz, label or place.strip().title()
    except Exception:
        pass
    return "", ""


def _extract_clock_place(prompt: str) -> str:
    match = re.search(
        r"\b(?:in|at)\s+([A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,3})",
        prompt or "",
    )
    if not match:
        return ""
    tokens = match.group(1).split()
    trailing = {"now", "right", "today", "current", "currently", "please", "local", "time", "clock", "exactly", "ist"}
    leading = {"the", "my"}
    while tokens and tokens[-1].lower() in trailing:
        tokens.pop()
    while tokens and tokens[0].lower() in leading:
        tokens.pop(0)
    place = " ".join(tokens)
    if place.lower() in {
        "", "here", "local", "my place", "my city", "my location", "my timezone",
        "morning", "evening", "afternoon", "night", "future", "past", "general",
        "short", "detail", "total", "advance", "fact", "my country",
    }:
        return ""
    return place


def live_time_source(prompt: str) -> WebSource | None:
    """
    Deterministically answer live clock/date questions using the system clock and
    IANA timezones (geocoded for cities). Returns a WebSource or None if the prompt
    is not a clock/date question.
    """
    low = (prompt or "").lower().strip()
    if not low or BAD_CLOCK_CONTEXT.search(low):
        return None
    if not (CLOCK_TIME_RE.search(low) or CLOCK_DATE_RE.search(low)):
        return None

    place = _extract_clock_place(prompt)
    if not place:
        now = datetime.now().astimezone()
        return WebSource(
            title="Live system clock",
            url="",
            snippet=_format_clock(now, "your local time"),
            text=_format_clock(now, "your local time"),
            via="clock",
        )

    tz_name, label = geocode_timezone(place)
    if not tz_name:
        return None
    try:
        moment = datetime.now(ZoneInfo(tz_name))
    except (ZoneInfoNotFoundError, ValueError):
        return None
    text = _format_clock(moment, label)
    snippet = text[:280]
    return WebSource(
        title=f"Live clock — {label}",
        url=f"https://www.timeanddate.com/worldclock/results.html?query={urllib.parse.quote_plus(place)}",
        snippet=snippet,
        text=text,
        via="clock",
    )


WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

WEATHER_RE = re.compile(
    r"\b(weather|temperature|forecast|rainfall|rain|humidity|wind speed|sunrise|sunset)\b",
    re.I,
)


@lru_cache(maxsize=64)
def geocode_place(place: str) -> dict | None:
    """Resolve a place name to coordinates, timezone and display label."""
    try:
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": place.strip(), "count": 1, "language": "en", "format": "json"},
            timeout=8,
        )
        if r.status_code != 200:
            return None
        results = r.json().get("results") or []
        if not results:
            return None
        top = results[0]
        label = ", ".join(
            part for part in (top.get("name"), top.get("admin1"), top.get("country")) if part
        )
        return {
            "latitude": top.get("latitude"),
            "longitude": top.get("longitude"),
            "timezone": top.get("timezone") or "auto",
            "label": label or place.strip().title(),
        }
    except Exception:
        return None


def _extract_place_after_preposition(prompt: str) -> str:
    match = re.search(
        r"\b(?:in|at|for|of)\s+([A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z][A-Za-z.'-]*){0,3})",
        prompt or "",
    )
    if not match:
        return ""
    tokens = match.group(1).split()
    trailing = {
        "now", "right", "today", "tomorrow", "current", "currently", "please",
        "this", "week", "weekend", "weather", "forecast", "temperature",
        "rain", "rainfall", "humidity", "climate", "like", "condition",
    }
    leading = {"the", "my", "a", "an"}
    while tokens and tokens[-1].lower() in trailing:
        tokens.pop()
    while tokens and tokens[0].lower() in leading:
        tokens.pop(0)
    place = " ".join(tokens).strip()
    if place.lower() in {
        "", "here", "today", "now", "tomorrow", "it", "this", "that", "my location",
        "my city", "my place", "the moment", "india time", "morning", "evening",
    }:
        return ""
    return place


def live_weather_source(prompt: str) -> WebSource | None:
    """Answer live weather/temperature questions using the free Open-Meteo API."""
    low = (prompt or "").lower().strip()
    if not low or not WEATHER_RE.search(low):
        return None
    place = _extract_place_after_preposition(prompt)
    if not place:
        m = re.match(r"^\s*([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,2})\s+(?:weather|temperature|forecast)\b", prompt)
        if m:
            place = m.group(1)
    if not place:
        return None
    geo = geocode_place(place)
    if not geo or geo.get("latitude") is None:
        return None
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": geo["latitude"],
                "longitude": geo["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,weather_code,wind_speed_10m"
                ),
                "daily": "temperature_2m_max,temperature_2m_min,sunrise,sunset",
                "timezone": geo["timezone"] if geo["timezone"] != "auto" else "auto",
                "forecast_days": 1,
            },
            timeout=10,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        if not cur:
            return None
        code = int(cur.get("weather_code") or 0)
        desc = WMO_WEATHER_CODES.get(code, "Current conditions")
        observation = str(cur.get("time") or "").replace("T", " ")
        parts = [
            f"Live weather for {geo['label']} (observed {observation} local time): {desc}.",
            f"Temperature {cur.get('temperature_2m')}°C (feels like {cur.get('apparent_temperature')}°C).",
            f"Humidity {cur.get('relative_humidity_2m')}%. Wind {cur.get('wind_speed_10m')} km/h. Precipitation {cur.get('precipitation')} mm.",
        ]
        highs = daily.get("temperature_2m_max") or []
        lows = daily.get("temperature_2m_min") or []
        if highs and lows:
            parts.append(f"Today's range: {lows[0]}°C to {highs[0]}°C.")
        sunrises = daily.get("sunrise") or []
        sunsets = daily.get("sunset") or []
        if sunrises and sunsets:
            parts.append(
                f"Sunrise {str(sunrises[0]).split('T')[-1]}, sunset {str(sunsets[0]).split('T')[-1]}."
            )
        text = " ".join(parts)
        return WebSource(
            title=f"Live weather — {geo['label']} (Open-Meteo)",
            url="",
            snippet=text[:280],
            text=text,
            via="weather",
        )
    except Exception:
        return None


def live_rate_sources(prompt: str) -> list[WebSource]:
    """Fetch live gold/silver rate pages directly so price queries do not depend on search ranking."""
    low = (prompt or "").lower()
    if not re.search(r"\b(gold|silver)\b", low):
        return []
    if not re.search(r"\b(rate|price|cost|today)\b", low):
        return []
    metal = "gold" if "gold" in low else "silver"
    urls = {
        "gold": ["https://www.goodreturns.in/gold-rates/", "https://groww.in/gold-rates"],
        "silver": ["https://www.goodreturns.in/silver-rates/", "https://groww.in/silver-rates"],
    }[metal]

    def _fetch(url: str) -> WebSource | None:
        title, text = fetch_url_http(url)
        if not text or len(text) < 150:
            return None
        return WebSource(
            title=title or f"{metal.title()} rate today",
            url=url,
            snippet=text[:280],
            text=text,
            via="rate",
        )

    out: list[WebSource] = []
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        for fut in as_completed([pool.submit(_fetch, u) for u in urls]):
            src = fut.result()
            if src:
                out.append(src)
    return out


@dataclass
class WebSource:
    title: str
    url: str
    snippet: str
    text: str
    via: str = "http"


@dataclass
class ImageResult:
    title: str
    url: str
    fallback_url: str
    source_url: str
    width: int
    height: int


def current_time_context() -> str:
    now = datetime.now().astimezone()
    tz_name = now.tzname() or "Local"
    offset = now.strftime("%z")
    if len(offset) == 5:
        offset = f"{offset[:3]}:{offset[3:]}"
    return now.strftime(f"%A, %B %d, %Y at %I:%M:%S %p ({tz_name}, UTC{offset})")


def decode_bing_url(href: str) -> str:
    if not href:
        return ""
    parsed = urllib.parse.urlparse(href)
    if "bing.com" in parsed.netloc and "/ck/a" in parsed.path:
        qs = urllib.parse.parse_qs(parsed.query)
        u = qs.get("u", [""])[0]
        if u.startswith("a1"):
            b64 = u[2:]
            b64 += "=" * ((4 - len(b64) % 4) % 4)
            try:
                decoded = base64.urlsafe_b64decode(b64.encode()).decode("utf-8", errors="ignore")
                if decoded.startswith(("http://", "https://")):
                    return decoded
            except Exception:
                pass
    return href


def extract_readable_html(raw_html: str, max_chars: int = 16000) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    root = soup.find("main") or soup.find("article")
    if root and len(root.get_text(" ", strip=True)) >= 250:
        target = root
    else:
        target = soup.body or soup

    lines: list[str] = []
    seen: set[str] = set()
    for el in target.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        sep = " | " if el.name == "tr" else " "
        txt = " ".join(el.get_text(sep, strip=True).split())
        if len(txt) < 12:
            continue
        if txt in seen:
            continue
        seen.add(txt)
        lines.append(txt)

    text = "\n".join(lines).strip()
    if len(text) < 200:
        fallback = " ".join(target.get_text(" ", strip=True).split())
        if len(fallback) > len(text):
            text = fallback
    return text[:max_chars]


def _is_blocked_text(text: str) -> bool:
    low = (text or "").strip().lower()
    if len(low) < 120:
        return True
    blockers = (
        "just a moment...",
        "enable javascript and cookies to continue",
        "checking your browser before accessing",
        "access denied",
        "please verify you are a human",
    )
    return any(b in low[:500] for b in blockers)


def fetch_url_http(url: str) -> tuple[str, str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=7)
        if r.status_code >= 400:
            return "", ""
        ctype = r.headers.get("Content-Type", "").lower()
        if "html" not in ctype and "text" not in ctype:
            return "", ""
        soup = BeautifulSoup(r.text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        cleaned = extract_readable_html(r.text)
        if _is_blocked_text(cleaned):
            return "", ""
        return title, cleaned
    except Exception:
        return "", ""


def fetch_url_browser(url: str) -> tuple[str, str]:
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
    except Exception:
        return "", ""

    opts = Options()
    opts.page_load_strategy = "eager"
    opts.add_argument("--headless=new")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--log-level=3")
    opts.add_argument("--blink-settings=imagesEnabled=false")
    opts.add_argument(f"user-agent={HEADERS['User-Agent']}")

    driver = None
    try:
        driver = webdriver.Chrome(options=opts)
        driver.set_page_load_timeout(12)
        driver.get(url)
        time.sleep(0.9)
        title = driver.title or ""
        cleaned = extract_readable_html(driver.page_source)
        if _is_blocked_text(cleaned):
            return "", ""
        return title, cleaned
    except Exception:
        return "", ""
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass


def search_bing_web(query: str, max_results: int = 5) -> tuple[list[str], list[tuple[str, str, str]]]:
    instant_answers: list[str] = []
    organic: list[tuple[str, str, str]] = []
    try:
        r = requests.get(
            "https://www.bing.com/search",
            params={"q": query, "setlang": "en"},
            headers=HEADERS,
            timeout=10,
        )
        if r.status_code != 200:
            return instant_answers, organic
        soup = BeautifulSoup(r.text, "html.parser")
        for ans in soup.select("li.b_ans")[:2]:
            txt = " ".join(ans.get_text(" ", strip=True).split())
            if txt and len(txt) > 15:
                instant_answers.append(txt[:1500])

        seen_urls: set[str] = set()
        for li in soup.select("li.b_algo"):
            a = li.select_one("h2 a")
            if not a:
                continue
            title = a.get_text(" ", strip=True)
            url = decode_bing_url(a.get("href", ""))
            if not url.startswith(("http://", "https://")) or url in seen_urls:
                continue
            seen_urls.add(url)
            snip_el = li.select_one(".b_caption p") or li.select_one(".b_snippet")
            snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
            organic.append((title, url, snippet))
            if len(organic) >= max_results:
                break
    except Exception:
        pass
    return instant_answers, organic


def wiki_lookup(query: str, limit: int = 3) -> list[dict]:
    cache_key = (query.strip().lower(), limit)
    cached = WIKI_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < WIKI_CACHE_TTL:
        return cached[1]

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": limit,
        "prop": "pageimages|extracts|info",
        "inprop": "url",
        "piprop": "thumbnail",
        "pithumbsize": 800,
        "exintro": True,
        "explaintext": True,
        "format": "json",
    }
    for attempt in range(2):
        try:
            r = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params=params,
                headers=WIKI_HEADERS,
                timeout=8,
            )
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                result = sorted(pages.values(), key=lambda p: p.get("index", 99))
                WIKI_CACHE[cache_key] = (time.time(), result)
                return result
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.8 + attempt * 0.8)
                continue
            return []
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return []


SEARCH_STOPWORDS = {
    "who", "what", "when", "where", "which", "why", "how", "is", "are", "was", "were",
    "the", "of", "in", "on", "for", "to", "a", "an", "and", "or", "today", "latest",
    "live", "current", "now", "does", "do", "did", "me", "my", "tell", "please",
    "give", "show", "about", "this", "that",
}


def _search_relevance(query: str, instant_answers: list[str], organic: list[tuple[str, str, str]]) -> float:
    """Share of meaningful query terms that appear in the returned results."""
    terms = {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]+", query or "")
        if t.lower() not in SEARCH_STOPWORDS and len(t) > 1
    }
    if not terms:
        return 0.5
    hay = " ".join(
        [*instant_answers, *(f"{t} {s} {u}" for t, u, s in organic)]
    ).lower()
    return sum(1 for t in terms if t in hay) / len(terms)


def fetch_live_web(
    query: str,
    browser_mode: str = "auto",
    max_pages: int = 3,
) -> list[WebSource]:
    """
    Search Bing & Wikipedia, then read top live web pages via HTTP and/or headless Chrome.
    """
    sources: list[WebSource] = []
    query = " ".join((query or "").split())
    search_query = clean_web_query(query) or query

    wiki_fut_pool = ThreadPoolExecutor(max_workers=1)
    wiki_fut = wiki_fut_pool.submit(wiki_lookup, query, 2)

    # Search engines can return junk for conversational wording ("current gold
    # rate" -> "electric current"). Try the cleaned query first, then the
    # original wording, then bare keywords, keeping whichever set is most relevant.
    bare_keywords = " ".join(
        t
        for t in re.findall(r"[A-Za-z0-9\u20b9$%.,'+\-]+", search_query)
        if t.lower() not in {"who", "what", "when", "where", "which", "why", "how", "does", "do", "did"}
    ).strip(" ?.,")
    variants: list[str] = []
    for candidate in (search_query, query, bare_keywords, f"{bare_keywords} today"):
        candidate = candidate.strip()
        if candidate and candidate.lower() not in {v.lower() for v in variants}:
            variants.append(candidate)

    instant_answers: list[str] = []
    organic: list[tuple[str, str, str]] = []
    best_score = -1.0
    for candidate in variants[:4]:
        cand_instant, cand_organic = search_bing_web(candidate, 5)
        if not cand_instant and not cand_organic:
            continue
        score = _search_relevance(search_query, cand_instant, cand_organic)
        if score > best_score:
            best_score = score
            instant_answers, organic, search_query = cand_instant, cand_organic, candidate
        if cand_organic and score >= 0.6:
            break

    wiki_pages = wiki_fut.result()
    wiki_fut_pool.shutdown(wait=False)

    if instant_answers:
        sources.append(
            WebSource(
                title="Bing Instant Summary",
                url=f"https://www.bing.com/search?q={urllib.parse.quote_plus(query)}",
                snippet=instant_answers[0][:300],
                text="\n\n".join(instant_answers),
                via="search",
            )
        )

    for p in wiki_pages[:1]:
        extract = (p.get("extract") or "").strip()
        if extract:
            sources.append(
                WebSource(
                    title=f"{p.get('title', 'Wikipedia')} — Wikipedia",
                    url=p.get("fullurl", "https://en.wikipedia.org"),
                    snippet=extract[:280],
                    text=extract[:4000],
                    via="wikipedia",
                )
            )

    candidates = organic[:max_pages]
    if not candidates:
        return sources

    def _fetch_one(item: tuple[str, str, str]) -> WebSource:
        title, url, snippet = item
        if browser_mode == "browser":
            b_title, text = fetch_url_browser(url)
            via = "browser"
        else:
            b_title, text = fetch_url_http(url)
            via = "http"
        return WebSource(
            title=b_title or title,
            url=url,
            snippet=snippet,
            text=text or snippet,
            via=via if text else "search",
        )

    fetched: list[WebSource] = []
    with ThreadPoolExecutor(max_workers=min(3, len(candidates))) as pool:
        futs = [pool.submit(_fetch_one, item) for item in candidates]
        for fut in as_completed(futs):
            fetched.append(fut.result())

    # Preserve original search ranking order
    order_map = {url: idx for idx, (_, url, _) in enumerate(candidates)}
    fetched.sort(key=lambda s: order_map.get(s.url, 99))

    # In auto mode, if HTTP yielded no rich page bodies, fall back to headless Chrome on top 2 URLs
    if browser_mode == "auto" and not any(s.via == "http" and len(s.text) > 400 for s in fetched):
        for s in fetched[:2]:
            b_title, text = fetch_url_browser(s.url)
            if text and len(text) > len(s.text):
                s.title = b_title or s.title
                s.text = text
                s.via = "browser"

    for s in fetched:
        if s.text:
            sources.append(s)

    return sources


def clean_image_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9.']+", raw)
    kept = [t for t in tokens if t.lower() not in STOP_IMAGE_WORDS and not t.isdigit()]
    return " ".join(kept) if kept else raw.strip()


def fetch_verified_image_bytes(
    url: str,
    fallback_url: str = "",
    referer: str = "",
    max_width: int = 1000,
) -> bytes | None:
    candidates = []
    if url:
        hdrs = WIKI_HEADERS if "wikimedia.org" in url or "wikipedia.org" in url else HEADERS
        candidates.append((url, hdrs))
    if fallback_url and fallback_url != url:
        candidates.append((fallback_url, HEADERS))

    for candidate, base_headers in candidates:
        req_headers = dict(base_headers)
        if referer and "wikimedia.org" not in candidate:
            req_headers["Referer"] = referer
        try:
            r = requests.get(candidate, headers=req_headers, timeout=8, stream=True)
            if r.status_code != 200:
                continue
            ctype = r.headers.get("Content-Type", "").lower()
            if "image" not in ctype and not candidate.lower().split("?")[0].endswith(
                (".jpg", ".jpeg", ".png", ".webp")
            ):
                continue

            chunks = []
            total = 0
            for chunk in r.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                chunks.append(chunk)
                total += len(chunk)
                if total > 8 * 1024 * 1024:
                    break
            if total > 8 * 1024 * 1024 or total < 2048:
                continue

            raw_bytes = b"".join(chunks)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                w, h = img.size
                if w < 120 or h < 120:
                    continue
                if w > max_width:
                    ratio = max_width / float(w)
                    resized = img.convert("RGB").resize(
                        (max_width, max(1, int(h * ratio))),
                        Image.Resampling.LANCZOS,
                    )
                    out = io.BytesIO()
                    resized.save(out, format="JPEG", quality=88)
                    return out.getvalue()
                img.verify()
            return raw_bytes
        except Exception:
            continue
    return None


def _bing_image_candidates(query: str, filter_terms: list[str]) -> list[tuple[int, str, str, str, str]]:
    try:
        r = requests.get(
            "https://www.bing.com/images/async",
            params={"q": query, "first": 1, "count": 20, "adlt": "moderate"},
            headers=HEADERS,
            timeout=10,
        )
        if r.status_code != 200:
            return []
        soup = BeautifulSoup(r.text, "html.parser")
        scored: list[tuple[int, str, str, str, str]] = []
        for a in soup.select("a.iusc"):
            m = a.get("m")
            if not m:
                continue
            try:
                d = json.loads(m)
            except Exception:
                continue
            title = d.get("t", "")
            murl = d.get("murl", "")
            turl = d.get("turl", "")
            purl = d.get("purl", "")
            hay = f"{title} {murl} {purl}".lower()
            hits = sum(1 for term in filter_terms if term in hay)
            scored.append((hits, title, murl, turl, purl))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored
    except Exception:
        return []


def search_images(query: str, max_images: int = 2) -> tuple[list[ImageResult], dict[str, bytes]]:
    """
    Search Wikipedia and Bing Images, verify actual downloadable image bytes,
    and return (results, bytes_by_url).
    """
    cleaned = clean_image_query(query)
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", cleaned) if len(t) >= 3]
    specific = [t for t in terms if t not in GENERIC_SUBJECT_WORDS] or terms

    results: list[ImageResult] = []
    bytes_map: dict[str, bytes] = {}
    seen_urls: set[str] = set()

    wiki_pages = wiki_lookup(cleaned, limit=2)
    wiki_title = wiki_pages[0].get("title", "") if wiki_pages else ""

    # Take at most 1 clean Wikipedia thumbnail (must match subject or be top hit, avoid SVG diagrams unless needed)
    for p in wiki_pages[:1]:
        thumb = (p.get("thumbnail") or {}).get("source")
        p_title = p.get("title", cleaned)
        if thumb and not thumb.lower().split("?")[0].endswith(".svg"):
            if any(t in p_title.lower() for t in specific) or p.get("index", 99) == 1:
                data = fetch_verified_image_bytes(thumb)
                if data:
                    with Image.open(io.BytesIO(data)) as im:
                        w, h = im.size
                    seen_urls.add(thumb)
                    bytes_map[thumb] = data
                    results.append(
                        ImageResult(
                            title=p_title,
                            url=thumb,
                            fallback_url="",
                            source_url=p.get("fullurl", ""),
                            width=w,
                            height=h,
                        )
                    )

    if len(results) >= max_images:
        return results, bytes_map

    candidates = _bing_image_candidates(cleaned, specific)
    strong = [c for c in candidates if c[0] >= max(1, len(specific))]
    if not strong and wiki_title:
        candidates = _bing_image_candidates(wiki_title, specific)
        strong = [c for c in candidates if c[0] >= 1]
    if not strong:
        strong = [c for c in candidates if c[0] >= 1] or candidates

    for _, title, murl, turl, purl in strong:
        if not murl and not turl:
            continue
        primary = murl or turl
        if primary in seen_urls or (turl and turl in seen_urls):
            continue
        data = fetch_verified_image_bytes(primary, fallback_url=turl, referer=purl)
        if data:
            with Image.open(io.BytesIO(data)) as im:
                w, h = im.size
            seen_urls.add(primary)
            bytes_map[primary] = data
            results.append(
                ImageResult(
                    title=title or cleaned,
                    url=primary,
                    fallback_url=turl,
                    source_url=purl,
                    width=w,
                    height=h,
                )
            )
            if len(results) >= max_images:
                break

    return results, bytes_map
