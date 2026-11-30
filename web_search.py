"""Lightweight web search (Wikipedia + DuckDuckGo) with zero API keys required."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import html
import json
import re
import subprocess
import urllib.parse


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def _http_get(url: str, timeout: int = 4) -> str:
    # Using curl leverages macOS's system certificate store reliably across Python installs.
    proc = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            str(timeout),
            "-A",
            "MiniGPT/1.0 (local educational assistant)",
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def _clean_text(text: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", text)
    unescaped = html.unescape(no_tags)
    return re.sub(r"\s+", " ", unescaped).strip()


def search_wikipedia(query: str, max_results: int = 2) -> list[SearchResult]:
    q = urllib.parse.quote(query)
    search_url = (
        f"https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={q}&srlimit={max_results}&format=json"
    )
    raw = _http_get(search_url)
    if not raw:
        return []
    try:
        data = json.loads(raw)
        hits = data.get("query", {}).get("search", [])
    except json.JSONDecodeError:
        return []

    results: list[SearchResult] = []
    for hit in hits[:max_results]:
        title = str(hit.get("title", "")).strip()
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"))
        summary_raw = _http_get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}")
        extract = ""
        page_url = f"https://en.wikipedia.org/wiki/{slug}"
        if summary_raw:
            try:
                summary_data = json.loads(summary_raw)
                extract = str(summary_data.get("extract", "")).strip()
                page_url = (
                    summary_data.get("content_urls", {})
                    .get("desktop", {})
                    .get("page", page_url)
                )
            except json.JSONDecodeError:
                pass
        if not extract:
            extract = _clean_text(str(hit.get("snippet", "")))
        else:
            hit_snip = _clean_text(str(hit.get("snippet", "")))
            if hit_snip and hit_snip.lower() not in extract.lower():
                extract = f"{extract[:420]} ... {hit_snip[:220]}"
        if extract:
            results.append(SearchResult(title=title, url=page_url, snippet=extract[:620]))
    return results


def search_duckduckgo(query: str, max_results: int = 2) -> list[SearchResult]:
    q = urllib.parse.quote(query)
    results: list[SearchResult] = []

    # 1. Instant Answer API (fast structured facts when available)
    ia_raw = _http_get(
        f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
    )
    if ia_raw:
        try:
            ia = json.loads(ia_raw)
            abstract = str(ia.get("AbstractText", "")).strip()
            abstract_url = str(ia.get("AbstractURL", "")).strip()
            heading = str(ia.get("Heading", "")).strip() or "DuckDuckGo"
            if abstract and abstract_url:
                results.append(
                    SearchResult(title=heading, url=abstract_url, snippet=abstract[:360])
                )
        except json.JSONDecodeError:
            pass

    if len(results) >= max_results:
        return results[:max_results]

    # 2. HTML search fallback for broader queries
    html_raw = _http_get(f"https://html.duckduckgo.com/html/?q={q}")
    if not html_raw:
        return results

    link_re = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL
    )
    snip_re = re.compile(
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
        re.DOTALL,
    )

    links = link_re.findall(html_raw)
    snips = snip_re.findall(html_raw)
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        title = _clean_text(raw_title)
        raw_snip = ""
        if idx < len(snips):
            raw_snip = snips[idx][0] or snips[idx][1]
        snippet = _clean_text(raw_snip)

        # Unwrap DuckDuckGo redirect URL (/l/?uddg=...)
        final_url = html.unescape(href)
        if "uddg=" in final_url:
            parsed = urllib.parse.parse_qs(urllib.parse.urlparse(final_url).query)
            if "uddg" in parsed and parsed["uddg"]:
                final_url = parsed["uddg"][0]
        if final_url.startswith("//"):
            final_url = "https:" + final_url

        if title and snippet and final_url.startswith("http"):
            results.append(SearchResult(title=title, url=final_url, snippet=snippet[:320]))

    return results


_CASUAL_EXACT = {
    "hi", "hello", "hey", "hiya", "yo", "sup", "ok", "okay", "cool", "nice",
    "thanks", "thank you", "thx", "bye", "goodbye", "good morning",
    "good afternoon", "good evening", "good night", "how are you",
    "how are you doing", "whats up", "what's up", "who are you",
    "what is your name", "what can you do", "help", "test", "yes", "no",
}
_NON_SEARCH_PREFIXES = (
    "tell me a story", "tell me another story", "tell me a joke",
    "tell me another joke", "write a ", "write me ", "create a ",
    "count to ", "say the alphabet", "give me a motivational",
)
_EXPLICIT_SEARCH_PREFIXES = ("search ", "google ", "look up ", "find ")
_QUESTION_STARTERS = (
    "who ", "what ", "when ", "where ", "why ", "which ", "how many ",
    "how much ", "how long ", "how far ", "how tall ", "how old ",
    "how does ", "how did ", "how do ", "is ", "are ", "was ", "were ",
    "explain ", "define ",
)


def should_search_web(query: str) -> bool:
    """Skips web search for casual greetings, small talk, simple math, and creative prompts."""
    cleaned = " ".join(re.sub(r"[^\w\s'+-]", " ", query.lower()).split())
    if not cleaned:
        return False
    if cleaned.startswith(_EXPLICIT_SEARCH_PREFIXES):
        return True
    if cleaned in _CASUAL_EXACT:
        return False
    if cleaned.startswith(_NON_SEARCH_PREFIXES):
        return False
    if cleaned.startswith("tell me ") and any(
        w in cleaned for w in ("story", "joke", "poem", "riddle")
    ):
        return False
    if cleaned.startswith(("hi ", "hello ", "hey ")) and len(cleaned.split()) <= 4:
        return False
    if re.fullmatch(r"(what is )?[\d\s+\-*/]+", cleaned):
        return False
    if cleaned.startswith(_QUESTION_STARTERS) or "?" in query:
        return True
    return len(cleaned.split()) >= 3


def search_web_context(query: str, max_results: int = 3, max_chars: int = 1600) -> dict:
    """Fetches concise web snippets from DuckDuckGo and Wikipedia in parallel."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        ddg_fut = pool.submit(search_duckduckgo, query, 2)
        wiki_fut = pool.submit(search_wikipedia, query, 2)
        ddg_hits = ddg_fut.result()
        wiki_hits = wiki_fut.result()

    seen_urls: set[str] = set()
    combined: list[SearchResult] = []

    for item in wiki_hits + ddg_hits:
        if item.url in seen_urls:
            continue
        seen_urls.add(item.url)
        combined.append(item)
        if len(combined) >= max_results:
            break

    lines: list[str] = []
    total_len = 0
    kept: list[dict[str, str]] = []
    for idx, item in enumerate(combined, start=1):
        entry = f"[{idx}] {item.title}: {item.snippet}"
        if total_len + len(entry) > max_chars and kept:
            break
        lines.append(entry)
        kept.append(asdict(item))
        total_len += len(entry)

    return {
        "sources": kept,
        "context_text": "\n".join(lines),
    }
