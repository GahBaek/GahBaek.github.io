"""Generate today's briefing with the Gemini API and save it as a Jekyll page.

Run by .github/workflows/daily-briefing.yml. Needs GEMINI_API_KEY in the environment.
BRIEFING_MODE picks where the news comes from:
  search (default) - Gemini's Google Search grounding (needs a paid-tier API key)
  rss              - the script collects recent items from FEEDS and Gemini only summarizes
                     them (works on the free tier)
The prompt lives in scripts/briefing_prompt.md so it can be edited without touching code.
"""

import datetime
import email.utils
import html
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPT_FILE = ROOT / "scripts" / "briefing_prompt.md"
OUT_DIR = ROOT / "_briefings"
POSTS_DIR = ROOT / "_posts"
MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
MODE = os.environ.get("BRIEFING_MODE") or "search"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

# (section, feed url, max items). A feed that fails to load is skipped.
FEEDS = [
    ("news", "https://feeds.feedburner.com/TheHackersNews", 15),
    ("news", "https://www.bleepingcomputer.com/feed/", 15),
    ("papers", "https://rss.arxiv.org/rss/cs.CR", 40),
]
MAX_AGE = datetime.timedelta(hours=48)
SUMMARY_CHARS = 400
ATOM = "{http://www.w3.org/2005/Atom}"


def clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    return re.sub(r"\s+", " ", text).strip()


def parse_date(value: str) -> datetime.datetime | None:
    if not value:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(value)  # RSS 2.0
    except (TypeError, ValueError):
        try:
            dt = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))  # Atom
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=datetime.timezone.utc)


def fetch_feed(url: str, limit: int, now: datetime.datetime) -> list[dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (daily-briefing bot)"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            root = ET.fromstring(resp.read())
    except Exception as e:  # one broken feed shouldn't stop the briefing
        print(f"Skipping feed {url}: {e}", file=sys.stderr)
        return []

    items = []
    for node in root.iter():
        if node.tag == "item":
            title, link = node.findtext("title"), node.findtext("link")
            summary = node.findtext("description")
            published = node.findtext("pubDate") or node.findtext("{http://purl.org/dc/elements/1.1/}date")
        elif node.tag == f"{ATOM}entry":
            title = node.findtext(f"{ATOM}title")
            link_el = node.find(f"{ATOM}link")
            link = link_el.get("href") if link_el is not None else None
            summary = node.findtext(f"{ATOM}summary")
            published = node.findtext(f"{ATOM}published") or node.findtext(f"{ATOM}updated")
        else:
            continue
        dt = parse_date(published)
        if dt and now - dt > MAX_AGE:
            continue
        if title and link:
            items.append({"title": clean(title), "link": link.strip(), "summary": clean(summary)[:SUMMARY_CHARS]})
        if len(items) >= limit:
            break
    print(f"{url}: {len(items)} items")
    return items


def collect_sources(now: datetime.datetime) -> str:
    sections = {"news": [], "papers": []}
    for section, url, limit in FEEDS:
        sections[section].extend(fetch_feed(url, limit, now))
    if not any(sections.values()):
        sys.exit("No feed items could be loaded")

    out = []
    for name, label in (("news", "보안 뉴스"), ("papers", "arXiv cs.CR 새 논문")):
        out.append(f"### {label}")
        for i, it in enumerate(sections[name], 1):
            out.append(f"{i}. {it['title']}\n   링크: {it['link']}\n   요약: {it['summary']}")
    return "\n".join(out)


def generate(prompt: str, api_key: str, search: bool) -> tuple[str, list[tuple[str, str]]]:
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if search:
        body["tools"] = [{"google_search": {}}]
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            response = json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini API error {e.code}: {e.read().decode('utf-8', 'replace')}")

    candidates = response.get("candidates") or []
    if not candidates:
        sys.exit(f"Gemini returned no candidates: {json.dumps(response)[:2000]}")
    cand = candidates[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", [])).strip()
    if not text:
        sys.exit(f"Gemini returned empty text (finishReason={cand.get('finishReason')})")

    sources, seen = [], set()
    for chunk in cand.get("groundingMetadata", {}).get("groundingChunks", []):
        web = chunk.get("web") or {}
        uri = web.get("uri")
        if uri and uri not in seen:
            seen.add(uri)
            sources.append((web.get("title") or uri, uri))
    return text, sources


def news_section(text: str) -> str:
    """Return the body of the first `## ...뉴스...` section (shown on the home page)."""
    sections = re.split(r"^##\s+", text, flags=re.M)[1:]
    for sec in sections:
        heading, _, body = sec.partition("\n")
        if "뉴스" in heading or "news" in heading.lower():
            return body.strip()
    return sections[0].partition("\n")[2].strip() if sections else ""


def archive_old(today: datetime.date) -> None:
    """Move briefings from earlier days into the blog as _posts/YYYY-MM-DD-briefing.md."""
    POSTS_DIR.mkdir(exist_ok=True)
    for f in sorted(OUT_DIR.glob("*.md")):
        if f.stem >= today.isoformat():
            continue
        text = f.read_text(encoding="utf-8")
        # Front matter starts with "---\n"; add the blog category right after it.
        text = text.replace("---\n", '---\ncategories: ["Briefing"]\n', 1)
        dest = POSTS_DIR / f"{f.stem}-briefing.md"
        dest.write_text(text, encoding="utf-8")
        f.unlink()
        print(f"Archived {f.name} -> _posts/{dest.name}")


def recent_headlines(today: datetime.date, days: int = 4) -> list[str]:
    """Bold item titles from the last few briefings, so Gemini can skip repeats."""
    files = sorted(POSTS_DIR.glob("*-briefing.md")) + sorted(OUT_DIR.glob("*.md"))
    titles = []
    for f in files:
        day = f.stem[:10]
        if day >= today.isoformat() or day < (today - datetime.timedelta(days=days)).isoformat():
            continue
        titles += re.findall(r"^[-*]\s+\*\*(.+?)\*\*", f.read_text(encoding="utf-8"), flags=re.M)
    return list(dict.fromkeys(titles))


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set")

    now = datetime.datetime.now(ZoneInfo("Asia/Seoul"))
    today = now.date()
    prompt = f"오늘 날짜: {today.isoformat()}\n\n" + PROMPT_FILE.read_text(encoding="utf-8")
    if MODE == "rss":
        prompt += (
            "\n\n---\n아래는 최근 48시간 동안 수집한 자료야. 이 자료에 있는 내용만 사용해.\n\n"
            + collect_sources(now)
        )
    else:
        prompt += "\n\n위 1단계 주제들을 Google 검색으로 하나씩 찾아서 작성해."
    seen = recent_headlines(today)
    if seen:
        prompt += "\n\n최근 브리핑에서 이미 다룬 항목:\n" + "\n".join(f"- {t}" for t in seen)
    text, sources = generate(prompt, api_key, search=MODE != "rss")
    if sources:
        text += "\n\n## Sources\n\n" + "\n".join(f"- [{title}]({uri})" for title, uri in sources)

    OUT_DIR.mkdir(exist_ok=True)
    archive_old(today)
    out = OUT_DIR / f"{today.isoformat()}.md"
    # raw/endraw keeps any {{ }} or {% %} in Gemini's output from being run as Liquid.
    out.write_text(
        "---\n"
        f"title: {json.dumps(f'Daily Briefing · {today:%Y.%m.%d}', ensure_ascii=False)}\n"
        f"date: {today.isoformat()}\n"
        f"model: {MODEL}\n"
        f"mode: {MODE}\n"
        # JSON strings are valid YAML, so this keeps newlines and quotes safe.
        f"news: {json.dumps(news_section(text), ensure_ascii=False)}\n"
        "---\n\n"
        "{% raw %}\n" + text + "\n{% endraw %}\n",
        encoding="utf-8",
    )
    print(f"Wrote {out.name} ({len(text)} chars)")


if __name__ == "__main__":
    main()
