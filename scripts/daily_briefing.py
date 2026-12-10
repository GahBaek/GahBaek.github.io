"""Generate today's briefing with the Gemini API and save it as a Jekyll page.

Run by .github/workflows/daily-briefing.yml. Needs GEMINI_API_KEY in the environment.
The prompt lives in scripts/briefing_prompt.md so it can be edited without touching code.
"""

import datetime
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPT_FILE = ROOT / "scripts" / "briefing_prompt.md"
OUT_DIR = ROOT / "_briefings"
POSTS_DIR = ROOT / "_posts"
MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def generate(prompt: str, api_key: str) -> dict:
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        # Lets Gemini search the web so the briefing covers today's news.
        "tools": [{"google_search": {}}],
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini API error {e.code}: {e.read().decode('utf-8', 'replace')}")


def extract(response: dict) -> tuple[str, list[tuple[str, str]]]:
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


def archive_old(today: datetime.date) -> None:
    """Move briefings from earlier days into the blog as _posts/YYYY-MM-DD-briefing.md."""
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


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set")

    today = datetime.datetime.now(ZoneInfo("Asia/Seoul")).date()
    prompt = f"오늘 날짜: {today.isoformat()}\n\n" + PROMPT_FILE.read_text(encoding="utf-8")
    text, sources = extract(generate(prompt, api_key))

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
        "---\n\n"
        "{% raw %}\n" + text + "\n{% endraw %}\n",
        encoding="utf-8",
    )
    print(f"Wrote {out.name} ({len(text)} chars, {len(sources)} sources)")


if __name__ == "__main__":
    main()
