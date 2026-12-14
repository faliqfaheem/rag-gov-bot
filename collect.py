"""Step 1: download official FAQ pages and clean them into one Markdown file each.

Reads data/sources.csv (url, agency, topic, language, kind) and writes
data/clean/NNN.md with a small metadata header. Raw downloads are kept in
data/raw/ so each page is fetched only once.

Two kinds of source:
  html   an ordinary web page (JPN, LHDN). FAQ accordions (<details>) are kept
         as Q:/A: pairs; other pages use the main text.
  mygov  a topic page on the MyGOV portal (www.malaysia.gov.my/<lang>/topics/<slug>).
         The portal renders its text in the browser, so we read the same published
         content from the portal's content API and keep the public page as the source link.
"""
import csv
import datetime
import json
import pathlib
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

RAW = pathlib.Path("data/raw")
CLEAN = pathlib.Path("data/clean")
SOURCES = pathlib.Path("data/sources.csv")
MYGOV_API = "https://sentang.malaysia.gov.my/api/topic-page"
HEADERS = {"User-Agent": "gov-help-bot/1.0 (educational RAG project; polite crawler)"}
DELAY_SECONDS = 2.5

JUNK_LINES = {
    "Buka Semua", "Tutup Semua", "Open All", "Close All", "Expand All", "Collapse All",
    "Skip to content", "Langkau ke kandungan",
}
READ_MORE = re.compile(r"((Reference|Rujukan)\s*:\s*)?(Read more|Baca lagi|Baca lanjut)", re.I)


def fetch(url, raw_path, params=None):
    """Download once; later runs read the saved copy."""
    if raw_path.exists():
        return raw_path.read_text(encoding="utf-8"), False
    r = requests.get(url, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    raw_path.write_text(r.text, encoding="utf-8")
    return r.text, True


def tidy(text):
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and ln not in JUNK_LINES]
    return "\n".join(lines)


# ---------- html pages ----------

def clean_html(html, title):
    """Return (title, text). The title comes from sources.csv because some sites
    show the same Malay heading on their English pages."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["nav", "header", "footer", "script", "style", "noscript", "form", "aside"]):
        tag.decompose()
    # Keep each table row on one line so rates and fees stay readable.
    for tr in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(soup.new_string(" | ".join(cells) + "\n"))

    items = soup.find_all("details")
    if items:
        # FAQ page: keep each question and its answer together.
        blocks = []
        for d in items:
            if d.find("details"):
                continue  # only the innermost accordions hold Q&A
            summary = d.find("summary")
            if not summary:
                continue
            q = summary.get_text(" ", strip=True)
            summary.extract()
            a = tidy(d.get_text("\n", strip=True))
            if q and a:
                q = re.sub(r"^\d+\.\s*", "", q)
                blocks.append(f"Q: {q}\nA: {a}")
        if blocks:
            return title, "\n\n".join(blocks)

    main = (soup.find("main") or soup.find("article")
            or soup.find(class_=re.compile("content")) or soup.body)
    return title, tidy(main.get_text("\n", strip=True))


# ---------- MyGOV topic pages ----------

def lexical_to_text(node, depth=0):
    """Turn the portal's rich-text JSON (Lexical) into plain Markdown-ish text."""
    if isinstance(node, list):
        return "".join(lexical_to_text(n, depth) for n in node)
    if not isinstance(node, dict):
        return ""
    t = node.get("type")
    kids = node.get("children", [])
    if t == "text":
        return node.get("text", "").replace("\u00a0", " ")
    if t == "linebreak":
        return "\n"
    if t == "tab":
        return " "
    if t == "heading":
        return "\n## " + lexical_to_text(kids, depth).strip() + "\n\n"
    if t == "paragraph":
        s = lexical_to_text(kids, depth).strip()
        if READ_MORE.fullmatch(s):  # link-only lines; the link itself isn't kept
            return ""
        return s + "\n\n" if s else ""
    if t == "list":
        return lexical_to_text(kids, depth + 1) + "\n"
    if t == "listitem":
        s = lexical_to_text(kids, depth).strip()
        return ("  " * max(depth - 1, 0)) + "- " + s + "\n" if s else ""
    if t in ("table", "tablerow"):
        return lexical_to_text(kids, depth) + "\n"
    if t == "tablecell":
        return lexical_to_text(kids, depth).strip() + " | "
    if t == "block":
        # Embedded blocks (accordions, buttons) keep their own rich text under fields;
        # of the plain strings only the title is content (the rest is styling).
        out = []
        for key, v in (node.get("fields") or {}).items():
            if key == "title" and isinstance(v, str) and v.strip():
                out.append(v.strip() + "\n")
            elif isinstance(v, (dict, list)):
                out.append(lexical_to_text(v.get("root", v) if isinstance(v, dict) else v, depth))
        return "".join(out) + "\n"
    if "root" in node:
        return lexical_to_text(node["root"], depth)
    return lexical_to_text(kids, depth)


def collect_mygov(url, raw_path):
    m = re.search(r"malaysia\.gov\.my/(en|my|ms)/topics/([^/?#]+)", url)
    if not m:
        raise ValueError(f"Not a MyGOV topic URL: {url}")
    lang, slug = m.groups()
    locale = "en" if lang == "en" else "ms"
    params = {
        "depth": 0, "limit": 1, "locale": locale,
        "where[slug][equals]": slug, "where[_status][equals]": "published",
    }
    text, fetched = fetch(MYGOV_API, raw_path, params=params)
    docs = json.loads(text).get("docs", [])
    if not docs:
        raise ValueError(f"No published topic for slug {slug!r}")
    doc = docs[0]
    body = re.sub(r"\n{3,}", "\n\n", lexical_to_text(doc.get("body", {}))).strip()
    updated = (doc.get("modifiedDate") or doc.get("updatedAt") or "")[:10]
    return doc.get("title", slug), body, updated, fetched


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().isoformat()
    with open(SOURCES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows):
        url, kind = row["url"].strip(), row.get("kind", "html").strip()
        out = CLEAN / f"{i:03d}.md"
        try:
            updated = ""
            if kind == "mygov":
                title, body, updated, fetched = collect_mygov(url, RAW / f"{i:03d}.json")
            else:
                html, fetched = fetch(url, RAW / f"{i:03d}.html")
                title, body = clean_html(html, row["topic"])
        except Exception as e:  # keep going; report at the end
            print(f"[{i:03d}] FAILED {url}: {e}", file=sys.stderr)
            continue

        title = title.replace("\n", " ").strip()
        header = (
            "---\n"
            f"source_url: {url}\n"
            f"agency: {row['agency']}\n"
            f"topic: {row['topic']}\n"
            f"title: {title}\n"
            f"language: {row['language']}\n"
            f"collected: {today}\n"
            + (f"last_updated: {updated}\n" if updated else "")
            + "---\n"
        )
        out.write_text(header + body + "\n", encoding="utf-8")
        print(f"[{i:03d}] {row['agency']:5} {row['language']} {len(body):6d} chars  {title[:60]}")
        if fetched:
            time.sleep(DELAY_SECONDS)


if __name__ == "__main__":
    main()
