from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from openai import OpenAIError

from config import chat, find_wiki_links, first_heading, markdown_files, read_text, slugify

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+\.md)\)")

SUGGEST_SYSTEM_PROMPT = (
    "You audit a personal Markdown knowledge base and propose new concept pages "
    "that would meaningfully extend coverage or connect existing themes."
)


def run_health_check(wiki_dir: Path) -> str:
    pages = markdown_files(wiki_dir)
    title_to_path = {first_heading(read_text(path), path.stem): path for path in pages}
    path_to_title = {path.resolve(): title for title, path in title_to_path.items()}
    incoming = Counter()
    broken_links: list[tuple[Path, str]] = []

    for path in pages:
        text = read_text(path)
        for link in find_wiki_links(text):
            if link in title_to_path:
                incoming[link] += 1
            else:
                broken_links.append((path, link))
        for linked_path in find_markdown_links(path, text):
            linked_title = path_to_title.get(linked_path.resolve())
            if linked_title:
                incoming[linked_title] += 1

    orphan_pages = [
        path
        for title, path in title_to_path.items()
        if incoming[title] == 0 and path.name != "index.md"
    ]
    duplicate_slugs = find_duplicate_slugs(title_to_path)
    suggestions = suggest_articles(pages, title_to_path)

    return render_report(broken_links, orphan_pages, duplicate_slugs, suggestions)


def find_markdown_links(page_path: Path, text: str) -> list[Path]:
    links = []
    for match in MARKDOWN_LINK_RE.finditer(text):
        target = match.group(1).split("#", 1)[0]
        links.append((page_path.parent / target).resolve())
    return links


def find_duplicate_slugs(title_to_path: dict[str, Path]) -> list[str]:
    counts = Counter(slugify(title) for title in title_to_path)
    return sorted(slug for slug, count in counts.items() if count > 1)


def suggest_articles(pages: list[Path], title_to_path: dict[str, Path], limit: int = 5) -> list[str]:
    if not title_to_path:
        return []

    existing_titles = sorted(title_to_path)
    existing_slugs = {slugify(title) for title in existing_titles}
    snippets = [
        f"- {first_heading(read_text(path), path.stem)}: {summarize_snippet(read_text(path))}"
        for path in pages
        if path.name != "index.md"
    ][:40]

    prompt = (
        "Existing wiki pages:\n"
        + "\n".join(f"- {title}" for title in existing_titles)
        + "\n\nPage snippets (truncated):\n"
        + "\n".join(snippets)
        + (
            f"\n\nPropose up to {limit} brand-new concept page titles that would fill gaps "
            "or stitch together themes that the current pages only hint at. "
            "Skip anything that already exists (case-insensitive). "
            'Return JSON: {"suggestions": [{"title": "Concept Name", "reason": "1 sentence"}]}.'
        )
    )

    try:
        response = chat(SUGGEST_SYSTEM_PROMPT, prompt, json_object=True)
        parsed = json.loads(response)
    except (OpenAIError, json.JSONDecodeError, ValueError):
        return []

    raw_items = parsed.get("suggestions") if isinstance(parsed, dict) else None
    if not isinstance(raw_items, list):
        return []

    suggestions: list[str] = []
    for item in raw_items:
        if isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            reason = str(item.get("reason", "")).strip()
            label = f"{title} — {reason}" if reason else title
        else:
            title = str(item).strip()
            label = title
        if not title or slugify(title) in existing_slugs:
            continue
        if any(label == existing for existing in suggestions):
            continue
        suggestions.append(label)
        if len(suggestions) >= limit:
            break
    return suggestions


def summarize_snippet(text: str, max_chars: int = 240) -> str:
    cleaned = " ".join(line.strip("# ").strip() for line in text.splitlines() if line.strip())
    return (cleaned[: max_chars - 1] + "…") if len(cleaned) > max_chars else cleaned


def render_report(
    broken_links: list[tuple[Path, str]],
    orphan_pages: list[Path],
    duplicate_slugs: list[str],
    suggestions: list[str],
) -> str:
    broken = "\n".join(f"- `{path}` links to missing page `[[{link}]]`" for path, link in broken_links)
    orphan = "\n".join(f"- `{path}`" for path in orphan_pages)
    duplicate = "\n".join(f"- `{slug}`" for slug in duplicate_slugs)
    suggested = "\n".join(f"- Create a concept page for `{name}`" for name in suggestions)

    return f"""# Knowledge Base Health Check

## Broken Wiki Links

{broken or "- None found."}

## Orphan Pages

{orphan or "- None found."}

## Duplicate Concept Slugs

{duplicate or "- None found."}

## Suggested New Articles

{suggested or "- No obvious suggestions from the current text."}
"""
