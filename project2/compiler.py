from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from config import (
    COMPILE_SOURCE_PROMPT,
    chat,
    concept_filename,
    plain_wiki_links,
    read_json,
    read_text,
    slugify,
    wiki_link,
    write_text,
)

MAX_WORKERS = 20
IMAGE_TYPES = {"png", "jpg", "jpeg", "webp", "gif"}


def compile_wiki(index_path: Path, wiki_dir: Path, topic: str) -> dict[str, int]:
    records = read_json(index_path, [])
    if not records:
        raise ValueError(f"No source records found in {index_path}. Run ingest first.")

    cache = read_compile_cache(index_path)
    next_source_cache: dict[str, dict] = {}
    next_concept_cache: dict[str, dict] = {}
    source_dir = wiki_dir / "sources"
    concept_dir = wiki_dir / "concepts"
    source_dir.mkdir(parents=True, exist_ok=True)
    concept_dir.mkdir(parents=True, exist_ok=True)

    prepared_records, concept_views = prepare_source_records(records, topic, cache)
    sorted_concepts = sorted(concept_views)
    manifest = build_compile_manifest(records, sorted_concepts, topic)

    if compile_is_current(cache, manifest, wiki_dir, source_dir, concept_dir):
        print("Wiki is already up to date; skipping compile.", flush=True)
        return {
            "sources": len(records),
            "concepts": len(sorted_concepts),
            "source_pages": len(records),
            "sources_reused": len(records),
            "sources_regenerated": 0,
            "concepts_reused": len(sorted_concepts),
            "concepts_regenerated": 0,
            "compile_skipped": True,
        }

    clear_generated_pages(source_dir)
    clear_generated_pages(concept_dir)

    source_pages = []
    for item in prepared_records:
        record = item["record"]
        text = item["text"]
        next_source_cache[source_cache_key(record, topic)] = {
            "summary": item["summary"],
            "concepts": item["concepts"],
            "title": record["title"],
            "sha256": record.get("sha256", ""),
            "topic": topic,
        }
        source_pages.append(
            write_source_page(source_dir, record, [c["name"] for c in item["concepts"]], text, item["summary"])
        )

    articles: dict[str, tuple[str, str]] = {}
    pending: list[tuple[str, list[dict], str]] = []
    for concept in sorted_concepts:
        views = concept_views[concept]
        fingerprint = concept_fingerprint(concept, topic, views)
        cached_article = cached_concept_article(cache, concept, topic, fingerprint)
        if cached_article is not None:
            articles[concept] = (fingerprint, cached_article)
        else:
            pending.append((concept, views, fingerprint))

    if pending:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {
                ex.submit(synthesize_concept_article, concept, views, topic): (concept, fingerprint)
                for concept, views, fingerprint in pending
            }
            for fut in tqdm(as_completed(futures), total=len(pending), desc="Synthesizing concepts"):
                concept, fingerprint = futures[fut]
                articles[concept] = (fingerprint, fut.result())

    concepts_reused = len(sorted_concepts) - len(pending)
    for concept in sorted_concepts:
        fingerprint, article = articles[concept]
        next_concept_cache[concept_cache_key(concept, topic)] = {
            "fingerprint": fingerprint,
            "article": article,
            "concept": concept,
            "topic": topic,
        }
        write_concept_page(concept_dir, concept, article, concept_views[concept], topic)

    write_index_page(wiki_dir / "index.md", topic, records, sorted_concepts, source_pages)
    write_compile_cache(index_path, next_source_cache, next_concept_cache, manifest)
    reused = sum(1 for item in prepared_records if item["reused"])
    return {
        "sources": len(records),
        "concepts": len(sorted_concepts),
        "source_pages": len(source_pages),
        "sources_reused": reused,
        "sources_regenerated": len(records) - reused,
        "concepts_reused": concepts_reused,
        "concepts_regenerated": len(sorted_concepts) - concepts_reused,
        "compile_skipped": False,
    }


def clear_generated_pages(directory: Path) -> None:
    for path in directory.glob("*.md"):
        path.unlink()


def read_compile_cache(index_path: Path) -> dict:
    return read_json(
        index_path.parent / "compile_cache.json",
        {"source_summaries": {}, "concept_articles": {}},
    )


def write_compile_cache(
    index_path: Path,
    source_cache: dict[str, dict],
    concept_cache: dict[str, dict],
    manifest: dict,
) -> None:
    cache_path = index_path.parent / "compile_cache.json"
    cache = {
        "manifest": manifest,
        "source_summaries": source_cache,
        "concept_articles": concept_cache,
    }
    write_text(cache_path, json.dumps(cache, indent=2, ensure_ascii=False))


def prepare_source_records(
    records: list[dict],
    topic: str,
    cache: dict,
) -> tuple[list[dict], dict[str, list[dict]]]:
    items: list[dict] = []
    pending_indices: list[int] = []
    for record in records:
        text = read_record_text(record)
        entry = cached_source_entry(cache, record, topic)
        reused = bool(entry and entry.get("summary") and entry.get("concepts"))
        if reused:
            items.append({
                "record": record,
                "text": text,
                "summary": entry["summary"],
                "concepts": normalize_concepts(entry["concepts"]),
                "reused": True,
            })
        else:
            items.append({
                "record": record,
                "text": text,
                "summary": "",
                "concepts": [],
                "reused": False,
            })
            pending_indices.append(len(items) - 1)

    if pending_indices:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {
                ex.submit(summarize_source, items[i]["record"], items[i]["text"], topic): i
                for i in pending_indices
            }
            for fut in tqdm(as_completed(futures), total=len(pending_indices), desc="Summarizing sources"):
                i = futures[fut]
                summary, concepts = fut.result()
                items[i]["summary"] = summary
                items[i]["concepts"] = concepts

    concept_views: dict[str, list[dict]] = defaultdict(list)
    canonical: dict[str, str] = {}
    for item in items:
        for concept in item["concepts"]:
            slug = slugify(concept["name"])
            display = canonical.setdefault(slug, concept["name"])
            concept_views[display].append({"record": item["record"], "summary": concept["summary"]})

    return items, concept_views


def normalize_concepts(items: list) -> list[dict]:
    concepts = []
    for entry in items:
        if isinstance(entry, dict):
            name = str(entry.get("name", "")).strip()
            summary = str(entry.get("summary", "")).strip()
        else:
            name = str(entry).strip()
            summary = ""
        if name:
            concepts.append({"name": name, "summary": summary})
    return concepts


def summarize_source(record: dict, text: str, topic: str, limit: int = 5) -> tuple[str, list[dict]]:
    prompt = (
        f"Topic: {topic}\nTitle: {record['title']}\n\n"
        f"Excerpt:\n{text[:3000]}\n\n"
        'Return a JSON object: {"summary": "<2-4 sentence Markdown summary of the source>", '
        '"concepts": [{"name": "Concept Name", "summary": "<1-2 sentence summary of how this concept appears in this source>"}]}'
        f" with at most {limit} concepts. Concept names should be 1-4 words in Title Case "
    )
    response = chat(COMPILE_SOURCE_PROMPT, prompt, json_object=True)
    try:
        parsed = json.loads(response)
    except json.JSONDecodeError:
        return response.strip(), []

    summary = plain_wiki_links(str(parsed.get("summary", "")).strip())
    concepts = normalize_concepts(parsed.get("concepts", []))[:limit]
    return summary, concepts


def build_compile_manifest(records: list[dict], concepts: list[str], topic: str) -> dict:
    return {
        "version": 1,
        "topic": topic,
        "sources": [
            {
                "id": record["id"],
                "title": record["title"],
                "path": record["path"],
                "type": record["type"],
                "sha256": record.get("sha256", ""),
            }
            for record in records
        ],
        "concepts": concepts,
    }


def compile_is_current(
    cache: dict,
    manifest: dict,
    wiki_dir: Path,
    source_dir: Path,
    concept_dir: Path,
) -> bool:
    if cache.get("manifest") != manifest:
        return False
    if not (wiki_dir / "index.md").exists():
        return False

    expected_source_pages = {
        source_dir / f"{slugify(source['title'])}.md" for source in manifest["sources"]
    }
    expected_concept_pages = {
        concept_dir / concept_filename(concept) for concept in manifest["concepts"]
    }
    return set(source_dir.glob("*.md")) == expected_source_pages and set(concept_dir.glob("*.md")) == expected_concept_pages


def source_cache_key(record: dict, topic: str) -> str:
    return f"{topic}:{record.get('sha256', record['id'])}"


def cached_source_entry(cache: dict, record: dict, topic: str) -> dict | None:
    entry = cache.get("source_summaries", {}).get(source_cache_key(record, topic))
    return entry if isinstance(entry, dict) else None


def concept_cache_key(concept: str, topic: str) -> str:
    return f"{topic}:{slugify(concept)}"


def concept_fingerprint(concept: str, topic: str, views: list[dict]) -> str:
    payload = {
        "topic": topic,
        "concept": concept,
        "views": sorted(
            (
                view["record"].get("sha256") or view["record"].get("id", ""),
                view.get("summary", ""),
            )
            for view in views
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def cached_concept_article(cache: dict, concept: str, topic: str, fingerprint: str) -> str | None:
    entry = cache.get("concept_articles", {}).get(concept_cache_key(concept, topic))
    if isinstance(entry, dict) and entry.get("fingerprint") == fingerprint:
        article = entry.get("article")
        if isinstance(article, str) and article.strip():
            return article
    return None


def synthesize_concept_article(concept: str, views: list[dict], topic: str) -> str:
    evidence = "\n".join(
        f"- {view['record']['title']}: {view.get('summary') or '(no per-source summary)'}"
        for view in views
    )
    prompt = (
        f"Topic: {topic}\nConcept: {concept}\nEvidence from sources:\n{evidence}\n\n"
        'Return a JSON object: {"article": "<4-6 sentence Markdown article synthesizing what this concept means '
        'across the cited sources, in the voice of a wiki page>"}.'
    )
    response = chat(COMPILE_SOURCE_PROMPT, prompt, json_object=True)
    try:
        parsed = json.loads(response)
        article = parsed.get("article")
        if isinstance(article, str) and article.strip():
            return plain_wiki_links(article.strip())
    except json.JSONDecodeError:
        pass
    return plain_wiki_links(response.strip())


def read_record_text(record: dict) -> str:
    text_path = record.get("text_path")
    if text_path and Path(text_path).exists():
        return read_text(Path(text_path))
    return record.get("summary", "")


def write_source_page(
    source_dir: Path,
    record: dict,
    concept_names: list[str],
    text: str,
    generated_summary: str,
) -> Path:
    title = record["title"]
    filename = f"{slugify(title)}.md"
    concept_links = ", ".join(wiki_link(name) for name in concept_names) or "_None_"
    preview = image_preview_section(source_dir, record, title)
    excerpt_label = "Caption / Description" if record["type"] in IMAGE_TYPES else "Excerpt"
    body = f"""# {title}

## Summary

{generated_summary}
{preview}
## Source Metadata

- Source id: `{record["id"]}`
- Type: `{record["type"]}`
- Characters extracted: `{record["characters"]}`
- Original path: `{record["path"]}`

## Related Concepts

{concept_links}

## {excerpt_label}

{text[:1200].strip()}
"""
    path = source_dir / filename
    write_text(path, body)
    return path


def image_preview_section(source_dir: Path, record: dict, title: str) -> str:
    if record["type"] not in IMAGE_TYPES:
        return ""
    try:
        relative = os.path.relpath(record["path"], str(source_dir))
    except ValueError:
        relative = record["path"]
    return f"\n## Preview\n\n![{title}]({Path(relative).as_posix()})\n"


def write_concept_page(
    concept_dir: Path,
    concept: str,
    article: str,
    views: list[dict],
    topic: str,
) -> Path:
    source_views = "\n\n".join(
        f"### [{view['record']['title']}](../sources/{slugify(view['record']['title'])}.md)\n\n"
        f"{plain_wiki_links(view['summary']) if view['summary'] else '_No per-source summary._'}"
        for view in views
    )
    body = f"""# {concept}

## Summary

{article}

## Source Views

This concept appears across {len(views)} source(s) within the topic **{topic}**.

{source_views}

## Links

[Wiki Index](../index.md)
"""
    path = concept_dir / concept_filename(concept)
    write_text(path, body)
    return path


def write_index_page(
    index_path: Path,
    topic: str,
    records: list[dict],
    concepts: list[str],
    source_pages: list[Path],
) -> None:
    source_links = "\n".join(
        f"- [{record['title']}](sources/{slugify(record['title'])}.md)" for record in records
    )
    concept_links = "\n".join(
        f"- [{concept}](concepts/{concept_filename(concept)})" for concept in concepts
    )
    body = f"""# {topic.title()}

## Overview

This wiki is compiled from {len(records)} raw source(s). It is designed to be read in a Markdown editor such as Obsidian and maintained incrementally by an LLM-assisted workflow.

## Sources

{source_links}

## Concepts

{concept_links}
"""
    write_text(index_path, body)
