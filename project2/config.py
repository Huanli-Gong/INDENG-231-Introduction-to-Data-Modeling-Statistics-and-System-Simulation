from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI, OpenAIError


DEFAULT_TOPIC = "Machine Learning"
COMPILE_SOURCE_PROMPT = """You are maintaining a personal Machine Learning knowledge base.
Summarize sources and concepts as concise, linked Markdown wiki content.
Focus on durable ideas, definitions, relationships, and study value.
"""
ANSWER_PROMPT = """Answer the question using only the provided wiki context.
Mention the most relevant pages and identify uncertainty when the wiki does not contain enough evidence.
"""


def project_root() -> Path:
    return Path(__file__).resolve().parent


_openai_client: OpenAI | None = None
_model: str = "gpt-4o-mini"


def configure_llm(use_local: bool = False, port: int = 8000, model: str | None = None) -> None:
    global _openai_client, _model
    if use_local:
        os.environ["OPENAI_BASE_URL"] = f"http://localhost:{port}/v1"
        _model = "local"
    elif model:
        _model = model
    _openai_client = None


def chat(system_prompt: str, user_prompt: str, json_object: bool = False) -> str:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))
    params: dict[str, Any] = dict(
        model=_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )
    if json_object:
        params["response_format"] = {"type": "json_object"}
    response = _openai_client.chat.completions.create(**params)
    return (response.choices[0].message.content or "").strip()


def chat_vision(system_prompt: str, user_text: str, image_path: Path) -> str | None:
    """Describe an image via a vision-capable chat model. Returns None if the
    configured model rejects the request (e.g. local text-only servers)."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))
    mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
    data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    try:
        response = _openai_client.chat.completions.create(
            model=_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                    ],
                },
            ],
            temperature=0,
        )
        return (response.choices[0].message.content or "").strip() or None
    except OpenAIError:
        return None


@dataclass(frozen=True)
class Paths:
    root: Path
    raw_dir: Path
    cache_dir: Path
    raw_index: Path
    wiki_dir: Path
    wiki_index: Path
    concept_dir: Path
    wiki_source_dir: Path
    output_dir: Path

    @classmethod
    def build(cls) -> "Paths":
        root = project_root()
        raw = root / "raw"
        cache = root / "cache"
        wiki = root / "wiki"
        output = root / "outputs"
        paths = cls(
            root=root,
            raw_dir=raw,
            cache_dir=cache,
            raw_index=cache / "index.json",
            wiki_dir=wiki,
            wiki_index=wiki / "index.md",
            concept_dir=wiki / "concepts",
            wiki_source_dir=wiki / "sources",
            output_dir=output,
        )
        for directory in (raw, cache, wiki, paths.concept_dir, paths.wiki_source_dir, output):
            directory.mkdir(parents=True, exist_ok=True)
        return paths


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value).strip("-")
    return value or "untitled"


def markdown_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*.md") if path.is_file())


def first_heading(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
    return fallback


def wiki_link(title: str) -> str:
    return f"[[{title}]]"


def concept_filename(title: str) -> str:
    return f"{slugify(title)}.md"


def find_wiki_links(text: str) -> set[str]:
    return {match.group(1).strip() for match in re.finditer(r"\[\[([^\]]+)\]\]", text)}


def plain_wiki_links(text: str) -> str:
    return re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
