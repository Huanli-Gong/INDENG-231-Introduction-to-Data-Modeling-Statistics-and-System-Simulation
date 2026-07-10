from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from config import COMPILE_SOURCE_PROMPT, chat_vision, first_heading, read_text, write_json

SUPPORTED_TEXT_SUFFIXES = {".md", ".txt"}
SUPPORTED_PDF_SUFFIXES = {".pdf"}
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
SUPPORTED_SUFFIXES = SUPPORTED_TEXT_SUFFIXES | SUPPORTED_PDF_SUFFIXES | SUPPORTED_IMAGE_SUFFIXES
CAPTION_SIDECAR_SUFFIXES = (".caption.md", ".caption.txt")


@dataclass(frozen=True)
class SourceRecord:
    id: str
    title: str
    path: str
    type: str
    summary: str
    added_at: str
    sha256: str
    characters: int
    text_path: str


def ingest_sources(source_dir: Path, index_path: Path) -> list[SourceRecord]:
    source_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = index_path.parent / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if is_caption_sidecar(path):
            continue
        content = extract_source_text(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        source_id = f"source_{digest[:10]}"
        text_path = extracted_dir / f"{source_id}.txt"
        text_path.write_text(content, encoding="utf-8")
        title = source_title(path, content)
        records.append(
            SourceRecord(
                id=source_id,
                title=title,
                path=str(path),
                type=path.suffix.lower().lstrip("."),
                summary=summarize_text(content),
                added_at=datetime.now(timezone.utc).date().isoformat(),
                sha256=digest,
                characters=len(content),
                text_path=str(text_path),
            )
        )
    write_json(index_path, [asdict(record) for record in records])
    return records


def source_title(path: Path, content: str) -> str:
    fallback = path.stem.replace("_", " ").replace("-", " ").title()
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_PDF_SUFFIXES or suffix in SUPPORTED_IMAGE_SUFFIXES:
        return fallback
    return first_heading(content, fallback)


def is_caption_sidecar(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in CAPTION_SIDECAR_SUFFIXES)


def extract_source_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return read_text(path)
    if suffix in SUPPORTED_PDF_SUFFIXES:
        return extract_pdf_text(path)
    if suffix in SUPPORTED_IMAGE_SUFFIXES:
        return extract_image_text(path)
    return ""


def extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        return f"# {path.stem}\n\nPDF text extraction requires the optional pypdf package."

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def find_caption_sidecar(image_path: Path) -> Path | None:
    for ext in CAPTION_SIDECAR_SUFFIXES:
        sidecar = image_path.parent / f"{image_path.stem}{ext}"
        if sidecar.exists():
            return sidecar
    return None


def extract_image_text(path: Path) -> str:
    sidecar = find_caption_sidecar(path)
    if sidecar is not None:
        return read_text(sidecar)
    description = chat_vision(
        COMPILE_SOURCE_PROMPT,
        (
            "Describe the contents of this image in 3-6 Markdown sentences. "
            "Focus on the durable ideas a student would extract from it, "
            "and call out any diagrams, equations, or labelled components."
        ),
        path,
    )
    if description:
        return description
    return (
        f"# {path.stem}\n\n_No caption sidecar was provided for `{path.name}` "
        "and the configured model did not return a vision description. "
        "Add a `.caption.txt` file next to the image to enrich this record._"
    )


def summarize_text(text: str, max_chars: int = 500) -> str:
    lines = [line.strip("# ").strip() for line in text.splitlines() if line.strip()]
    summary = " ".join(lines[:6])
    if len(summary) > max_chars:
        return summary[: max_chars - 3].rstrip() + "..."
    return summary or "No readable text was extracted."
