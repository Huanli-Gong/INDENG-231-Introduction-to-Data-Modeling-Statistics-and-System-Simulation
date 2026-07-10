from __future__ import annotations

from datetime import datetime
from pathlib import Path

from config import ANSWER_PROMPT, chat, markdown_files, plain_wiki_links, read_text, slugify, write_text


def answer_question(wiki_dir: Path, output_dir: Path, question: str) -> tuple[Path, str]:
    contexts = select_context(wiki_dir, question)
    if not contexts:
        raise ValueError(f"No wiki pages found in {wiki_dir}. Run compile first.")

    context_text = "\n\n".join(f"## {path.name}\n{text[:2500]}" for path, text in contexts)
    answer = plain_wiki_links(chat(
        ANSWER_PROMPT,
        f"Question: {question}\n\nWiki context:\n{context_text}",
    ))
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = f"{timestamp}-{slugify(question)[:60]}.md"
    body = f"""# {question}

## Answer

{answer}

## Evidence Pages

{chr(10).join(f"- `{path.relative_to(wiki_dir)}`" for path, _ in contexts)}
"""
    answer_path = output_dir / filename
    write_text(answer_path, body)
    return answer_path, answer


def select_context(wiki_dir: Path, question: str, limit: int = 5) -> list[tuple[Path, str]]:
    query_terms = {term.lower().strip(".,?!") for term in question.split() if len(term) > 3}
    scored = []
    for path in markdown_files(wiki_dir):
        text = read_text(path)
        lower = text.lower()
        score = sum(lower.count(term) for term in query_terms)
        if path.name == "index.md":
            score += 1
        scored.append((score, path, text))
    scored.sort(key=lambda item: (-item[0], str(item[1])))
    return [(path, text) for score, path, text in scored[:limit] if score > 0 or path.name == "index.md"]
