from __future__ import annotations

import argparse
import sys

from openai import OpenAIError

from compiler import compile_wiki
from config import DEFAULT_TOPIC, Paths, configure_llm
from health import run_health_check
from ingest import ingest_sources
from qa import answer_question


DEFAULT_QUESTION = "What are the main ideas across these machine learning lectures?"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build and query a personal Markdown knowledge base.")
    parser.add_argument("--local", action=argparse.BooleanOptionalAction, default=True, help="Use a local OpenAI-compatible model server (default). Use --no-local for OpenAI.")
    parser.add_argument("--port", type=int, default=8000, help="Local model server port.")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name (OpenAI mode).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Scan raw sources and build raw/index.json.")
    compile_cmd = sub.add_parser("compile", help="Compile raw sources into linked Markdown wiki pages.")
    compile_cmd.add_argument("--topic", default=DEFAULT_TOPIC, help="Knowledge base topic.")
    ask = sub.add_parser("ask", help="Ask a question against the compiled wiki.")
    ask.add_argument("question", help="Question to answer.")
    sub.add_parser("health", help="Run a lightweight wiki health check.")
    args = parser.parse_args(argv)

    configure_llm(args.local, args.port, args.model)
    paths = Paths.build()

    try:
        if args.command == "ingest":
            records = ingest_sources(paths.raw_dir, paths.raw_index)
            print(f"Ingested {len(records)} source(s) into {paths.raw_index}")
        elif args.command == "compile":
            stats = compile_wiki(paths.raw_index, paths.wiki_dir, args.topic)
            print(f"Compiled wiki: {stats}")
        elif args.command == "ask":
            answer_path, answer = answer_question(paths.wiki_dir, paths.output_dir, args.question)
            print(f"\nQ: {args.question}\n\nA: {answer}\n")
            print(f"Saved answer to {answer_path}")
        elif args.command == "health":
            print(run_health_check(paths.wiki_dir))
    except (OpenAIError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def run_demo() -> None:
    steps = [
        ["ingest"],
        ["compile", "--topic", DEFAULT_TOPIC],
        ["ask", DEFAULT_QUESTION],
        ["health"],
    ]
    for args in steps:
        print(f"\n$ python main.py {' '.join(args)}", flush=True)
        main(args)
    print("\nDemo complete. Open wiki/index.md to inspect the generated wiki.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_demo()
    else:
        main()
