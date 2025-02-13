from __future__ import annotations

import argparse
import json

from .indexer import build_index, load_index, load_jsonl, save_index
from .retrieval import query_index


def _cmd_index(args: argparse.Namespace) -> None:
    records = load_jsonl(args.input)
    index = build_index(records)
    save_index(index, args.output)
    print(f"indexed {len(records)} records -> {args.output}")


def _cmd_query(args: argparse.Namespace) -> None:
    index = load_index(args.index)
    results = query_index(index, args.text, top_k=args.top_k)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="mm-rag-lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build index from JSONL")
    p_index.add_argument("--input", required=True)
    p_index.add_argument("--output", required=True)
    p_index.set_defaults(func=_cmd_index)

    p_query = sub.add_parser("query", help="query an index")
    p_query.add_argument("--index", required=True)
    p_query.add_argument("--text", required=True)
    p_query.add_argument("--top-k", type=int, default=5)
    p_query.set_defaults(func=_cmd_query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
