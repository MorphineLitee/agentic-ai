"""CLI:  python -m rule_rag.ingest data/sample_rules.json [--reset]"""
import argparse
import json

from .api import get_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Load rules into the vector store")
    ap.add_argument("file")
    ap.add_argument("--reset", action="store_true", help="wipe the collection first")
    args = ap.parse_args()
    with open(args.file, encoding="utf-8") as f:
        payload = json.load(f)
    print(get_pipeline().ingest(payload, reset=args.reset))


if __name__ == "__main__":
    main()
