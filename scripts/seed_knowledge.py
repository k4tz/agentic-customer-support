from __future__ import annotations

import argparse
from pathlib import Path

from support_agent.adapters.knowledge import build_faiss_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the trusted local FAISS reference index")
    parser.add_argument("--knowledge", type=Path, default=Path("data/knowledge"))
    parser.add_argument("--index", type=Path, default=Path("data/faiss_index"))
    args = parser.parse_args()
    count = build_faiss_index(args.knowledge, args.index)
    print(f"Indexed {count} knowledge chunks into {args.index}")
