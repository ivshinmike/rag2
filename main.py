"""Точка входа: CLI RAG-агента (без аргументов — проверка Pinecone, как раньше)."""

import sys

from cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv:
        argv = ["ping"]
    raise SystemExit(main(argv))
