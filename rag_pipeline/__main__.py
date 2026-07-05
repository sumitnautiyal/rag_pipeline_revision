"""Allow ``python -m rag_pipeline`` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
