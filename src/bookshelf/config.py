"""Paths and environment helpers. Override paths with BOOKS_LIBRARY / BOOKS_DATA (environment or .env)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_secret(name: str) -> str | None:
    """Read a setting or API key from the environment, else from the project .env file (gitignored).
    Accepts UTF-8, UTF-8 with BOM and UTF-16 (PowerShell `>`). Never prints the value."""
    val = os.environ.get(name)
    if val:
        return val
    env = PROJECT_ROOT / ".env"
    if env.exists():
        raw = env.read_bytes()
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
        for line in text.splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() == name and value.strip():
                cleaned = value.strip().strip('"').strip("'")
                os.environ[name] = cleaned
                return cleaned
    return None


# Calibre library (read-only input).
LIBRARY = Path(get_secret("BOOKS_LIBRARY") or PROJECT_ROOT / "books")

# Hand-curated metadata fixes (tracked in git; the library is a static copy).
OVERRIDES_FILE = PROJECT_ROOT / "metadata_overrides.json"

# What the user has read (personal state, not derived: outside data/, gitignored).
READING_FILE = PROJECT_ROOT / "reading.json"

# Everything we derive lives here and can be rebuilt from LIBRARY.
DATA = Path(get_secret("BOOKS_DATA") or PROJECT_ROOT / "data")
CATALOG_FILE = DATA / "catalog.json"
BOOKS_DIR = DATA / "books"
CACHE_DIR = DATA / "cache"
