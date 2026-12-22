"""Optional: one-way hashed sync from local `data/` to Google Cloud Storage.

Uploads only what the Cloud Run MCP server needs:
  index.sqlite                 SQLite FTS5 + sqlite-vec (768d gemini-embedding-001)
  cards.tar.gz                 catalog.json, concepts.json, book.json, figures.json, enrich/*.jsonl
  figures/<book>/<filename>    figure images (loaded lazily when include_image=True)
  manifest.json                version stamp written last

Every uploaded object's SHA-256 hash is recorded in data/cache/publish.json, so
re-runs send only changed or new files and delete removed ones.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import tarfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import BOOKS_DIR, CACHE_DIR, DATA, get_secret
from .index import INDEX_FILE, index_stats

STATE_FILE = CACHE_DIR / "publish.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_cards_archive() -> bytes:
    """Build a deterministic gzip-compressed tarball of all small metadata & enrich cards."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            files: list[tuple[str, Path]] = []
            for top in ("catalog.json", "concepts.json"):
                p = DATA / top
                if p.exists():
                    files.append((top, p))
            if BOOKS_DIR.exists():
                for book_dir in sorted(BOOKS_DIR.iterdir()):
                    if not book_dir.is_dir():
                        continue
                    bid = book_dir.name
                    for name in ("book.json", "figures.json"):
                        p = book_dir / name
                        if p.exists():
                            files.append((f"books/{bid}/{name}", p))
                    enrich_dir = book_dir / "enrich"
                    if enrich_dir.is_dir():
                        for ef in sorted(enrich_dir.iterdir()):
                            if ef.is_file():
                                files.append((f"books/{bid}/enrich/{ef.name}", ef))

            for arcname, path in sorted(files, key=lambda x: x[0]):
                data = path.read_bytes()
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(data)
                ti.mtime = 0
                ti.mode = 0o644
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _collect_figures() -> dict[str, Path]:
    """remote_key -> local Path for every figure image under data/books/*/figures/*."""
    out: dict[str, Path] = {}
    if not BOOKS_DIR.exists():
        return out
    for book_dir in sorted(BOOKS_DIR.iterdir()):
        fig_dir = book_dir / "figures"
        if not fig_dir.is_dir():
            continue
        for f in sorted(fig_dir.iterdir()):
            if f.is_file():
                out[f"figures/{book_dir.name}/{f.name}"] = f
    return out


def _load_state() -> dict:
    if not STATE_FILE.exists():
        return {"bucket": "", "hashes": {}}
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def _save_state(bucket: str, hashes: dict[str, str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({"bucket": bucket, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "hashes": hashes},
                   indent=2, sort_keys=True),
        encoding="utf-8",
    )


def publish(
    bucket_name: str | None = None,
    dry_run: bool = False,
    prune: bool = True,
    workers: int = 12,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict:
    """Sync local serving artifacts to GCS. Returns summary stats."""
    bucket_name = (bucket_name or get_secret("BOOKS_GCS_BUCKET") or "").strip()
    if not bucket_name:
        raise RuntimeError("No bucket: set BOOKS_GCS_BUCKET in .env (your own private bucket) or pass --bucket.")
    if bucket_name.startswith("gs://"):
        bucket_name = bucket_name[5:].strip("/")

    if not INDEX_FILE.exists():
        raise FileNotFoundError(f"Missing {INDEX_FILE}. Run `books build` first.")

    state = _load_state()
    prev_hashes: dict[str, str] = state.get("hashes", {}) if state.get("bucket") == bucket_name else {}

    cards_bytes = build_cards_archive()
    cards_hash = _sha256_bytes(cards_bytes)
    index_hash = _sha256_file(INDEX_FILE)
    figures = _collect_figures()

    desired_hashes: dict[str, str] = {
        "index.sqlite": index_hash,
        "cards.tar.gz": cards_hash,
    }
    to_upload: list[tuple[str, Path | bytes, int]] = []

    if prev_hashes.get("index.sqlite") != index_hash:
        to_upload.append(("index.sqlite", INDEX_FILE, INDEX_FILE.stat().st_size))
    if prev_hashes.get("cards.tar.gz") != cards_hash:
        to_upload.append(("cards.tar.gz", cards_bytes, len(cards_bytes)))

    for key, path in figures.items():
        h = _sha256_file(path)
        desired_hashes[key] = h
        if prev_hashes.get(key) != h:
            to_upload.append((key, path, path.stat().st_size))

    to_delete = sorted(k for k in prev_hashes if k not in desired_hashes and k != "manifest.json") if prune else []
    upload_bytes = sum(sz for _, _, sz in to_upload)

    summary = {
        "bucket": bucket_name,
        "dry_run": dry_run,
        "total_files": len(desired_hashes),
        "figures": len(figures),
        "cards_mb": round(len(cards_bytes) / 1e6, 2),
        "index_mb": round(INDEX_FILE.stat().st_size / 1e6, 2),
        "to_upload": len(to_upload),
        "upload_mb": round(upload_bytes / 1e6, 2),
        "to_delete": len(to_delete),
    }
    if dry_run or (not to_upload and not to_delete):
        summary["uploaded"] = 0
        summary["deleted"] = 0
        return summary

    try:
        from google.cloud import storage
    except ImportError:
        raise RuntimeError("Publishing needs the cloud packages: run `uv sync --extra cloud`.") from None

    client = storage.Client(project=os.environ.get("GCP_PROJECT") or None)
    bucket = client.bucket(bucket_name)

    def _upload_one(item: tuple[str, Path | bytes, int]) -> str:
        key, payload, _ = item
        blob = bucket.blob(key)
        if isinstance(payload, bytes):
            ctype = "application/gzip" if key.endswith(".gz") else "application/octet-stream"
            blob.upload_from_string(payload, content_type=ctype, timeout=300)
        else:
            blob.upload_from_filename(str(payload), timeout=600)
        return key

    t0 = time.time()
    done = 0
    total = len(to_upload)
    # Upload large index.sqlite + cards.tar.gz first, then parallelize figures
    big = [x for x in to_upload if x[0] in ("index.sqlite", "cards.tar.gz")]
    small = [x for x in to_upload if x[0] not in ("index.sqlite", "cards.tar.gz")]

    for item in big:
        _upload_one(item)
        done += 1
        if progress:
            progress(done, total, item[0])

    if small:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_upload_one, it): it[0] for it in small}
            for fut in as_completed(futs):
                key = fut.result()
                done += 1
                if progress:
                    progress(done, total, key)

    for key in to_delete:
        blob = bucket.blob(key)
        if blob.exists():
            blob.delete()

    # Write manifest.json last as a clean version stamp
    stats = index_stats()
    manifest = {
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "books": int(stats.get("books", 0)),
        "chunks": int(stats.get("chunks", 0)),
        "model": stats.get("model", ""),
        "figures": len(figures),
        "index_sha256": index_hash,
        "cards_sha256": cards_hash,
    }
    bucket.blob("manifest.json").upload_from_string(
        json.dumps(manifest, indent=2), content_type="application/json", timeout=60
    )

    _save_state(bucket_name, desired_hashes)
    summary["uploaded"] = len(to_upload)
    summary["deleted"] = len(to_delete)
    summary["seconds"] = round(time.time() - t0, 1)
    return summary
