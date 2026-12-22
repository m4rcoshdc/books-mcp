"""Firestore-backed AsyncKeyValue store for FastMCP OAuth state.

Cloud Run scales to zero when idle and wipes in-memory state. Persisting
FastMCP's OAuth client registrations and encrypted tokens in Firestore
(Always Free: 1 GiB storage, 50k reads/day) keeps phone and desktop logins
alive across cold starts and deployments.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from typing import Any

from key_value.aio._utils.managed_entry import ManagedEntry
from key_value.aio.stores.base import BaseStore


def _doc_id(collection: str, key: str) -> str:
    return hashlib.sha256(f"{collection}\x00{key}".encode("utf-8")).hexdigest()


def _to_iso(dt: datetime.datetime | None) -> str | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.isoformat()


def _from_iso(val: str | None) -> datetime.datetime | None:
    if not val:
        return None
    dt = datetime.datetime.fromisoformat(val)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt


class FirestoreStore(BaseStore):
    """Minimal py-key-value-aio store backed by a single Firestore collection."""

    def __init__(self, firestore_collection: str = "fastmcp_oauth", project: str | None = None):
        super().__init__()
        self._fs_collection = firestore_collection
        self._project = project
        self._client: Any = None

    def _col(self):
        if self._client is None:
            from google.cloud import firestore

            self._client = firestore.AsyncClient(project=self._project)
        return self._client.collection(self._fs_collection)

    async def _get_managed_entry(self, *, collection: str, key: str) -> ManagedEntry | None:
        ref = self._col().document(_doc_id(collection, key))
        snap = await ref.get()
        if not snap.exists:
            return None
        data = snap.to_dict() or {}
        expires_at = _from_iso(data.get("expires_at"))
        if expires_at is not None and expires_at <= datetime.datetime.now(datetime.timezone.utc):
            await ref.delete()
            return None
        value = json.loads(data["value_json"])
        return ManagedEntry(
            value=value,
            created_at=_from_iso(data.get("created_at")),
            expires_at=expires_at,
        )

    async def _put_managed_entry(self, *, collection: str, key: str, managed_entry: ManagedEntry) -> None:
        ref = self._col().document(_doc_id(collection, key))
        await ref.set({
            "collection": collection,
            "key": key,
            "value_json": json.dumps(managed_entry.value, ensure_ascii=False),
            "created_at": _to_iso(managed_entry.created_at),
            "expires_at": _to_iso(managed_entry.expires_at),
        })

    async def _delete_managed_entry(self, *, collection: str, key: str) -> bool:
        ref = self._col().document(_doc_id(collection, key))
        snap = await ref.get()
        if not snap.exists:
            return False
        await ref.delete()
        return True


class LocalFileStore(BaseStore):
    """Cross-platform local disk store using SHA-256 filenames (safe for URL keys on Windows)."""

    def __init__(self, directory):
        from pathlib import Path

        super().__init__()
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, collection: str, key: str):
        return self._dir / f"{_doc_id(collection, key)}.json"

    async def _get_managed_entry(self, *, collection: str, key: str) -> ManagedEntry | None:
        p = self._path(collection, key)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        expires_at = _from_iso(data.get("expires_at"))
        if expires_at is not None and expires_at <= datetime.datetime.now(datetime.timezone.utc):
            p.unlink(missing_ok=True)
            return None
        return ManagedEntry(
            value=data["value"],
            created_at=_from_iso(data.get("created_at")),
            expires_at=expires_at,
        )

    async def _put_managed_entry(self, *, collection: str, key: str, managed_entry: ManagedEntry) -> None:
        p = self._path(collection, key)
        p.write_text(json.dumps({
            "value": managed_entry.value,
            "created_at": _to_iso(managed_entry.created_at),
            "expires_at": _to_iso(managed_entry.expires_at),
        }, ensure_ascii=False), encoding="utf-8")

    async def _delete_managed_entry(self, *, collection: str, key: str) -> bool:
        p = self._path(collection, key)
        if not p.exists():
            return False
        p.unlink(missing_ok=True)
        return True
