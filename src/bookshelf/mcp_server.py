"""Thin FastMCP server over `library.py` and `present.py`.

Exposes the exact same 7 read-only tools as the local CLI, plus:
  - Action-guiding tool descriptions & MCP server instructions (so clients that
    ignore server instructions still follow the zoom-in & citation rules).
  - 3 reusable MCP Prompts (`research_topic`, `compare_authors`, `synthesize_book`)
    encoding the multi-step reasoning workflow from `skill_template.md`.
  - Native MCP `ImageContent` on `figure(..., include_image=True)`, downscaled
    to <= 1,280 px and fetched lazily from GCS when running on Cloud Run.

Two ways to run it:
  books mcp                        local (stdio): the MCP app starts it, no network, no login
  python -m bookshelf.mcp_server   HTTP, for hosting your own copy behind Google sign-in
"""

import io
import logging
import os
import re
import shutil
import tarfile
from pathlib import Path
from typing import Annotated

import pymupdf
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.auth.providers.google import GoogleProvider
from fastmcp.tools import ToolResult
from fastmcp.utilities.types import Image
from mcp.types import TextContent
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import config, library as lib, present

logger = logging.getLogger("bookshelf.mcp")

MAX_MCP_IMAGE_SIDE = 1280

_READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

# Rewrite CLI command hints emitted by present.py (`books read ID`) to MCP tool names (`read(ID)`).
_CLI_HINT_RE = re.compile(r"`books (books|library|book|chapter|search|read|related|figure)([^`]*)`")


def _for_mcp(text: str) -> str:
    def repl(m: re.Match) -> str:
        cmd = "books" if m.group(1) == "library" else m.group(1)
        rest = m.group(2).strip()
        return f"`{cmd}({rest})`" if rest else f"`{cmd}()`"

    return _CLI_HINT_RE.sub(repl, text)


# ---------------------------------------------------------------- cloud data bootstrap (GCS)


def _gcs_client():
    from google.cloud import storage

    return storage.Client()


def ensure_cloud_data() -> None:
    """When BOOKS_GCS_BUCKET is set (Cloud Run), download index.sqlite + cards.tar.gz into BOOKS_DATA.
    No-op locally when BOOKS_GCS_BUCKET is unset. Tolerates an empty bucket (Stage 4 lock check)."""
    bucket_name = os.environ.get("BOOKS_GCS_BUCKET")
    if not bucket_name:
        return
    data_dir = config.DATA
    index_path = data_dir / "index.sqlite"
    catalog_path = data_dir / "catalog.json"
    if index_path.exists() and catalog_path.exists():
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    bucket = _gcs_client().bucket(bucket_name)

    if not index_path.exists():
        blob = bucket.blob("index.sqlite")
        if not blob.exists():
            logger.warning("GCS bucket %s has no index.sqlite yet (run `books publish` to populate).", bucket_name)
            return
        tmp = index_path.with_suffix(".sqlite.part")
        blob.download_to_filename(str(tmp))
        tmp.replace(index_path)

    if not catalog_path.exists():
        blob = bucket.blob("cards.tar.gz")
        if not blob.exists():
            logger.warning("GCS bucket %s has no cards.tar.gz yet (run `books publish` to populate).", bucket_name)
            return
        tar_bytes = blob.download_as_bytes()
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            tf.extractall(path=data_dir, filter="data")


# ---------------------------------------------------------------- OAuth lock (allowlist of 1)


class AllowlistGoogleProvider(GoogleProvider):
    """Google OAuth proxy restricted to a single verified Google email address."""

    def __init__(self, *, allowed_email: str, **kwargs):
        self._allowed_email = allowed_email.strip().lower()
        if not self._allowed_email:
            raise RuntimeError("ALLOWED_EMAIL must be non-empty")
        super().__init__(**kwargs)

    async def load_access_token(self, token: str):
        access_token = await super().load_access_token(token)
        if access_token is None:
            return None
        email = (access_token.claims.get("email") or "").strip().lower()
        verified = access_token.claims.get("email_verified") in (True, "true", "True")
        if not verified or email != self._allowed_email:
            logger.warning("Rejected authenticated Google user '%s' (verified=%s)", email or "<none>", verified)
            return None
        return access_token


def build_auth_from_env() -> AllowlistGoogleProvider | None:
    """Build Google OAuth lock from environment variables.

    When BOOKS_REQUIRE_AUTH=1 (always set in Cloud Run / Docker), refuses to start
    if any required OAuth setting is missing (fail-closed by design).
    """
    require_auth = os.environ.get("BOOKS_REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes")
    client_id = config.get_secret("GOOGLE_OAUTH_CLIENT_ID")
    client_secret = config.get_secret("GOOGLE_OAUTH_CLIENT_SECRET")
    base_url = os.environ.get("BASE_URL", "").strip().rstrip("/")
    allowed_email = os.environ.get("ALLOWED_EMAIL", "").strip()
    jwt_signing_key = config.get_secret("JWT_SIGNING_KEY")

    if not require_auth and not client_id:
        return None

    missing = [
        name for name, val in (
            ("GOOGLE_OAUTH_CLIENT_ID", client_id),
            ("GOOGLE_OAUTH_CLIENT_SECRET", client_secret),
            ("BASE_URL", base_url),
            ("ALLOWED_EMAIL", allowed_email),
            ("JWT_SIGNING_KEY", jwt_signing_key),
        ) if not val
    ]
    if missing:
        raise RuntimeError(f"Fail-closed: BOOKS_REQUIRE_AUTH is set but missing env/secrets: {', '.join(missing)}")

    storage = None
    if os.environ.get("BOOKS_OAUTH_STORE", "").strip().lower() == "firestore":
        from .oauth_store import FirestoreStore

        storage = FirestoreStore(project=os.environ.get("GCP_PROJECT") or None)

    return AllowlistGoogleProvider(
        allowed_email=allowed_email,
        client_id=client_id,
        client_secret=client_secret,
        base_url=base_url,
        required_scopes=["openid", "https://www.googleapis.com/auth/userinfo.email"],
        client_storage=storage,
        jwt_signing_key=jwt_signing_key,
        cache_ttl_seconds=300,
    )


def _fetch_figure_bytes(book_id: str, local_path: Path) -> tuple[bytes, str]:
    """Read a figure image from local disk (or lazily from GCS) and downscale to <= MAX_MCP_IMAGE_SIDE."""
    if local_path.exists():
        raw = local_path.read_bytes()
        ext = local_path.suffix.lower().lstrip(".")
    else:
        bucket_name = os.environ.get("BOOKS_GCS_BUCKET")
        if not bucket_name:
            raise ToolError(f"Figure image file is not on disk: {local_path.name}")
        blob_path = f"figures/{book_id}/{local_path.name}"
        blob = _gcs_client().bucket(bucket_name).blob(blob_path)
        if not blob.exists():
            raise ToolError(f"Figure image not found in GCS: {blob_path}")
        raw = blob.download_as_bytes()
        ext = local_path.suffix.lower().lstrip(".")

    if ext == "svg":
        doc = pymupdf.open(stream=raw, filetype="svg")
        pix = doc[0].get_pixmap(dpi=150)
    else:
        pix = pymupdf.Pixmap(raw)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if pix.n not in (1, 3):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    scale = min(1.0, MAX_MCP_IMAGE_SIDE / max(pix.width, pix.height))
    if scale < 1.0:
        pix = pymupdf.Pixmap(pix, int(pix.width * scale), int(pix.height * scale), None)
    if ext in ("jpg", "jpeg"):
        return pix.tobytes("jpeg", jpg_quality=85), "jpeg"
    return pix.tobytes("png"), "png"


# ---------------------------------------------------------------- server instructions


def _build_instructions() -> str:
    try:
        shelf = lib.books()["books"]
        n = len(shelf)
        non_en = [f"{b['title']} ({b['language']})" for b in shelf if b["language"] not in ("eng", "en", "?")]
        lang_line = (
            f"Non-English books: {'; '.join(non_en)}. English queries find their passages; "
            "quote the original text and translate if helpful.\n"
            if non_en else ""
        )
    except Exception:
        n = 0
        lang_line = ""

    return (
        f"Personal book library ({n} books, split into chapters and ~400-word passages with stable citation IDs "
        "`book:section:seq`, e.g. `thinking-in-systems:017:003`).\n\n"
        "Research workflow (zoom in, then read):\n"
        "1. Shelf: `books()` lists every book and thesis (`full=True` adds what each is good for).\n"
        "2. Find: `search(query)` runs hybrid keyword + semantic search. Use `per_book=2` for comparative or "
        "cross-author questions; leave `per_book=0` for specific lookups.\n"
        "3. Orient: `book(ref)` gives summary, thesis, and chapters; `chapter('BOOK:N')` gives key points with "
        "passage IDs, concepts, numbers, and figures.\n"
        "4. Read: `read(chunk_id, before=1, after=1)` returns the EXACT author text and a `Cite as:` line.\n"
        "5. Connect: `related(concept)` maps shared ideas across books.\n"
        "6. Figures: `figure('BOOK:fig-NNN')` gives chart data/tables/Mermaid; pass `include_image=True` to see the image.\n\n"
        "Strict rules:\n"
        "- Quote ONLY text returned by `read()`. Search snippets are fragments; book/chapter/figure summaries are "
        "machine-written navigation aids, NEVER the author's words.\n"
        "- Cite every claim with the `Cite as:` line or passage ID in brackets `[book:sec:seq]`.\n"
        "- Blockquotes starting `[fig-NNN · type]` inside a passage are machine-written figure descriptions, not the author.\n"
        "- If the library does not cover a topic, say so explicitly; never blend general knowledge without marking it.\n"
        f"{lang_line}"
    )


# ---------------------------------------------------------------- server factory


def create_server(auth=None, local: bool = False) -> FastMCP:
    """local=True is the stdio server: it reads this machine's data/ and needs no login."""
    if not local:
        ensure_cloud_data()
        if auth is None:
            auth = build_auth_from_env()
    mcp = FastMCP(
        name="books",
        instructions=_build_instructions(),
        auth=auth,
    )

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_request: Request) -> JSONResponse:
        ready = (config.DATA / "index.sqlite").exists() and (config.DATA / "catalog.json").exists()
        return JSONResponse({"ok": True, "data_loaded": ready, "auth_enabled": auth is not None})

    @mcp.tool(annotations=_READ_ONLY)
    def books(
        full: Annotated[bool, Field(description="Include 'use_for' guidance on what each book is a good source for.")] = False,
    ) -> str:
        """List every book on the shelf with its ID, authors, language, length, and thesis.

        Start here when you do not know which books cover a topic. Book theses are machine-written
        navigation aids—always call `read(chunk_id)` before quoting or citing claims."""
        return _for_mcp(present.books(lib.books(), full=full))

    @mcp.tool(annotations=_READ_ONLY)
    def book(
        book: Annotated[str, Field(description="Book ID, or any unambiguous part of its title or author (e.g. 'meadows', 'thinking in systems').")],
    ) -> str:
        """Get one book's summary, thesis, top concepts, and full chapter list with one-line summaries.

        Use this for 'what does book X argue?' or to find which chapter (`BOOK:N`) to inspect next.
        Summaries are machine-written navigation aids; call `read(chunk_id)` for exact quotes."""
        try:
            return _for_mcp(present.book(lib.book(book)))
        except lib.NotFound as e:
            raise ToolError(str(e)) from None

    @mcp.tool(annotations=_READ_ONLY)
    def chapter(
        ref: Annotated[str, Field(description="Chapter reference as `BOOK:SECTION`, e.g. 'thinking-in-systems:17' or 'meadows:17'.")],
    ) -> str:
        """Get a chapter's structured index card: summary, key points with passage IDs, concepts,
        entities, stated numbers/dates, questions answered, and figures.

        Use this to understand a chapter's argument and pick exact passage IDs to open with `read()`.
        Cards are machine-written—never quote them as the author's words."""
        try:
            return _for_mcp(present.chapter(lib.chapter(ref)))
        except (lib.NotFound, ValueError) as e:
            raise ToolError(str(e)) from None

    @mcp.tool(annotations=_READ_ONLY)
    def search(
        query: Annotated[str, Field(description="Natural-language question or phrase. Works across languages: an English question finds passages in other languages.")],
        book: Annotated[str | None, Field(description="Optional book ID, title, or author fragment to restrict search to one book.")] = None,
        k: Annotated[int, Field(ge=1, le=25, description="Number of passages to return (default 8; use 12-15 for broad research).")] = 8,
        per_book: Annotated[int, Field(ge=0, le=10, description="Max hits per book (0 = no cap). Set per_book=2 for comparative/cross-author questions; leave 0 for specific lookups.")] = 0,
        mode: Annotated[str, Field(description="Search mode: 'hybrid' (default, keyword + semantic), 'semantic', or 'keyword'.")] = "hybrid",
        notes: Annotated[bool, Field(description="Include endnotes and appendices (`back` sections) in addition to body chapters.")] = False,
    ) -> str:
        """Search every passage in the library by meaning and keywords, across languages.

        CRITICAL: Returned snippets are fragments for navigation only—ALWAYS call `read(chunk_id)`
        before quoting or citing a passage. Set `per_book=2` for comparative cross-author questions so
        one book cannot dominate the results; keep `per_book=0` for specific lookups."""
        try:
            return _for_mcp(present.search(lib.search(query, k=k, book=book, mode=mode, notes=notes, per_book=per_book)))
        except lib.NotFound as e:
            raise ToolError(str(e)) from None

    @mcp.tool(annotations=_READ_ONLY)
    def read(
        chunk_id: Annotated[str, Field(description="Exact passage ID from search/chapter, e.g. 'thinking-in-systems:017:003'.")],
        before: Annotated[int, Field(ge=0, le=5, description="Number of preceding passages to include for context (0-5).")] = 0,
        after: Annotated[int, Field(ge=0, le=5, description="Number of following passages to include for context (0-5).")] = 0,
    ) -> str:
        """Read the EXACT verbatim text of a passage (plus optional surrounding passages) and get its
        ready-made `Cite as:` citation line and `Prev`/`Next` passage IDs.

        This is the ONLY authoritative source for direct quotes and factual claims. Note that
        blockquotes starting `[fig-NNN · type]` are machine-written figure descriptions, not the author."""
        try:
            return _for_mcp(present.read(lib.read(chunk_id, before=before, after=after)))
        except lib.NotFound as e:
            raise ToolError(str(e)) from None

    @mcp.tool(annotations=_READ_ONLY)
    def related(
        concept: Annotated[str, Field(description="Concept phrase to look up across books (e.g. 'feedback loop', 'liquidity', 'leverage point').")],
        limit: Annotated[int, Field(ge=1, le=25, description="Max matching concepts to return.")] = 10,
        min_books: Annotated[int, Field(ge=1, le=10, description="Require the concept to appear in at least this many books (use 2 for cross-book links).")] = 1,
    ) -> str:
        """Find where an idea or concept appears across different books, with chapter references to open.

        Great starting point for cross-book synthesis and discovering unexpected connections between authors.
        Follow up with `chapter('BOOK:N')` and `read(chunk_id)` to verify exact arguments."""
        return _for_mcp(present.related(lib.related(concept, limit=limit, min_books=min_books)))

    @mcp.tool(annotations=_READ_ONLY)
    def figure(
        ref: Annotated[str, Field(description="Figure reference as `BOOK:fig-NNN`, e.g. 'thinking-in-systems:fig-002'.")],
        include_image: Annotated[bool, Field(description="Also attach the actual figure image so you can inspect the chart/diagram directly (costs extra vision tokens).")] = False,
    ) -> ToolResult | str:
        """Inspect a chart, table, diagram, or equation from a book.

        Returns the compact text transcription (chart data, Markdown table, Mermaid diagram, or LaTeX)
        by default. Pass `include_image=True` only when you need to visually verify details on the original image."""
        try:
            info = lib.figure(ref)
        except lib.NotFound as e:
            raise ToolError(str(e)) from None
        text = _for_mcp(present.figure(info))
        if not include_image:
            return text
        book_id = info["ref"].rsplit(":", 1)[0]
        raw, fmt = _fetch_figure_bytes(book_id, Path(info["image"]))
        img = Image(data=raw, format=fmt)
        return ToolResult(content=[TextContent(type="text", text=text), img.to_image_content()])

    # ---------------------------------------------------------------- MCP Prompts (CLI research discipline)

    @mcp.prompt()
    def research_topic(topic: str) -> str:
        """Deep, cited research on a topic across the user's entire library."""
        return (
            f"Research the following topic thoroughly using the user's personal book library: **{topic}**\n\n"
            "Follow this exact research workflow:\n"
            "1. Call `related()` with key concepts from the topic (and `books()` if needed) to map which books engage with it.\n"
            "2. Run `search(query, per_book=2, k=10)` (plus 1-2 targeted follow-up searches if the topic has distinct angles or synonyms).\n"
            "3. For the most relevant chapters, call `chapter('BOOK:N')` to see how each passage fits the author's wider argument.\n"
            "4. Call `read(chunk_id, before=1, after=1)` on the 3-6 strongest passages—NEVER quote from search snippets or chapter cards.\n"
            "5. If a passage references a key chart or table, call `figure('BOOK:fig-NNN')` (add `include_image=True` only if visual verification matters).\n"
            "6. Synthesize original, non-obvious observations grounded strictly in what you read: cite every claim with the `Cite as:` line "
            "or `[book:sec:seq]`, translate non-English quotes while keeping the original, and explicitly note any gaps the library does not cover."
        )

    @mcp.prompt()
    def compare_authors(question: str, books: str = "") -> str:
        """Compare how two or more authors in the library think about a question or mechanism."""
        scope = f"Focus especially on these books/authors: {books}.\n" if books.strip() else ""
        return (
            f"Compare how different authors in the user's library address this question: **{question}**\n"
            f"{scope}\n"
            "Follow this exact comparative workflow:\n"
            "1. If specific books were named, orient with `book()` on each; otherwise start with `related()` and `search(question, per_book=2, k=12)`.\n"
            "2. For each relevant author, inspect the key `chapter('BOOK:N')` card and call `read(chunk_id, before=1, after=1)` on at least 1-2 anchor passages.\n"
            "3. Structure your answer around:\n"
            "   - **Core framing:** How each author defines the problem or mechanism.\n"
            "   - **Where they agree vs. collide:** Concrete tensions, blind spots, or complementary lenses.\n"
            "   - **Evidence & quotes:** Verbatim quotes ONLY from `read()`, every claim cited with `[book:sec:seq]`.\n"
            "   - **Synthesis:** What emerges only when reading these authors side by side."
        )

    @mcp.prompt()
    def synthesize_book(book: str, focus: str = "") -> str:
        """Synthesize a book's core argument, evidence, and links to the rest of the library."""
        angle = f"Pay special attention to: **{focus}**.\n" if focus.strip() else ""
        return (
            f"Produce a sharp, grounded synthesis of **{book}** from the user's library.\n"
            f"{angle}\n"
            "Follow this workflow:\n"
            "1. Call `book()` to inspect the book's thesis, top concepts, and full chapter outline.\n"
            "2. Open the 3-5 most pivotal chapters (introduction, conclusions, or chapters matching the focus) with `chapter('BOOK:N')`.\n"
            "3. Call `read(chunk_id, before=1, after=1)` on the anchor passages backing the book's central claims and notable data points.\n"
            "4. Call `related(concept, min_books=2)` on 2-3 of the book's top concepts to surface links to other books the user owns.\n"
            "5. Deliver: (a) central thesis and mental model, (b) key arguments & concrete evidence cited verbatim via `read()` with `[book:sec:seq]`, "
            "and (c) how this book connects to or challenges other books on the shelf."
        )

    return mcp


def run_stdio() -> None:
    """Local server over stdin/stdout: only the app that launched it can talk to it."""
    create_server(local=True).run(transport="stdio", show_banner=False)


def client_config() -> dict:
    """The `mcpServers` entry for this folder. No keys in it: they stay in .env."""
    return {"mcpServers": {"books": {
        "command": shutil.which("uv") or "uv",
        "args": ["run", "--project", config.PROJECT_ROOT.as_posix(), "books", "mcp"],
    }}}


def main() -> None:
    auth = build_auth_from_env()
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    port = int(os.environ.get("PORT", "8080"))
    if auth is None and host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"Refusing to serve your library on {host} without a login: anyone who can reach this "
                         "machine could read your books. Set up Google sign-in (BOOKS_REQUIRE_AUTH=1), or use `books mcp`.")
    mcp = create_server(auth=auth)
    mcp.run(transport="http", host=host, port=port, stateless_http=True)


if __name__ == "__main__":
    main()
