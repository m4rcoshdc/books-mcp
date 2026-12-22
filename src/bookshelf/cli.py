"""`books` command-line interface."""

import json
import sys

import typer

from . import catalog as cat
from . import chunk as ch
from . import extract as ex

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

# Windows consoles default to cp1252; book titles are not.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


@app.command()
def build(
    books: list[str] = typer.Argument(None, help="Book ids (default: the whole library)"),
    yes: bool = typer.Option(False, "--yes", help="Accept the cost and run the full build, including summaries and figure data"),
    no_embed: bool = typer.Option(False, "--no-embed", help="Keyword search only: skip embedding"),
    publish_cloud: bool = typer.Option(False, "--publish", help="Sync updated library to Google Cloud Storage at the end"),
):
    """The whole pipeline in one go. Re-runs only redo what changed.

    books build --yes   the full build: extract, figure data, chunk, index, summaries, concept map
    Without --yes       stops short of the summaries and shows what they will cost
    Add a new book:  books build NEW_ID --yes"""
    from . import ai
    from . import embed as emb
    from . import enrich as en
    from . import index as ix
    from . import library as lib
    from . import server

    if yes and ai.problem():
        typer.secho(ai.problem(), fg="red", err=True)
        raise typer.Exit(1)
    if not no_embed and not emb.ready():
        typer.secho("No GEMINI_API_KEY found. Connect Gemini first: copy .env.example to .env, paste your key "
                    "(https://aistudio.google.com/apikey), then run `books build --yes`.", fg="red", err=True)
        raise typer.Exit(1)

    def step(title):
        typer.secho(f"\n== {title}", bold=True)

    restart = lib.server_up()
    if restart:
        typer.echo(f"Stopping the search server so its data can change: {server.stop()}")

    step("catalog")
    catalog_books = cat.build_catalog()
    typer.echo(f"{len(catalog_books)} books in {cat.LIBRARY}")
    try:
        targets = [cat.find_book(b) for b in books] if books else catalog_books
    except KeyError as e:
        raise typer.BadParameter(f"no book {e} in the catalog; `books list` shows the ids") from None

    step("extract")
    for book in targets:
        r = ex.extract_book(book)
        typer.echo(f"  {book['id']:<45} {r.status:<9}" + (f" {r.error}" if r.status == "failed" else ""))
    ids = [b["id"] for b in targets if ex.load_manifest(b["id"])]

    missing = 0  # summaries still to write when the build ends

    def paid(kind):
        nonlocal missing
        items = en.pending(kind, ids)
        e = en.estimate(items)
        usd = e["usd_batch"] * 2
        price = f"~${usd:.2f}" if en.price_known() else (
            f"~{e['input_tokens']:,} tokens in, ~{e['output_tokens']:,} out at {en.MODEL}'s price")
        if not items:
            typer.echo(f"  {kind}: nothing pending")
            return 0.0
        if not yes:
            missing += len(items)
            typer.echo(f"  {kind}: {len(items)} requests, {price} (skipped: add --yes)")
            return usd
        typer.echo(f"  {kind}: {len(items)} requests, {price}")
        r = en.run_now(items, progress=lambda d, t, c: typer.echo(f"\r    {d}/{t}  ${c:.3f}   ", nl=False))
        typer.echo(f"\n    {r['succeeded']} stored, {len(r['failed'])} failed, "
                   + (f"${r['usd']:.3f}" if en.price_known() else f"{r['input_tokens']:,} tokens in, {r['output_tokens']:,} out"))
        for f in r["failed"][:5]:
            typer.secho(f"    ! {f}", fg="yellow")
        missing += len(r["failed"])
        return 0.0

    step(f"figure descriptions ({en.MODEL})")
    pending_usd = paid("figure")

    step("chunk")
    for book_id in ids:
        r = ch.chunk_book(book_id)
        typer.echo(f"  {book_id:<45} {r['status']:<8} {r['chunks']:>5} passages")

    step("index")
    try:
        stats = ix.build(embeddings=not no_embed, progress=lambda d, t, s: typer.echo(
            f"\r  embedded {d:,}/{t:,}  {d / s if s else 0:.1f}/s   ", nl=False))
    except Exception as exc:  # usually the key or its quota
        typer.secho(f"\n  Meaning-search index failed: {type(exc).__name__}: {str(exc)[:200]}\n"
                    "  Check GEMINI_API_KEY and its quota, then re-run (finished passages are cached), "
                    "or use --no-embed for keyword search only.", fg="red")
        raise typer.Exit(1)
    typer.echo(f"\n  {stats}")

    step(f"chapter and book cards ({en.MODEL})")
    pending_usd += paid("chapter")
    pending_usd += paid("book")

    if yes and not no_embed:
        from . import concepts as cm

        step("concept map")
        typer.echo(f"  {cm.build()}")

    if publish_cloud:
        from . import publish as pub

        step("publish to GCS")
        r = pub.publish(progress=lambda d, t, k: typer.echo(f"\r  uploaded {d}/{t}  {k:<45}", nl=False))
        typer.echo(f"\n  {r}")

    step("done")
    if missing:
        cost = f" (~${pending_usd:.2f})" if pending_usd else ""
        typer.echo(f"NOT FINISHED: {missing} summaries are still missing{cost}. Run `books build --yes` to complete the build.")
    typer.echo("Next: `books mcp --config` (connect Claude Desktop and other MCP apps), `books skill` (Claude Code)"
               + (", and restart the server you had running." if restart else "."))


@app.command()
def skill(global_: bool = typer.Option(False, "--global", help="Also install for every Claude Code session"),
          show: bool = typer.Option(False, "--print", help="Print the skill instead of writing it")):
    """Write the Claude Code skill for this library (its books, this folder's path)."""
    from . import skill as sk

    if show:
        typer.echo(sk.render())
        return
    for path in sk.install(global_):
        typer.echo(f"wrote {path}")


@app.command()
def site(open_: bool = typer.Option(False, "--open", help="Open the page in your browser afterwards"),
         serve: bool = typer.Option(False, "--serve", help="Serve it on 127.0.0.1:8790 and save reading status")):
    """Build the bookshelf web page (3D shelf + book overviews) into data/site/."""
    from . import site as st

    out = st.build()
    typer.echo(f"wrote {out}")
    url = f"http://{st.SERVE_HOST}:{st.SERVE_PORT}/" if serve else out.as_uri()
    if open_:
        import webbrowser
        webbrowser.open(url)
    if serve:
        st.serve(log=typer.echo)


@app.command()
def catalog():
    """Phase 0: read Calibre's metadata.db into data/catalog.json."""
    books = cat.build_catalog()
    for b in books:
        fmts = ",".join(b["formats"])
        typer.echo(f"{b['id']:<45} {fmts:<14} {', '.join(b['authors'])[:40]}")
    typer.echo(f"\n{len(books)} books -> {cat.CATALOG_FILE}")


@app.command()
def extract(
    books: list[str] = typer.Argument(None, help="Book ids (default: all)"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-extract even if unchanged"),
):
    """Phase 1: extract books into Markdown sections under data/books/."""
    catalog = cat.load_catalog() or cat.build_catalog()
    if books:
        catalog = [cat.find_book(b) for b in books]
    failed = 0
    for book in catalog:
        typer.echo(f"{book['id']:<45} ", nl=False)
        r = ex.extract_book(book, force=force)
        if r.status == "failed":
            failed += 1
            typer.secho(f"FAILED  {r.error}", fg="red")
            continue
        typer.echo(f"{r.status:<9} {r.source_format:<5} {r.sections:>4} sections {r.words:>8,} words")
        for w in r.warnings:
            typer.secho(f"{'':<46}! {w}", fg="yellow")
    raise typer.Exit(1 if failed else 0)


@app.command()
def chunk(
    books: list[str] = typer.Argument(None, help="Book ids (default: all extracted)"),
    force: bool = typer.Option(False, "--force", "-f", help="Re-chunk even if unchanged"),
):
    """Phase 2: split chapters into citable passages (data/books/<id>/chunks.jsonl)."""
    ids = [cat.find_book(b)["id"] for b in books] if books else [
        b["id"] for b in cat.load_catalog() if ex.load_manifest(b["id"])
    ]
    total = 0
    for book_id in ids:
        r = ch.chunk_book(book_id, force=force)
        total += r["chunks"]
        w = r["words"]
        typer.echo(f"{book_id:<45} {r['status']:<8} {r['chunks']:>5} chunks  "
                   f"words median {w['median']:>3}  min {w['min']:>3}  max {w['max']:>4}")
    typer.echo(f"\n{total:,} chunks")


@app.command("show-chunk")
def show_chunk(chunk_id: str, context: bool = typer.Option(False, "--context", help="Also print context_before")):
    """Print one chunk by id, e.g. thinking-in-systems:007:003."""
    c = ch.find_chunk(chunk_id)
    pages = f"  pp. {c['pages'][0]}-{c['pages'][1]}" if c["pages"] else ""
    typer.echo(f"{c['id']}  ({c['words']} words){pages}\n{' > '.join(c['path'])}\n{c['file']} chars {c['char_range']}\n")
    if context and c["context_before"]:
        typer.secho(f"[before] {c['context_before']}\n", dim=True)
    typer.echo(c["text"])


@app.command()
def index(no_embed: bool = typer.Option(False, "--no-embed", help="Keyword index only (no API key needed)")):
    """Phase 3: build data/index.sqlite (keyword index + Gemini vectors)."""
    from . import index as ix

    def progress(done, total, secs):
        rate = done / secs if secs else 0
        eta = (total - done) / rate / 60 if rate else 0
        typer.echo(f"\r  embedded {done:,}/{total:,}  {rate:.1f}/s  ~{eta:.0f} min left   ", nl=False)

    stats = ix.build(embeddings=not no_embed, progress=progress)
    typer.echo(f"\n{stats}")


# ---------------------------------------------------------------- Phase 5: agent tools
# Each prints compact text by default (cheap for an agent to read) or JSON with --json.

_JSON = typer.Option(False, "--json", help="Raw JSON instead of compact text")


def _emit(tool: str, fn, as_json: bool, **render):
    from . import library as lib
    from . import present

    try:
        result = fn()
    except (lib.NotFound, ValueError) as e:
        if as_json:
            typer.echo(json.dumps({"error": str(e)}, ensure_ascii=False))
        else:
            typer.secho(f"Error: {e}", fg="red", err=True)
        raise typer.Exit(2)
    typer.echo(json.dumps(result, ensure_ascii=False, indent=1) if as_json else getattr(present, tool)(result, **render))


@app.command("library")
def library_cmd(full: bool = typer.Option(False, "--full", help="Also list what each book is a good source for"),
                as_json: bool = _JSON):
    """The shelf: every book with its thesis (and, with --full, what it is good for)."""
    from . import library as lib

    _emit("books", lib.books, as_json, full=full)


@app.command("book")
def book_cmd(book: str = typer.Argument(..., help="Book id, or an unambiguous part of id/title"), as_json: bool = _JSON):
    """One book: summary, thesis, and its chapters with one-line summaries."""
    from . import library as lib

    _emit("book", lambda: lib.book(book), as_json)


@app.command("chapter")
def chapter_cmd(ref: str = typer.Argument(..., help="BOOK:SECTION, e.g. thinking-in-systems:11"), as_json: bool = _JSON):
    """One chapter: summary, key points with passage ids, concepts, data, figures."""
    from . import library as lib

    _emit("chapter", lambda: lib.chapter(ref), as_json)


@app.command()
def search(
    query: str,
    mode: str = typer.Option("hybrid", "--mode", "-m", help="hybrid | keyword | semantic | all (compare)"),
    k: int = typer.Option(8, "--k", "-k", help="Number of results"),
    book: str = typer.Option(None, "--book", "-b", help="Limit to one book (id or part of title)"),
    notes: bool = typer.Option(False, "--notes", help="Also search notes/appendix (back matter)"),
    per_book: int = typer.Option(0, "--per-book", help="Max results per book (e.g. 2 for comparative questions; 0 = no cap)"),
    as_json: bool = _JSON,
):
    """Find passages that answer a question. Each result is a citable passage id.

    Hybrid search needs GEMINI_API_KEY to embed the question, and falls back to
    keyword search (with a note) without it."""
    from . import library as lib

    for m in (["keyword", "semantic", "hybrid"] if mode == "all" else [mode]):
        if mode == "all":
            typer.secho(f"\n== {m} ==", bold=True)
        _emit("search", lambda m=m: lib.search(query, k, book, m, notes, per_book), as_json)


@app.command("read")
def read_cmd(
    chunk_id: str = typer.Argument(..., help="Passage id, e.g. thinking-in-systems:011:028"),
    before: int = typer.Option(0, "--before", "-B", help="Also show N passages before (max 5)"),
    after: int = typer.Option(0, "--after", "-A", help="Also show N passages after (max 5)"),
    around: int = typer.Option(0, "--around", "-C", help="Shorthand for -B N -A N"),
    as_json: bool = _JSON,
):
    """The exact text of a passage, with a ready-made citation."""
    from . import library as lib

    _emit("read", lambda: lib.read(chunk_id, max(before, around), max(after, around)), as_json)


@app.command("related")
def related_cmd(
    concept: str,
    min_books: int = typer.Option(1, "--min-books", help="Only concepts found in at least N books"),
    limit: int = typer.Option(10, "--limit", "-n"),
    as_json: bool = _JSON,
):
    """Where an idea appears across books (concept map from the chapter cards)."""
    from . import library as lib

    _emit("related", lambda: lib.related(concept, limit, min_books), as_json)


@app.command("figure")
def figure_cmd(ref: str = typer.Argument(..., help="BOOK:fig-NNN, e.g. thinking-in-systems:fig-036"),
               as_json: bool = _JSON):
    """What a chart, table, diagram or equation shows, as data."""
    from . import library as lib

    _emit("figure", lambda: lib.figure(ref), as_json)


@app.command()
def mcp(config: bool = typer.Option(False, "--config", help="Print the config to paste into Claude Desktop or another MCP app")):
    """Local MCP server, started by your MCP app (stdio: no network port, no login)."""
    from . import index as ix
    from . import mcp_server as ms

    if config:
        typer.echo(json.dumps(ms.client_config(), indent=2))
        return
    if not ix.INDEX_FILE.exists():
        typer.echo(f"No library at {ix.INDEX_FILE}. Run `books build` first.", err=True)
        raise typer.Exit(1)
    ms.run_stdio()


@app.command()
def serve(
    status: bool = typer.Option(False, "--status", help="Only report whether the server is running"),
    stop: bool = typer.Option(False, "--stop", help="Stop a running server"),
):
    """Optional local HTTP server for scripts: the same tools at 127.0.0.1:8765."""
    from . import server

    if status or stop:
        typer.echo(server.stop() if stop else server.status())
        return
    server.run(log=typer.echo)


enrich_app = typer.Typer(no_args_is_help=True, help="Phase 4: index figures, chapters and books with a small LLM (batch).")
app.add_typer(enrich_app, name="enrich")
_KINDS = ["figure", "chapter", "book"]


def _enrich_books(books: list[str] | None) -> list[str]:
    from . import enrich as en  # noqa: F401

    if books:
        return [cat.find_book(b)["id"] for b in books]
    return [b["id"] for b in cat.load_catalog() if ex.load_manifest(b["id"])]


@enrich_app.command("estimate")
def enrich_estimate(
    kind: str = typer.Option("all", "--kind", help="figure | chapter | book | all"),
    book: list[str] = typer.Option(None, "--book", "-b", help="Book id(s); default all"),
):
    """Count pending requests and estimate their cost (nothing is sent)."""
    from . import enrich as en

    ids = _enrich_books(book)
    for k in (_KINDS if kind == "all" else [kind]):
        e = en.estimate(en.pending(k, ids))
        typer.echo(f"{k:<8} {e['requests']:>5} requests  ~{e['input_tokens']:>10,} in  ~{e['output_tokens']:>9,} out"
                   f"  ~${e['usd_batch']:.2f} (batch)")


@enrich_app.command("submit")
def enrich_submit(
    kind: str = typer.Option(..., "--kind", help="figure | chapter | book"),
    book: list[str] = typer.Option(None, "--book", "-b", help="Book id(s); default all"),
    yes: bool = typer.Option(False, "--yes", help="Actually send (without it: estimate only)"),
    now: bool = typer.Option(False, "--now", help="Direct calls, 8 at a time: minutes, full price (2x batch)"),
):
    """Send pending requests: as a batch (50% price), or directly with --now."""
    from . import enrich as en

    items = en.pending(kind, _enrich_books(book))
    e = en.estimate(items)
    usd = e["usd_batch"] * (2 if now else 1)
    typer.echo(f"{e['requests']} {kind} requests, estimated ${usd:.2f} ({'direct' if now else 'batch'})")
    if not items or not yes:
        if items:
            typer.echo("Add --yes to send.")
        return
    if now:
        def progress(done, total, cost):
            typer.echo(f"\r  {done}/{total} done  ${cost:.3f} so far   ", nl=False)

        r = en.run_now(items, progress=progress)
        typer.echo(f"\n{r['succeeded']} stored, {len(r['failed'])} failed, ${r['usd']:.4f}")
        for f in r["failed"][:20]:
            typer.secho(f"  ! {f}", fg="yellow")
        return
    for batch_id in en.submit(items):
        typer.echo(f"submitted {batch_id}")


@enrich_app.command("collect")
def enrich_collect(wait: bool = typer.Option(False, "--wait", help="Poll until every batch has ended")):
    """Download finished batch results into data/books/<id>/enrich/."""
    from . import enrich as en

    for r in en.collect(wait=wait):
        typer.echo(json.dumps(r))
    typer.echo(f"total spent: {en.spent()}")


@app.command()
def concepts(
    build: bool = typer.Option(False, "--build", help="Rebuild data/concepts.json from the chapter cards"),
    min_books: int = typer.Option(2, "--min-books", help="Only concepts found in at least this many books"),
    find: str = typer.Option(None, "--find", "-f", help="Filter concepts containing this text"),
    limit: int = typer.Option(30, "--limit", "-n"),
):
    """Concept map: ideas that link books, with where each appears."""
    from . import concepts as cm

    if build:
        typer.echo(cm.build())
    shown = 0
    for c in cm.load():
        if c["books"] < min_books:
            continue
        if find and find.lower() not in (c["concept"] + " " + " ".join(c["aliases"])).lower():
            continue
        where = ", ".join(f"{b}:{','.join(str(s) for s in secs)}" for b, secs in c["where"].items())
        typer.secho(f"{c['concept']}  [{c['books']} books, {c['mentions']} mentions]", fg="cyan")
        if c["aliases"]:
            typer.echo(f"    aka: {', '.join(c['aliases'][:8])}")
        typer.echo(f"    {where[:300]}")
        shown += 1
        if shown >= limit:
            break


@enrich_app.command("cancel")
def enrich_cancel():
    """Cancel batches still running (finished results are still collected)."""
    from . import enrich as en

    typer.echo(f"canceled: {en.cancel_open_batches()}")


@enrich_app.command("status")
def enrich_status():
    """Submitted batches and money spent so far."""
    from . import enrich as en

    for j in en.load_jobs():
        typer.echo(f"{j['batch_id']}  {j['status']:<10} {len(j['custom_ids']):>5} requests  {j['submitted_at']}")
    typer.echo(f"spent: {en.spent()}")


eval_app = typer.Typer(no_args_is_help=True, help="Phase 6: measure search quality on a frozen question set.")
app.add_typer(eval_app, name="eval")


def _money(n, t, c):
    typer.echo(f"\r  {n}/{t}  ${c:.3f}   ", nl=False)


@eval_app.command("questions")
def eval_questions(yes: bool = typer.Option(False, "--yes", help="Actually send (without it: estimate only)")):
    """Build the test set: the summary model writes one question per sampled passage (only missing ones)."""
    from . import evals as ev

    r = ev.build_questions(send=yes, progress=_money)
    typer.echo(f"\n{r}")
    if not yes and r.get("pending"):
        typer.echo("Add --yes to send.")


@eval_app.command("judge")
def eval_judge(yes: bool = typer.Option(False, "--yes", help="Actually send (without it: estimate only)")):
    """The summary model grades every mode's top 5 (only pairs not judged before)."""
    from . import evals as ev

    qs = ev.eval_set()
    cands, rows = ev.candidates(qs)
    r = ev.judge(ev.judge_pools(qs, cands, rows), {q["id"]: q for q in qs}, send=yes, progress=_money)
    typer.echo(f"\n{r}")


@eval_app.command("run")
def eval_run(
    remote: bool = typer.Option(False, "--remote", help="Run against your own hosted MCP server (OAuth login)"),
    url: str | None = typer.Option(None, "--url", help="Remote MCP URL (default: BOOKS_MCP_URL)"),
):
    """Score every search mode on the frozen set (local -> report.json, --remote -> report-remote.json)."""
    from . import evals as ev

    if remote:
        r = ev.report_remote(
            url=url,
            progress=lambda d, t, m, ms: typer.echo(f"\r  {d}/{t}  {m:<8}  {ms:5.0f} ms   ", nl=False),
        )
        typer.echo(f"\nRemote: {r['remote_url']}")
    else:
        r = ev.report()

    typer.echo(f"{r['questions']} questions ({r['split']['dev']} dev / {r['split']['test']} test), "
               f"styles {r['styles']}")
    typer.echo(f"\n{'mode':<20} {'split':<5} {'hit@1':>6} {'hit@5':>6} {'hit@10':>6} {'MRR':>6} {'ans@5':>6}")
    for name, splits in r["modes"].items():
        for split, s in splits.items():
            typer.echo(f"{name:<20} {split:<5} {s['hit@1']:>6.2f} {s['hit@5']:>6.2f} {s['hit@10']:>6.2f} "
                       f"{s['mrr']:>6.2f} {s.get('answered@5', 0):>6.2f}")
    if remote:
        typer.echo(f"\nlatency (ms): {r['latency_ms']}")
        if "diff_vs_local_hybrid" in r:
            typer.echo(f"diff vs local hybrid: {r['diff_vs_local_hybrid']}")
        return
    if r["unjudged_pairs"]:
        typer.secho(f"\n{r['unjudged_pairs']} result pairs not judged yet: ans@5 undercounts. "
                    "Run `books eval judge --yes`.", fg="yellow")
    typer.echo(f"\nspent on evals: {r['spent']}")


@app.command("publish")
def publish_cmd(
    bucket: str | None = typer.Option(None, "--bucket", help="GCS bucket name (default: BOOKS_GCS_BUCKET)"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be uploaded without touching GCS"),
    no_prune: bool = typer.Option(False, "--no-prune", help="Do not delete removed figures from GCS"),
):
    """One-way sync of index.sqlite, cards, and figures to Google Cloud Storage."""
    from . import publish as pub

    r = pub.publish(
        bucket_name=bucket,
        dry_run=dry_run,
        prune=not no_prune,
        progress=lambda d, t, k: typer.echo(f"\r  uploaded {d}/{t}  {k:<50}", nl=False),
    )
    if r.get("uploaded"):
        typer.echo("")
    typer.echo(json.dumps(r, indent=2))


@app.command("list")
def list_books():
    """List books and their extraction status."""
    for b in cat.load_catalog():
        m = ex.load_manifest(b["id"])
        status = f"{m['stats']['sections']:>4} sec {m['stats']['words']:>8,} w" if m else "not extracted"
        typer.echo(f"{b['id']:<45} {status}  {b['title'][:50]}")


@app.command()
def outline(book: str):
    """Show a book's section tree."""
    m = ex.load_manifest(cat.find_book(book)["id"])
    if not m:
        raise typer.BadParameter(f"{book} is not extracted yet")
    typer.echo(f"{m['title']} - {', '.join(m['authors'])}\n")
    for s in m["sections"]:
        tag = "" if s["kind"] == "body" else f" [{s['kind']}]"
        typer.echo(f"{s['n']:>4}  {'  ' * (s['depth'] - 1)}{s['title']}{tag}  ({s['words']:,} w)")


if __name__ == "__main__":
    app()
