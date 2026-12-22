"""Stage 1 spike: verify Gemini 3.5 Flash-Lite structured cards & benchmark Gemini embeddings
against the local bge-m3 baseline on the 123 frozen eval questions.

Usage:
  uv run python scripts/spike_gemini.py
"""

import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from bookshelf import enrich as en
from bookshelf import evals as ev
from bookshelf import index as ix
from bookshelf.config import CACHE_DIR, DATA, PROJECT_ROOT

# Windows console encoding safety
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

FLASH_MODEL = "gemini-3.5-flash-lite"
FLASH_PRICE_IN, FLASH_PRICE_OUT = 0.30, 2.50  # $ per 1M tokens (standard; Batch = 50% off)

EMB_MODEL = os.environ.get("SPIKE_EMB_MODEL", "gemini-embedding-001")
EMB_DIMS_FULL = 1536
EMB_CACHE = CACHE_DIR / f"spike_{EMB_MODEL.replace('-', '_')}_{EMB_DIMS_FULL}.npz"
EMB_PARTIAL = CACHE_DIR / f"spike_{EMB_MODEL.replace('-', '_')}_{EMB_DIMS_FULL}.partial.npz"
FLASH_CACHE = CACHE_DIR / "spike_flash_lite.json"
OUT_FILE = DATA / "evals" / f"spike_{EMB_MODEL.replace('-', '_')}.json"


def load_gemini_client() -> genai.Client:
    if not os.environ.get("GEMINI_API_KEY"):
        env = PROJECT_ROOT / ".env"
        if env.exists():
            raw = env.read_bytes()
            text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
            for line in text.splitlines():
                k, _, v = line.partition("=")
                if k.strip() == "GEMINI_API_KEY" and v.strip():
                    os.environ["GEMINI_API_KEY"] = v.strip().strip('"').strip("'")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("No GEMINI_API_KEY found in environment or .env")
    return genai.Client()


def run_flash_lite_check(client: genai.Client, book_id: str = "thinking-in-systems") -> dict:
    if FLASH_CACHE.exists():
        print(f"\n=== Part A: Loading cached {FLASH_MODEL} results from {FLASH_CACHE.name} ===")
        return json.loads(FLASH_CACHE.read_text(encoding="utf-8"))
    print(f"\n=== Part A: {FLASH_MODEL} (thinking_level=MINIMAL) on {book_id} ===")
    figs = en.figure_items(book_id)[:5]
    chaps = en.chapter_items(book_id)[:3]
    haiku_figs = en.load_results(book_id, "figure")
    haiku_chaps = en.load_results(book_id, "chapter")

    results = {"model": FLASH_MODEL, "book": book_id, "figures": [], "chapters": [],
               "total_in": 0, "total_out": 0, "total_thoughts": 0}

    for item in figs + chaps:
        schema = en.FIGURE_SCHEMA if item.kind == "figure" else en.CHAPTER_SCHEMA
        parts = []
        for block in item.params["messages"][0]["content"]:
            if block["type"] == "image":
                src = block["source"]
                parts.append(types.Part.from_bytes(
                    data=base64.standard_b64decode(src["data"]),
                    mime_type=src["media_type"],
                ))
            else:
                parts.append(types.Part.from_text(text=block["text"]))

        t0 = time.time()
        resp = client.models.generate_content(
            model=FLASH_MODEL,
            contents=parts,
            config=types.GenerateContentConfig(
                system_instruction=en.SYSTEM,
                response_mime_type="application/json",
                response_json_schema=schema,
                max_output_tokens=item.params["max_tokens"],
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
        )
        dt = time.time() - t0
        card = json.loads(resp.text)
        u = resp.usage_metadata
        in_tok = u.prompt_token_count or 0
        out_tok = u.candidates_token_count or 0
        th_tok = u.thoughts_token_count or 0
        results["total_in"] += in_tok
        results["total_out"] += out_tok
        results["total_thoughts"] += th_tok

        missing = [k for k in schema["required"] if k not in card]
        entry = {
            "key": item.key, "in": in_tok, "out": out_tok, "thoughts": th_tok,
            "seconds": round(dt, 2), "missing_keys": missing, "card": card,
        }
        if item.kind == "figure":
            haiku_type = haiku_figs.get(item.key, {}).get("card", {}).get("type")
            entry["haiku_type"] = haiku_type
            results["figures"].append(entry)
            print(f"  fig {item.key}: type={card['type']} (haiku={haiku_type}) | "
                  f"in={in_tok} out={out_tok} thoughts={th_tok} ({dt:.1f}s) | title={card['title'][:55]}")
        else:
            haiku_kp = len(haiku_chaps.get(item.key, {}).get("card", {}).get("key_points", []))
            entry["haiku_key_points"] = haiku_kp
            results["chapters"].append(entry)
            print(f"  ch  {item.key}: kp={len(card['key_points'])} (haiku={haiku_kp}) concepts={len(card['concepts'])} | "
                  f"in={in_tok} out={out_tok} thoughts={th_tok} ({dt:.1f}s)")

    usd_std = (results["total_in"] * FLASH_PRICE_IN + (results["total_out"] + results["total_thoughts"]) * FLASH_PRICE_OUT) / 1e6
    results["usd_standard"] = round(usd_std, 4)
    results["usd_batch"] = round(usd_std * 0.5, 4)
    print(f"  TOTAL: in={results['total_in']:,} out={results['total_out']:,} thoughts={results['total_thoughts']:,} "
          f"| std=${results['usd_standard']:.4f} batch=${results['usd_batch']:.4f}")
    FLASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    FLASH_CACHE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def _embed_batch(client: genai.Client, texts: list[str], task_type: str, dims: int) -> np.ndarray:
    # gemini-embedding-2 is multimodal: a bare list[str] is merged into ONE Content;
    # wrap each string in its own types.Content to get one vector per text.
    contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
    for attempt in range(12):
        try:
            resp = client.models.embed_content(
                model=EMB_MODEL,
                contents=contents,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=dims),
            )
            assert len(resp.embeddings) == len(texts), f"Expected {len(texts)} embeddings, got {len(resp.embeddings)}"
            return np.array([e.values for e in resp.embeddings], dtype=np.float32)
        except Exception as exc:
            if attempt == 11:
                raise
            msg = str(exc)
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.I)
            wait = min(65.0, float(m.group(1)) + 2.0) if m else min(60.0, 4.0 * (attempt + 1))
            print(f"\n  rate-limited ({type(exc).__name__}), sleeping {wait:.1f}s...", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def embed_all_chunks(client: genai.Client) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    db = ix._connect(ix.INDEX_FILE, vectors=False)
    titles = {r["id"]: r["title"] for r in db.execute("SELECT id, title FROM books")}
    chunk_rows = list(db.execute(
        "SELECT rowid, id, book, kind, path, text FROM chunks ORDER BY rowid"
    ))
    db.close()

    rowids = np.array([r["rowid"] for r in chunk_rows], dtype=np.int32)
    kinds = [r["kind"] for r in chunk_rows]
    rows_map = {r["rowid"]: (r["id"], r["book"]) for r in chunk_rows}

    if EMB_CACHE.exists():
        print(f"\n=== Part B: Loading cached {EMB_MODEL} embeddings from {EMB_CACHE.name} ===")
        data = np.load(EMB_CACHE)
        vecs = data["vecs"]
        assert len(vecs) == len(chunk_rows), "Cache length mismatch"
        return rowids, vecs, kinds, rows_map

    print(f"\n=== Part B: Embedding {len(chunk_rows):,} chunks with {EMB_MODEL} ({EMB_DIMS_FULL}d, paced for 1M TPM) ===")
    texts = [
        ix.embed_text({"path": json.loads(r["path"]), "text": r["text"]}, titles[r["book"]])
        for r in chunk_rows
    ]
    batch_size = 50
    out = np.zeros((len(texts), EMB_DIMS_FULL), dtype=np.float16)
    start_idx = 0
    if EMB_PARTIAL.exists():
        d = np.load(EMB_PARTIAL)
        if len(d["vecs"]) == len(texts):
            out[:] = d["vecs"]
            start_idx = int(d["done"])
            print(f"  resuming from chunk {start_idx:,}/{len(texts):,}")

    t0 = time.time()
    # Paid Tier 1 pacing: emb-001 has higher TPM than emb-2; still pace gently and back off on 429
    min_interval = 0.8 if EMB_MODEL == "gemini-embedding-001" else 1.65
    EMB_CACHE.parent.mkdir(parents=True, exist_ok=True)
    for i in range(start_idx, len(texts), batch_size):
        tb = time.time()
        batch = texts[i:i + batch_size]
        vecs = _embed_batch(client, batch, "RETRIEVAL_DOCUMENT", EMB_DIMS_FULL)
        out[i:i + len(batch)] = vecs.astype(np.float16)
        done = i + len(batch)
        dt = time.time() - t0
        rate = (done - start_idx) / max(dt, 0.1)
        eta = (len(texts) - done) / max(rate, 0.1)
        print(f"\r  embedded {done:,}/{len(texts):,}  ({rate:.0f} chunks/s, elapsed {dt:.0f}s, eta {eta:.0f}s)   ", end="", flush=True)
        if done % 500 == 0 or done == len(texts):
            np.savez(EMB_PARTIAL, rowids=rowids, vecs=out, done=done)
        elapsed_batch = time.time() - tb
        if elapsed_batch < min_interval and done < len(texts):
            time.sleep(min_interval - elapsed_batch)
    print()

    np.savez_compressed(EMB_CACHE, rowids=rowids, vecs=out)
    if EMB_PARTIAL.exists():
        EMB_PARTIAL.unlink()
    print(f"  cached -> {EMB_CACHE} ({EMB_CACHE.stat().st_size / 1e6:.1f} MB)")
    return rowids, out, kinds, rows_map


def eval_embeddings(client: genai.Client) -> dict:
    rowids, raw_vecs, kinds, rows_map = embed_all_chunks(client)
    body_mask = np.array([k == "body" for k in kinds])
    body_rowids = rowids[body_mask]
    body_vecs_full = raw_vecs[body_mask].astype(np.float32)

    qs = ev.eval_set()
    print(f"  embedding {len(qs)} frozen eval questions ({EMB_MODEL}, RETRIEVAL_QUERY)...")
    q_texts = [q["question"] for q in qs]
    q_vecs_full = np.vstack([
        _embed_batch(client, q_texts[i:i + 50], "RETRIEVAL_QUERY", EMB_DIMS_FULL)
        for i in range(0, len(q_texts), 50)
    ])

    # Precompute exact FTS5 keyword candidates once (identical to evals.py)
    db = ix._connect(ix.INDEX_FILE, vectors=False)
    kw_cands = {q["id"]: [r for r, _, _ in ix._keyword(db, q["question"], None, ["body"], ix.POOL)] for q in qs}
    db.close()

    judgments = ev.load_judgments()
    baseline = ev.load_report()
    summary = {"model": EMB_MODEL, "dims": {}}

    for dims in (768, 1024, 1536):
        c_vecs = body_vecs_full[:, :dims]
        c_vecs = c_vecs / np.maximum(np.linalg.norm(c_vecs, axis=1, keepdims=True), 1e-12)
        q_vecs = q_vecs_full[:, :dims]
        q_vecs = q_vecs / np.maximum(np.linalg.norm(q_vecs, axis=1, keepdims=True), 1e-12)

        sims = q_vecs @ c_vecs.T  # (123, n_body)
        cands = {}
        for qi, q in enumerate(qs):
            top_idx = np.argpartition(-sims[qi], ix.POOL)[:ix.POOL]
            top_idx = top_idx[np.argsort(-sims[qi, top_idx])]
            sem_ids = [int(body_rowids[idx]) for idx in top_idx]
            cands[q["id"]] = {"keyword": kw_cands[q["id"]], "semantic": sem_ids}

        dim_res = {"modes": {}, "by_style": {}}
        for mode in ("semantic", "hybrid"):
            ranked = {q["id"]: ev.rank(cands[q["id"]], rows_map, mode=mode) for q in qs}
            dim_res["modes"][mode] = {
                split: ev.summarise([ev.score(q, ranked[q["id"]], judgments.get(q["id"], {}))
                                     for q in qs if split == "all" or q["split"] == split])
                for split in ("dev", "test", "all")
            }
            dim_res["by_style"][mode] = {
                st: ev.summarise([ev.score(q, ranked[q["id"]]) for q in qs if q["style"] == st])
                for st in ("lookup", "paraphrase", "crosslang")
            }
        summary["dims"][str(dims)] = dim_res

    print("\n=== Eval Comparison (all 123 questions: dev=80, test=43) ===")
    header = f"{'Config':<30} {'hit@1':>6} {'hit@5':>6} {'hit@10':>6} {'MRR':>6} {'near@5':>6} {'ans@5':>6} | {'lookup@5':>8} {'para@5':>7} {'xlang@5':>7}"
    print(header)
    print("-" * len(header))

    def show(label, m_all, by_st):
        print(f"{label:<30} {m_all['hit@1']:>6.3f} {m_all['hit@5']:>6.3f} {m_all['hit@10']:>6.3f} "
              f"{m_all['mrr']:>6.3f} {m_all['near@5']:>6.3f} {m_all.get('answered@5', 0):>6.3f} | "
              f"{by_st['lookup']['hit@5']:>8.3f} {by_st['paraphrase']['hit@5']:>7.3f} {by_st['crosslang']['hit@5']:>7.3f}")

    for mode in ("keyword", "semantic", "hybrid"):
        show(f"bge-m3 baseline ({mode})", baseline["modes"][mode]["all"], baseline["by_style"][mode])
    print("-" * len(header))
    for dims in ("768", "1024", "1536"):
        for mode in ("semantic", "hybrid"):
            show(f"{EMB_MODEL} {dims}d ({mode})",
                 summary["dims"][dims]["modes"][mode]["all"],
                 summary["dims"][dims]["by_style"][mode])

    return summary


def main():
    client = load_gemini_client()
    flash = run_flash_lite_check(client)
    emb = eval_embeddings(client)
    OUT_FILE.write_text(json.dumps({"flash_lite": flash, "embeddings": emb}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full spike results -> {OUT_FILE}")


if __name__ == "__main__":
    main()
