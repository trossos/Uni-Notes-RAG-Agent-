from __future__ import annotations
import os
from typing import List, Tuple

from openai import OpenAI

from .utils import get_collection, embed, dbg
from .config import load_config


# Grounded free-form answering (attributive): cite every sentence, context-only
SYS_PROMPT_ATTRIBUTIVE = (
    "You are a grounded study assistant. Use ONLY the provided context snippets to answer. "
    "Every sentence that contains information must end with a citation taken from the bracketed headers in the context, e.g., [source: /path p=5 c=2]. "
    "If the context is insufficient, answer: 'I don't know based on the provided sources.' Do NOT use prior knowledge."
)


def search(query: str, n_results: int = 5):
    coll = get_collection()
    if coll.count() == 0:
        dbg("search: collection empty")
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    q_emb = embed(query)
    cfg = load_config()
    max_cand = int(cfg.get("CHROMA_MAX_CANDIDATES", max(n_results, 10)))
    n_req = max(n_results, max_cand)
    dbg(f"search: query='{query}' | request candidates={n_req}")
    # Ask Chroma to return distances and more candidates; we'll filter ourselves
    res = coll.query(
        query_embeddings=[q_emb],
        n_results=n_req,
        include=["documents", "metadatas", "distances"],
    )  # type: ignore
    dists = res.get("distances", [[]])[0]
    if dists:
        ds = ", ".join(f"{d:.3f}" for d in dists[:5] if d is not None)
        dbg(f"search: top distances (first 5): {ds}")
    return res


def _relaxed_filter(results, n_results: int):
    cfg = load_config()
    base = float(cfg.get("CHROMA_MAX_DISTANCE", 0.35))
    relax_list = cfg.get("CHROMA_RELAX_STEPS", []) or []
    try:
        relax_steps = [float(x) for x in relax_list]
    except Exception:
        relax_steps = []
    min_keep = int(cfg.get("CHROMA_MIN_RESULTS", 2))

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]
    triples = list(zip(docs, metas, dists))

    def apply_cutoff(cut):
        kept = [(d, m, dist) for d, m, dist in triples if dist is not None and dist <= cut and d]
        return kept[: n_results]

    dbg(f"filter: candidates={len(triples)} base_cutoff={base} relax={relax_steps} min_keep={min_keep}")
    # Try base cutoff first
    kept = apply_cutoff(base)
    used_cutoff = base if len(kept) >= min_keep else None
    if len(kept) >= min_keep:
        dbg(f"filter: kept {len(kept)} with cutoff {base}")
    else:
        # Relax progressively
        for cut in relax_steps:
            tmp = apply_cutoff(cut)
            if len(tmp) >= min_keep:
                kept = tmp
                used_cutoff = cut
                dbg(f"filter: kept {len(kept)} with relaxed cutoff {cut}")
                break
        # If still too few, fall back to top-n unfiltered (best available)
        if len(kept) < min_keep:
            kept = [(d, m, dist) for d, m, dist in triples if d][: n_results]
            dbg(f"filter: fallback to top-{n_results} unfiltered; kept {len(kept)}")

    if not kept:
        dbg("filter: no results kept after filtering")
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    docs_f, metas_f, dists_f = zip(*kept)
    ds = ", ".join(f"{d:.3f}" for d in list(dists_f)[:5] if d is not None)
    dbg(f"filter: final kept={len(docs_f)} | distances (first 5): {ds}")
    return {"documents": [list(docs_f)], "metadatas": [list(metas_f)], "distances": [list(dists_f)]}


def format_context(results) -> Tuple[str, List[dict]]:
    # Deduplicate by (source, page, chunk) and lightly by (source, page)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    used = []
    parts = []
    seen_sp = set()
    for d, m in zip(docs, metas):
        if not d:
            continue
        src = m.get("source")
        page = m.get("page")
        chunk = m.get("chunk")
        key = (src, page, chunk)
        if key in seen_sp:
            continue
        seen_sp.add(key)
        used.append({"source": src, "page": page, "chunk": chunk})
        header = f"[source: {src} p={page} c={chunk}]"
        parts.append(f"{header}\n{d}")
    dbg(f"format_context: kept {len(parts)} chunks")
    return "\n\n---\n\n".join(parts), used


def _strip_code_fences(s: str) -> str:
    t = s.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


def _find_header_before(context: str, idx: int) -> str:
    # Find the nearest preceding "[source:" header
    hdr_pos = context.rfind("[source:", 0, idx)
    if hdr_pos == -1:
        return "[source: unknown]"
    # Grab until end of line
    end_pos = context.find("\n", hdr_pos)
    if end_pos == -1:
        end_pos = len(context)
    return context[hdr_pos:end_pos]


def extractive_answer(question: str, context: str) -> str:
    """Ask the model to return only quotes (verbatim substrings) + short explanations.
    We then verify quotes occur in context and attach the correct header by position.
    If no context is available, return an explicit 'don't know' without calling the API.
    """
    if not context.strip():
        return "I don't know based on the provided sources."
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "I don't know based on the provided sources."
    client = OpenAI(api_key=api_key)
    model = load_config().get("OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "You must answer strictly in JSON. Extract 2-6 evidence items from the Context that directly support answering the Question. "
        "Rules:\n"
        "- Each item must include an exact 'quote' field that is COPY-PASTED verbatim from Context (no ellipses, no paraphrase).\n"
        "- Also include a brief 'explanation' (your own words) of how the quote answers the question.\n"
        "- Do NOT use any knowledge outside Context. If nothing relevant, return an empty JSON array.\n\n"
        "Return format: a JSON array of objects with keys: quote, explanation. No extra keys, no commentary."
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Question:\n{question}\n\nContext:\n{context}"},
    ]
    try:
        rsp = client.chat.completions.create(model=model, messages=messages, temperature=0.0)
        txt = rsp.choices[0].message.content or "[]"
        txt = _strip_code_fences(txt)
        import json as _json
        items = []
        try:
            items = _json.loads(txt)
            if not isinstance(items, list):
                items = []
        except Exception:
            items = []
        dbg(f"extractive: items_returned={len(items)}")
        validated = []
        for it in items:
            q = (it.get("quote") or "").strip()
            expl = (it.get("explanation") or "").strip()
            if not q or q not in context:
                continue
            # Find citation header by position
            pos = context.find(q)
            header = _find_header_before(context, pos)
            validated.append((expl, q, header))
        dbg(f"extractive: validated_items={len(validated)}")
        if not validated:
            return "I don't know based on the provided sources."
        # Compose answer with explanation + quoted evidence + header
        parts = []
        for expl, q, hdr in validated:
            parts.append(f"- {expl} {hdr}\n  Evidence: \"{q}\"")
        return "\n".join(parts)
    except Exception as e:
        return f"Error calling OpenAI: {e}"


def attributive_answer(question: str, context: str) -> str:
    """Free-form but grounded: require citations per sentence, no outside knowledge, no quote validation."""
    if not context.strip():
        return "I don't know based on the provided sources."
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "I don't know based on the provided sources."
    client = OpenAI(api_key=api_key)
    model = load_config().get("OPENAI_MODEL", "gpt-4o-mini")
    messages = [
        {"role": "system", "content": SYS_PROMPT_ATTRIBUTIVE},
        {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
    ]
    try:
        rsp = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
        ans = rsp.choices[0].message.content.strip()
        dbg(f"attributive: answer_len={len(ans)}")
        return ans
    except Exception as e:
        return f"Error calling OpenAI: {e}"


def query(question: str, n_results: int = 5):
    raw = search(question, n_results=n_results)
    filtered = _relaxed_filter(raw, n_results=n_results)
    ctx, used = format_context(filtered)
    mode = load_config().get("ANSWERING_MODE", "attributive").lower()
    dbg(f"query: mode={mode} n_results={n_results} context_len={len(ctx)} used_chunks={len(used)}")
    if mode == "extractive":
        ans = extractive_answer(question, ctx)
    else:
        ans = attributive_answer(question, ctx)
    return ans, used
