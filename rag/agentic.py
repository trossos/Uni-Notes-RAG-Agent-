from __future__ import annotations
import os
import json
from typing import List, Dict, Tuple

from openai import OpenAI

from .search import search, format_context
from .config import load_config
from .utils import dbg


PLAN_PROMPT = (
    "You are a careful research planner. Given a user task, break it into 1-5 precise retrieval sub-queries that, "
    "when combined, will provide comprehensive coverage for analysis and comparison. Prefer queries that target definitions, core equations, assumptions, advantages/limitations, and examples. "
    "Return a pure JSON array of strings (no commentary)."
)

SYNTH_PROMPT = (
    "You are a rigorous and grounded study assistant. Use ONLY the provided context snippets grouped by subquery. "
    "Compare, contrast, and reason step-by-step when helpful, but do not invent facts. "
    "Every sentence that contains information must end with a citation taken from the bracketed headers in the context, e.g., [source: /path/file.pdf p=5 c=2]. "
    "If relevant information is missing, say: 'Not found in the provided sources: ...' and do not speculate. Be concise."
)


def _get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Export it to enable agentic reasoning.")
    return OpenAI(api_key=api_key)


def propose_queries(task: str, max_queries: int = 5) -> List[str]:
    client = _get_client()
    model = load_config().get("OPENAI_MODEL", "gpt-4o-mini")
    rsp = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": PLAN_PROMPT},
            {"role": "user", "content": task},
        ],
    )
    text = rsp.choices[0].message.content or "[]"
    # Be resilient if model returns code fences
    text = text.strip()
    if text.startswith("```") or text.startswith("```json"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        arr = json.loads(text)
        if not isinstance(arr, list):
            raise ValueError("not a list")
    except Exception:
        # Fallback: split lines
        arr = [s.strip("- •* ") for s in text.splitlines() if s.strip()]
    # Truncate
    arr = arr[:max_queries]
    dbg(f"agent.plan: {arr}")
    return arr


def gather_context(subqueries: List[str], k: int = 4) -> List[Tuple[str, str, list[dict]]]:
    """For each subquery, perform retrieval and return list of (subquery, context, used_metas)."""
    out = []
    for sq in subqueries:
        dbg(f"agent.retrieval: subquery='{sq}' k={k}")
        results = search(sq, n_results=k)
        ctx, used = format_context(results)
        out.append((sq, ctx, used))
    return out


def _strip_code_fences(s: str) -> str:
    t = s.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


def _find_header_before(context: str, idx: int) -> str:
    hdr_pos = context.rfind("[source:", 0, idx)
    if hdr_pos == -1:
        return "[source: unknown]"
    end_pos = context.find("\n", hdr_pos)
    if end_pos == -1:
        end_pos = len(context)
    return context[hdr_pos:end_pos]


def synthesize(task: str, grouped_context: List[Tuple[str, str, list[dict]]]) -> Tuple[str, list[dict]]:
    client = _get_client()
    # Build a structured context block
    parts = []
    used_all: list[dict] = []
    for i, (sq, ctx, used) in enumerate(grouped_context, start=1):
        if not ctx.strip():
            continue
        parts.append(f"[Subquery Q{i}] {sq}\n\n{ctx}")
        used_all.extend(used)
    big_ctx = "\n\n================\n\n".join(parts) if parts else "(no context found)"
    dbg(f"agent.synthesize: subqueries={len(parts)} context_len={len(big_ctx)}")

    if not big_ctx.strip() or big_ctx == "(no context found)":
        return ("I don't know based on the provided sources.", used_all)

    mode = load_config().get("ANSWERING_MODE", "attributive").lower()
    model = load_config().get("OPENAI_MODEL", "gpt-4o-mini")

    if mode == "extractive":
        # Extractive synthesis using quotes validated against context
        prompt = (
            "You must answer strictly in JSON. Extract 3-10 comparative evidence items from the Context to answer the Task.\n"
            "Rules:\n"
            "- Each item must include an exact 'quote' field that is COPY-PASTED verbatim from Context.\n"
            "- Include 'point' (your short comparative/analytical statement).\n"
            "- Use ONLY information present in Context; if insufficient, return an empty JSON array.\n\n"
            "Return format: a JSON array of objects with keys: quote, point. No extra keys."
        )
        rsp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": f"Task:\n{task}\n\nContext grouped by subquery:\n\n{big_ctx}"},
            ],
        )
        txt = rsp.choices[0].message.content or "[]"
        txt = _strip_code_fences(txt)
        try:
            items = json.loads(txt)
            if not isinstance(items, list):
                items = []
        except Exception:
            items = []
        dbg(f"agent.extractive: items_returned={len(items)}")

        validated = []
        for it in items:
            q = (it.get("quote") or "").strip()
            pt = (it.get("point") or "").strip()
            if not q or q not in big_ctx:
                continue
            pos = big_ctx.find(q)
            hdr = _find_header_before(big_ctx, pos)
            validated.append((pt, q, hdr))

        dbg(f"agent.extractive: validated_items={len(validated)}")
        if not validated:
            return ("I don't know based on the provided sources.", used_all)

        lines = []
        for pt, q, hdr in validated:
            lines.append(f"- {pt} {hdr}\n  Evidence: \"{q}\"")
        return ("\n".join(lines), used_all)

    else:
        # Attributive (free-form but must cite each sentence using provided headers)
        SYNTH_ATTRIB_PROMPT = (
            "You are a rigorous and grounded study assistant. Use ONLY the provided context snippets grouped by subquery. "
            "Compare and contrast precisely. Every sentence containing information must end with a citation taken from the bracketed headers in the context, e.g., [source: /path/file.pdf p=5 c=2]. "
            "If relevant information is missing, say: 'I don't know based on the provided sources.' Be concise."
        )
        messages = [
            {"role": "system", "content": SYNTH_ATTRIB_PROMPT},
            {"role": "user", "content": f"Task: {task}\n\nContext grouped by subquery:\n\n{big_ctx}"},
        ]
        rsp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=messages,
        )
        ans = rsp.choices[0].message.content.strip()
        return ans, used_all


def run_agent(task: str, k: int = 4, max_queries: int = 5) -> Tuple[str, list[dict], List[str]]:
    subs = propose_queries(task, max_queries=max_queries)
    ctxs = gather_context(subs, k=k)
    ans, used = synthesize(task, ctxs)
    return ans, used, subs
