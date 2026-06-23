from __future__ import annotations
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from .search import search as search_raw
from .search import _relaxed_filter, format_context, attributive_answer, extractive_answer
from .utils import embed, dbg, chat, ensure_ollama
from .config import load_config


# Match any header token like: [source: /path p=5 c=2]
HEADER_TOKEN_RE = re.compile(r"\[source:\s*.*?\s+p=\d+\s+c=\d+\]")


def _cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _split_sentences(text: str) -> List[str]:
    # Hybrid splitter: split on line breaks and sentence-ending punctuation
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    sents: List[str] = []
    for ln in lines:
        parts = re.split(r"(?<=[.!?])\s+", ln)
        for p in parts:
            p = p.strip()
            if p:
                sents.append(p)
    return sents


def _extract_trailing_header(sent: str) -> Optional[str]:
    # Find the last header token anywhere in the sentence
    matches = list(HEADER_TOKEN_RE.finditer(sent))
    if not matches:
        return None
    return matches[-1].group(0)


def _build_context_map(filtered_results) -> Dict[str, Dict[str, object]]:
    # Map header -> {text, meta}
    docs = filtered_results.get("documents", [[]])[0]
    metas = filtered_results.get("metadatas", [[]])[0]
    cmap: Dict[str, Dict[str, object]] = {}
    for d, m in zip(docs, metas):
        hdr = f"[source: {m.get('source')} p={m.get('page')} c={m.get('chunk')}]"
        cmap[hdr] = {"text": d, "meta": m}
    return cmap


def run_pipeline(question: str, n_results: int = 5, mode: str = "attributive") -> Tuple[str, Dict[str, Dict[str, object]], Dict]:
    raw = search_raw(question, n_results=n_results)
    filtered = _relaxed_filter(raw, n_results=n_results)
    ctx, used = format_context(filtered)
    mode_l = (mode or "attributive").lower()
    if mode_l == "extractive":
        ans = extractive_answer(question, ctx)
    else:
        ans = attributive_answer(question, ctx)
    cmap = _build_context_map(filtered)
    return ans, cmap, {"used": used, "context": ctx}


def grounding_metrics(answer: str, context_map: Dict[str, Dict[str, object]], sim_threshold: float = 0.65) -> Dict[str, object]:
    sents = _split_sentences(answer)
    total = len(sents)
    cited = 0
    cited_valid = 0
    sim_hits = 0
    sims: List[float] = []

    for s in sents:
        hdr = _extract_trailing_header(s)
        if hdr:
            cited += 1
            info = context_map.get(hdr)
            if info:
                cited_valid += 1
                # Compare sentence content (without the found header token) to chunk text
                content = s.rsplit(hdr, 1)[0].rstrip(" .)\t\n").strip()
                if content:
                    v1 = embed(content)
                    v2 = embed(info["text"])  # type: ignore
                    sim = _cosine_sim(v1, v2)
                    sims.append(sim)
                    if sim >= sim_threshold:
                        sim_hits += 1

    return {
        "total_sentences": total,
        "cited_sentences": cited,
        "valid_cited_sentences": cited_valid,
        "similarity_hits": sim_hits,
        "avg_similarity": (sum(sims)/len(sims)) if sims else 0.0,
        "similarity_threshold": sim_threshold,
    }


@dataclass
class EvalExample:
    id: str
    question: str
    gold_answer: Optional[str] = None
    gold_points: Optional[List[str]] = None


def load_dataset(path: str) -> List[EvalExample]:
    items: List[EvalExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            items.append(EvalExample(
                id=str(obj.get("id")),
                question=obj.get("question"),
                gold_answer=obj.get("gold_answer"),
                gold_points=obj.get("gold_points"),
            ))
    return items


# Two distinct judging prompts for clarity
JUDGE_GROUNDED_PROMPT = (
    'You are an impartial evaluator. Score the assistant\'s Answer to the Question using ONLY the provided Grounding Context.\n'
    'Rules:\n'
    '- Consider only information supported by the context; penalize unsupported claims.\n'
    '- Score 1 (worst) to 5 (best): correctness, completeness, citation_quality, clarity_concision.\n'
    '- Provide a brief rationale per dimension.\n'
    'Return strict JSON: {"correctness": int, "completeness": int, "citation_quality": int, "clarity_concision": int, "rationale": {dim: string}}. No extra keys.'
)

JUDGE_VS_GOLD_PROMPT = (
    'You are an impartial evaluator. Score the assistant\'s Answer to the Question against the provided Gold Reference ONLY.\n'
    'Rules:\n'
    '- Ignore any external knowledge.\n'
    '- Score 1 (worst) to 5 (best): correctness (agreement with gold), completeness (coverage of key points), clarity_concision.\n'
    '- Provide a brief rationale per dimension.\n'
    'Return strict JSON: {"correctness": int, "completeness": int, "clarity_concision": int, "rationale": {dim: string}}. No extra keys.'
)


def _strip_code_fences(s: str) -> str:
    t = (s or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t.strip()


def _coerce_int(v, default: int = 1) -> int:
    try:
        n = int(float(v))
    except Exception:
        return default
    return max(1, min(5, n))


def _coerce_rationale(v) -> Dict[str, str]:
    if not isinstance(v, dict):
        return {}
    out: Dict[str, str] = {}
    for k, val in v.items():
        out[str(k)] = "" if val is None else str(val)
    return out


def _parse_judge_json(txt: str) -> Optional[Dict[str, object]]:
    txt = _strip_code_fences(txt)
    if not txt:
        return None
    # Try a few extraction strategies: direct, first {...} block, or last {...} block
    candidates = [txt]
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        candidates.append(txt[first:last + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def _call_ollama_judge(system_prompt: str, user_content: str, model: str) -> Dict[str, object]:
    try:
        ensure_ollama()
    except RuntimeError as e:
        return {"error": str(e)}
    try:
        txt = chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            model=model,
            temperature=0.0,
        )
    except Exception as e:
        return {"error": str(e)}
    obj = _parse_judge_json(txt)
    if obj is None:
        return {"error": "parse_failed", "raw": txt}
    return obj


JUDGE_GROUNDED_SCHEMA_HINT = (
    "Return strict JSON with integer scores 1-5 for: correctness, completeness, citation_quality, clarity_concision. "
    "Also include a 'rationale' object mapping each dimension to a short string."
)


def judge_grounded(question: str, answer: str, context_text: str, model: str) -> Dict[str, object]:
    user = (
        "Question:\n" + question +
        "\n\nAnswer:\n" + answer +
        "\n\nGrounding Context (snippets):\n" + context_text
    )
    raw = _call_ollama_judge(JUDGE_GROUNDED_PROMPT + "\n" + JUDGE_GROUNDED_SCHEMA_HINT, user, model)
    if "error" in raw:
        return raw
    return {
        "correctness": _coerce_int(raw.get("correctness")),
        "completeness": _coerce_int(raw.get("completeness")),
        "citation_quality": _coerce_int(raw.get("citation_quality")),
        "clarity_concision": _coerce_int(raw.get("clarity_concision")),
        "rationale": _coerce_rationale(raw.get("rationale")),
    }


JUDGE_VS_GOLD_SCHEMA_HINT = (
    "Return strict JSON with integer scores 1-5 for: correctness, completeness, clarity_concision. "
    "Also include a 'rationale' object mapping each dimension to a short string."
)


def judge_vs_gold(question: str, answer: str, gold_answer: str, model: str) -> Dict[str, object]:
    user = (
        "Question:\n" + question +
        "\n\nAnswer:\n" + answer +
        "\n\nGold Reference:\n" + gold_answer
    )
    raw = _call_ollama_judge(JUDGE_VS_GOLD_PROMPT + "\n" + JUDGE_VS_GOLD_SCHEMA_HINT, user, model)
    if "error" in raw:
        return raw
    return {
        "correctness": _coerce_int(raw.get("correctness")),
        "completeness": _coerce_int(raw.get("completeness")),
        "clarity_concision": _coerce_int(raw.get("clarity_concision")),
        "rationale": _coerce_rationale(raw.get("rationale")),
    }


# Simple text overlap F1 and embedding similarity vs gold

def _tokenize(s: str) -> List[str]:
    return re.findall(r"\w+", (s or "").lower())


def text_f1(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    prec = inter / len(sa)
    rec = inter / len(sb)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def semantic_similarity(a: str, b: str) -> float:
    va, vb = embed(a), embed(b)
    return _cosine_sim(va, vb)


def points_coverage(answer: str, points: List[str], th: float = 0.65) -> Dict[str, object]:
    covered = 0
    sims: List[float] = []
    for p in points or []:
        sim = semantic_similarity(answer, p)
        sims.append(sim)
        if sim >= th:
            covered += 1
    total = len(points or [])
    return {"covered": covered, "total": total, "coverage_ratio": (covered/total) if total else None, "avg_sim": (sum(sims)/len(sims)) if sims else 0.0}


def run_eval(dataset_path: str, out_path: Optional[str] = None, n_results: int = 5, mode: Optional[str] = None, do_judge: bool = True) -> Dict[str, object]:
    cfg = load_config()
    sim_th = float(cfg.get("EVAL_SIM_THRESHOLD", 0.65))
    model = cfg.get("OLLAMA_CHAT_MODEL", "minimax-m3")
    mode_l = (mode or cfg.get("ANSWERING_MODE", "attributive")).lower()

    ds = load_dataset(dataset_path)
    results = []

    agg = {
        "count": 0,
        "avg_cited_ratio": 0.0,
        "avg_valid_cited_ratio": 0.0,
        "avg_similarity": 0.0,
        "avg_similarity_hit_ratio": 0.0,
        "avg_gold_f1": 0.0,
        "avg_gold_semantic": 0.0,
        "avg_gold_points_coverage": 0.0,
    }

    for ex in ds:
        ans, cmap, ctxinfo = run_pipeline(ex.question, n_results=n_results, mode=mode_l)
        m = grounding_metrics(ans, cmap, sim_threshold=sim_th)
        out = {
            "id": ex.id,
            "question": ex.question,
            "answer": ans,
            "grounding": m,
            "used_sources": ctxinfo.get("used"),
        }
        # Gold-based metrics (answer quality vs canonical reference)
        if ex.gold_answer:
            f1 = text_f1(ans, ex.gold_answer)
            sem = semantic_similarity(ans, ex.gold_answer)
            out["gold_metrics"] = {"f1": f1, "semantic": sem}
            agg["avg_gold_f1"] += f1
            agg["avg_gold_semantic"] += sem
        if ex.gold_points:
            pc = points_coverage(ans, ex.gold_points, th=sim_th)
            out.setdefault("gold_metrics", {})["points_coverage"] = pc
            if pc["coverage_ratio"] is not None:
                agg["avg_gold_points_coverage"] += pc["coverage_ratio"]

        if do_judge:
            # Two judges: groundedness (answer vs context) and quality vs gold
            j = {"grounded": judge_grounded(ex.question, ans, ctxinfo.get("context", ""), model)}
            if ex.gold_answer:
                j["vs_gold"] = judge_vs_gold(ex.question, ans, ex.gold_answer, model)
            out["judge"] = j

        results.append(out)

        # aggregate
        agg["count"] += 1
        t = max(1, m["total_sentences"])  # avoid /0
        agg["avg_cited_ratio"] += m["cited_sentences"]/t
        agg["avg_valid_cited_ratio"] += m["valid_cited_sentences"]/t
        agg["avg_similarity"] += m["avg_similarity"]
        ch = max(1, m["cited_sentences"]) if m["cited_sentences"] else 1
        agg["avg_similarity_hit_ratio"] += (m["similarity_hits"]/ch)

    # finalize averages
    n = max(1, agg["count"])
    for k in ["avg_cited_ratio", "avg_valid_cited_ratio", "avg_similarity", "avg_similarity_hit_ratio", "avg_gold_f1", "avg_gold_semantic", "avg_gold_points_coverage"]:
        agg[k] = agg[k] / n

    report = {"summary": agg, "results": results, "mode": mode_l, "n_results": n_results, "sim_threshold": sim_th}

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Also write a small summary file
        with open(str(Path(out_path).with_suffix(".summary.json")), "w", encoding="utf-8") as f:
            f.write(json.dumps(report["summary"], indent=2))

    return report
