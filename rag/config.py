import os
import yaml
from pathlib import Path


DEFAULTS = {
    "NOTES_DIRS": [],
    "INCLUDE_EXTS": [".pdf", ".pptx", ".png", ".jpg", ".jpeg"],
    "EXCLUDE_GLOBS": ["/.git/", "/node_modules/", "/__pycache__/", "/.venv/"],
    "CHUNK_MAX_CHARS": 4000,
    "CHUNK_OVERLAP_CHARS": 500,
    "OLLAMA_EMBED_MODEL": "nomic-embed-text",
    # Chat / answer / judge model served locally by Ollama (replaces OpenAI)
    "OLLAMA_CHAT_MODEL": "minimax-m3",
    "OLLAMA_BASE_URL": "http://localhost:11434",
    # Debug prints
    "DEBUG": False,
    # Answering mode: "extractive" (verbatim quotes, strict) or "attributive" (free-form but cite each sentence)
    "ANSWERING_MODE": "attributive",
    # Retrieval filtering: cosine distance threshold; lower is closer
    "CHROMA_MAX_DISTANCE": 0.35,
    # If too few results after filtering, progressively relax cutoff(s)
    "CHROMA_RELAX_STEPS": [0.45, 0.6],
    # Ensure we keep at least this many results before answering (if available)
    "CHROMA_MIN_RESULTS": 2,
    # Query more candidates from Chroma to improve recall before filtering
    "CHROMA_MAX_CANDIDATES": 5,
    # Eval similarity threshold (cosine sim) for sentence->cited-chunk grounding
    "EVAL_SIM_THRESHOLD": 0.65,
}


def load_config():
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    data = {}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = {**DEFAULTS, **data}

    # Expanduser and resolve paths
    notes_dirs = []
    for p in cfg.get("NOTES_DIRS", []):
        pp = Path(os.path.expanduser(p)).resolve()
        notes_dirs.append(str(pp))
    cfg["NOTES_DIRS"] = notes_dirs
    return cfg
