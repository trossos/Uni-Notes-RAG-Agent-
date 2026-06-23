from __future__ import annotations
import hashlib
import os
from pathlib import Path
from typing import List

from .config import load_config


_cfg = None


def get_cfg():
    global _cfg
    if _cfg is None:
        _cfg = load_config()
    return _cfg


def is_debug() -> bool:
    cfg = get_cfg()
    if os.getenv("NOTES_RAG_DEBUG"):
        return True
    return bool(cfg.get("DEBUG", False))


def dbg(msg: str):
    if is_debug():
        print(f"[debug] {msg}")


def chunk_text(text: str, max_chars: int | None = None, overlap_chars: int | None = None) -> List[str]:
    cfg = get_cfg()
    max_c = max_chars or int(cfg.get("CHUNK_MAX_CHARS", 4000))
    ov = overlap_chars or int(cfg.get("CHUNK_OVERLAP_CHARS", 500))
    if len(text) <= max_c:
        return [text]
    chunks = []
    step = max(1, max_c - ov)
    for start in range(0, len(text), step):
        end = min(start + max_c, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
    return chunks


def embed(text: str) -> list[float]:
    # Lazy import to avoid hard dependency when only testing control flow
    try:
        import ollama  # type: ignore
    except Exception:
        dbg("ollama not available; returning dummy embedding")
        return [0.0]
    cfg = get_cfg()
    model = cfg.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    return ollama.embeddings(model=model, prompt=text)["embedding"]


class _DummyCollection:
    def count(self) -> int:
        return 0

    def query(self, *args, **kwargs):
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def get_client():
    try:
        import chromadb  # type: ignore
    except Exception:
        dbg("chromadb not available; using dummy collection")
        return None
    return chromadb.PersistentClient(path=str((Path(__file__).resolve().parent.parent / "chroma_db")))


def get_collection(client=None, recreate: bool = False):
    cli = client or get_client()
    if cli is None:
        return _DummyCollection()
    name = "notes_corpus"
    if recreate:
        try:
            cli.delete_collection(name)
        except Exception:
            pass
    return cli.get_or_create_collection(name=name)


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()
