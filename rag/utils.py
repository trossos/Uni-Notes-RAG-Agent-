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


def chat(messages: list[dict], model: str | None = None, temperature: float = 0.2, options: dict | None = None) -> str:
    """Call a locally-served Ollama chat model and return the assistant text content.

    Replaces the previous OpenAI-based chat path. Uses OLLAMA_CHAT_MODEL from config
    by default (defaults to ``minimax-m3``).
    """
    try:
        import ollama  # type: ignore
    except Exception as e:  # pragma: no cover - surface clearly to the caller
        raise RuntimeError(f"ollama package not available: {e}")
    cfg = get_cfg()
    chosen_model = model or cfg.get("OLLAMA_CHAT_MODEL", "minimax-m3")
    base_url = cfg.get("OLLAMA_BASE_URL")
    host = {"base_url": base_url} if base_url else None
    kwargs = {"model": chosen_model, "messages": messages, "options": {"temperature": temperature, **(options or {})}}
    if host:
        kwargs["host"] = host["base_url"]
    try:
        rsp = ollama.chat(**kwargs)
    except TypeError:
        # Older ollama-python versions don't accept `host` kwarg the same way; retry
        rsp = ollama.chat(model=chosen_model, messages=messages)
    msg = rsp.get("message") if isinstance(rsp, dict) else None
    if not msg:
        return ""
    content = msg.get("content") or ""
    dbg(f"chat: model={chosen_model} temperature={temperature} response_len={len(content)}")
    return content


def ensure_ollama() -> None:
    """Raise a helpful error early if Ollama isn't reachable / model missing."""
    try:
        import ollama  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "The 'ollama' Python package is required for chat. Install with: uv pip install ollama"
        ) from e
    cfg = get_cfg()
    model = cfg.get("OLLAMA_CHAT_MODEL", "minimax-m3")
    base_url = cfg.get("OLLAMA_BASE_URL")
    try:
        host_kw = {"host": base_url} if base_url else {}
        ollama.show(model, **host_kw)  # type: ignore[arg-type]
    except Exception as e:
        raise RuntimeError(
            f"Could not reach Ollama model '{model}'"
            + (f" at {base_url}" if base_url else "")
            + f". Make sure Ollama is running and the model is pulled (`ollama pull {model}`). Underlying error: {e}"
        ) from e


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
