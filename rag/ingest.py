from __future__ import annotations
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import fitz  # PyMuPDF
from pptx import Presentation
from PIL import Image
import io
from tqdm import tqdm
import chromadb

from .config import load_config
from .ocr import ocr_image, ocr_pdf_to_text_layer
from .utils import chunk_text, embed, get_collection, hash_file, dbg


TEXT_EXTS = {".txt", ".md"}


def iter_files(roots: Iterable[str], include_exts: Iterable[str], exclude_globs: Iterable[str]) -> Iterable[Path]:
    lowered_exts = {e.lower() for e in include_exts}
    for root in roots:
        root_p = Path(root)
        if not root_p.exists():
            continue
        for p in root_p.rglob("*"):
            if not p.is_file():
                continue
            path_l = str(p).lower()
            if any(g in path_l for g in exclude_globs):
                continue
            if p.suffix.lower() in lowered_exts:
                yield p


def extract_pdf_text(path: Path) -> List[Tuple[str, dict]]:
    """Return list of (text, metadata) per page.

    If page has little/no text, render to image and OCR.
    """
    results = []
    doc = fitz.open(path)
    # Try ocrmypdf first if no text in the entire doc
    has_any_text = any(len(page.get_text("text").strip()) > 20 for page in doc)
    if not has_any_text and ocr_pdf_to_text_layer(str(path), str(path.with_suffix(".ocr.pdf"))):
        dbg(f"ocrmypdf: added text layer for {path}")
        doc.close()
        path = path.with_suffix(".ocr.pdf")
        doc = fitz.open(path)

    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        # Heuristic: if too little text, rasterize and OCR
        if len(text.strip()) < 40:
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x for better OCR
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = ocr_image(img, psm=6)
            dbg(f"page OCR fallback: {path} page {page_num}")
        md = {"source": str(path), "page": page_num}
        results.append((text, md))
    doc.close()
    return results


def extract_pptx_text(path: Path) -> List[Tuple[str, dict]]:
    prs = Presentation(str(path))
    out = []
    for i, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                t = (shape.text or "").strip()
                if t:
                    texts.append(t)
        if texts:
            out.append(("\n".join(texts), {"source": str(path), "page": i}))
    return out


def extract_image_text(path: Path) -> List[Tuple[str, dict]]:
    img = Image.open(path)
    text = ocr_image(img, psm=6)
    return [(text, {"source": str(path), "page": 1})]


def extract_text(path: Path) -> List[Tuple[str, dict]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_text(path)
    if ext == ".pptx":
        return extract_pptx_text(path)
    if ext in {".png", ".jpg", ".jpeg"}:
        return extract_image_text(path)
    if ext in TEXT_EXTS:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            content = path.read_text(errors="replace")
        return [(content, {"source": str(path), "page": 1})]
    return []


def ingest(rebuild: bool = False):
    cfg = load_config()

    client = chromadb.PersistentClient(path=str((Path(__file__).resolve().parent.parent / "chroma_db")))
    coll = get_collection(client)

    if rebuild:
        try:
            client.delete_collection(coll.name)
        except Exception:
            pass
        coll = get_collection(client, recreate=True)

    include_exts = cfg["INCLUDE_EXTS"] + list(TEXT_EXTS)

    files = list(iter_files(cfg["NOTES_DIRS"], include_exts, cfg["EXCLUDE_GLOBS"]))
    dbg(f"ingest: found {len(files)} files")
    if not files:
        print("No files found to index. Check NOTES_DIRS in config.yaml")
        return

    # Avoid re-embedding unchanged files by keeping a hash in metadata
    existing = coll.get(include=["metadatas"]) or {"ids": [], "metadatas": []}
    seen_hashes = {m.get("file_hash") for m in existing.get("metadatas", []) if m}

    added = 0
    for path in tqdm(files, desc="Indexing"):
        try:
            fhash = hash_file(path)
        except Exception:
            fhash = None
        if fhash and fhash in seen_hashes:
            dbg(f"ingest: skip unchanged {path}")
            continue
        dbg(f"ingest: processing {path}")
        try:
            pages = extract_text(path)
        except Exception as e:
            print(f"[skip] {path}: {e}")
            continue
        dbg(f"ingest: extracted {len(pages)} page(s) from {path}")
        # Chunk and upsert
        ids, embeddings, documents, metadatas = [], [], [], []
        for page_text, md in pages:
            if not page_text or not page_text.strip():
                continue
            chunks = chunk_text(page_text)
            for i, ch in enumerate(chunks):
                emb = embed(ch)
                cid = f"{path}::p{md.get('page',1)}::c{i}"
                ids.append(cid)
                embeddings.append(emb)
                documents.append(ch)
                metadatas.append({
                    **md,
                    "chunk": i,
                    "file_hash": fhash,
                })
        if ids:
            dbg(f"ingest: upserting {len(ids)} chunks for {path}")
            coll.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
            added += len(ids)
    print(f"Added/updated {added} chunks")
