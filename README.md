Notes RAG (CLI)

An agentic RAG that indexes your school notes (PDF, PPTX, images of handwritten notes) and lets you query them with citations.

Features
- Recursive ingestion from one or more folders
- PDF: extracts native text; falls back to OCR for scanned PDFs
- PPTX: extracts all slide text
- Images (png/jpg/jpeg): OCR for handwritten/printed notes
- Chunking with overlap; embeddings via Ollama nomic-embed-text
- Vector store: Chroma (persisted locally)
- Q&A using OpenAI Chat models with strict citations (context-only)

Quick start (with uv)
1) System dependencies (recommended for best OCR)
   - Ubuntu/Debian:
     sudo apt-get update && sudo apt-get install -y tesseract-ocr ocrmypdf poppler-utils

   - Arch:
     sudo pacman -S tesseract ocrmypdf poppler

   - macOS (Homebrew):
     brew install tesseract ocrmypdf poppler

2) Python deps using uv
   cd ~/notes-rag
   uv venv
   source .venv/bin/activate
   # Option A: use pyproject
   uv sync
   # Option B: from requirements.txt (equivalent)
   uv pip install -r requirements.txt

3) Configure
   cp config.example.yaml config.yaml
   # Edit NOTES_DIRS to point at your notes folders
   # Ensure you have an OPENAI_API_KEY in your environment for Q&A

4) Models
   ollama pull nomic-embed-text
   export OPENAI_API_KEY=your_key_here

5) Ingest
   uv run -m cli ingest
   # or (after installing the script via `uv pip install -e .`):
   uv run notes-rag ingest

6) Query (simple RAG; context-only)
   uv run -m cli query "What is the definition of uniform continuity?"
   # or
   uv run notes-rag query "What is the definition of uniform continuity?"
   # The model is instructed to use ONLY provided context and to cite EVERY sentence. If no good matches (distance > cutoff), it will say it doesn't know.

7) Agentic reasoning (multi-query + synthesis; context-only)
   uv run -m cli agent "Compare EKF and Unscented Kalman Filter"
   # or
   uv run notes-rag agent "Compare EKF and Unscented Kalman Filter"

Config
- NOTES_DIRS: list of directories to recurse into
- INCLUDE_EXTS: filetypes to index (default: pdf, pptx, png, jpg, jpeg)
- EXCLUDE_GLOBS: optional ignore patterns
- CHUNK_MAX_CHARS / CHUNK_OVERLAP_CHARS: chunking controls
- OLLAMA_EMBED_MODEL: embeddings model (default: nomic-embed-text)
- OPENAI_MODEL: chat model for answers (e.g., gpt-4o-mini, gpt-4o, gpt-4.1-mini)
- CHROMA_MAX_DISTANCE: retrieval cutoff (cosine distance). Lower = stricter. Default 0.35
- CHROMA_RELAX_STEPS: progressive relax cutoffs if too few hits, e.g., [0.45, 0.6]
- CHROMA_MIN_RESULTS: ensure at least this many hits before answering if available (default 2)
- CHROMA_MAX_CANDIDATES: how many candidates to pull from Chroma before filtering (default 20)

OCR notes (handwritten math)
- Tesseract is decent for printed text but weak on handwritten math.
- For substantially better math OCR, consider:
  - Nougat (Meta) for academic PDFs: https://github.com/facebookresearch/nougat
  - MathPix (paid) for LaTeX-quality OCR
  - pix2tex (handwritten math to LaTeX): https://github.com/lukas-blecher/LaTeX-OCR
- This project exposes an OCR hook you can extend (see rag/ocr.py: ocr_image). You can swap in a stronger model later and keep the rest of the pipeline the same.

Citations
- Answers include bracketed source paths and page/chunk ids so you can jump back to the original material.

Data location
- Chroma index is stored under ./chroma_db in this project directory.

License
- MIT
