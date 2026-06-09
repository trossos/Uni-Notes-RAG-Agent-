from __future__ import annotations
import os
import shutil
from pathlib import Path
from typing import Optional

import pytesseract
from PIL import Image


def have_ocrmypdf() -> bool:
    return shutil.which("ocrmypdf") is not None


def ocr_pdf_to_text_layer(input_pdf: str, output_pdf: str) -> bool:
    """Run ocrmypdf to add a text layer. Returns True on success."""
    if not have_ocrmypdf():
        return False
    import subprocess
    try:
        subprocess.run(
            [
                "ocrmypdf",
                "--skip-text",
                "--rotate-pages",
                "--deskew",
                "--clean-final",
                "--optimize", "0",
                input_pdf,
                output_pdf,
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return True
    except Exception:
        return False


def ocr_image(img: Image.Image, psm: int = 6) -> str:
    """OCR a single PIL image to text using Tesseract.

    Note: Handwritten math is difficult for Tesseract; consider swapping this
    function with a stronger model (Nougat, MathPix, pix2tex) if needed.
    """
    # Try math-friendly lang if available; fallback to eng only
    configs = [f"--psm {psm} -l eng+equ", f"--psm {psm} -l eng"]
    last_err = None
    for cfg in configs:
        try:
            return pytesseract.image_to_string(img, config=cfg)
        except Exception as e:
            last_err = e
    return f"[ocr error] {last_err}"
