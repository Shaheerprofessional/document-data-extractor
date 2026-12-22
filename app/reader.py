"""PDF / image -> text.
PDF text layer first, Tesseract OCR for scans and photos (JPG, PNG, WEBP, BMP, TIFF, GIF),
and a vision LLM for handwriting (Tesseract cannot read handwriting)."""
import base64
import functools
import io
import os

import numpy as np
import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageOps

MAX_PAGES = 5
MIN_CONFIDENCE = 55  # below this, Tesseract output is treated as unreliable


def prepare(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.width < 1600:
        img = img.resize((1600, int(img.height * 1600 / img.width)), Image.LANCZOS)
    return img


def tesseract(img):
    gray = ImageOps.autocontrast(img.convert("L"))
    d = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    confs = [float(c) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
    return pytesseract.image_to_string(gray), (sum(confs) / len(confs) if confs else 0)


def vision(img):
    """Transcribe a page with a vision LLM (needs ANTHROPIC_API_KEY)."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("Handwriting needs ANTHROPIC_API_KEY to be set (see README)")
    import anthropic
    img = img.copy()
    img.thumbnail((1568, 1568))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    try:
        r = anthropic.Anthropic().messages.create(
            model=os.getenv("VISION_MODEL", "claude-sonnet-5-5"), max_tokens=2000,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(buf.getvalue()).decode()}},
                {"type": "text", "text": "Transcribe all text in this image exactly as written, including "
                 "handwriting. Keep line breaks. Output only the transcription."}]}])
    except Exception as e:
        raise RuntimeError(f"handwriting transcription failed: {type(e).__name__}")
    return "".join(b.text for b in r.content if b.type == "text")


def split_lines(img, max_lines=60):
    """Cut a handwritten page into text-line images (TrOCR reads one line at a time)."""
    g = np.asarray(ImageOps.autocontrast(img.convert("L")), dtype=float)
    dark = g < g.min() + (g.max() - g.min()) * 0.5
    ink = dark.sum(axis=1) > 0.004 * g.shape[1]
    bands, start, gap = [], None, 0
    for y, on in enumerate(ink):
        if on:
            start, gap = (y if start is None else start), 0
        elif start is not None:
            gap += 1
            if gap > 12:
                bands.append((start, y - gap))
                start = None
    if start is not None:
        bands.append((start, len(ink) - 1))
    return [img.crop((0, max(a - 8, 0), img.width, min(b + 8, img.height)))
            for a, b in bands if b - a >= 15][:max_lines]


@functools.lru_cache(maxsize=1)
def _trocr():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    name = os.getenv("TROCR_MODEL", "microsoft/trocr-small-handwritten")
    return TrOCRProcessor.from_pretrained(name), VisionEncoderDecoderModel.from_pretrained(name).eval()


def trocr(img):
    """Free, offline handwriting reader (model is downloaded once, then runs locally on CPU)."""
    try:
        import torch
        proc, model = _trocr()
    except ImportError:
        raise RuntimeError("Offline handwriting needs: pip install -r requirements-ml.txt")
    lines = []
    for line in split_lines(img):
        pixels = proc(images=line.convert("RGB"), return_tensors="pt").pixel_values
        with torch.no_grad():
            ids = model.generate(pixels, max_new_tokens=64)
        lines.append(proc.batch_decode(ids, skip_special_tokens=True)[0])
    return "\n".join(lines)


def handwriting(img):
    backend = os.getenv("HANDWRITING_BACKEND") or ("claude" if os.getenv("ANTHROPIC_API_KEY") else "trocr")
    return vision(img) if backend == "claude" else trocr(img)


def read(data: bytes, handwritten: bool = False) -> str:
    try:
        pages = []  # (text layer or None, image or None)
        if data.startswith(b"%PDF"):
            pdf = pdfium.PdfDocument(data)
            for i in range(min(len(pdf), MAX_PAGES)):
                page = pdf[i]
                layer = None if handwritten else page.get_textpage().get_text_range()
                layer = layer if layer and len(layer.strip()) > 20 else None
                pages.append((layer, None if layer else page.render(scale=300 / 72).to_pil()))
        else:
            pages.append((None, Image.open(io.BytesIO(data))))
        out = []
        for layer, img in pages:
            if layer:
                out.append(layer)
                continue
            img = prepare(img)
            if handwritten:
                out.append(handwriting(img))
                continue
            text, conf = tesseract(img)
            if conf < MIN_CONFIDENCE and os.getenv("ANTHROPIC_API_KEY"):
                text = vision(img)  # likely handwriting or a poor photo
            out.append(text)
    except RuntimeError:
        raise
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError("Tesseract OCR is not installed (see README)")
    except Exception as e:
        raise ValueError(f"could not read file: {e}")
    text = "\n".join(out).replace("\r", "").strip()
    if not text:
        raise ValueError("no readable text found in file")
    return text
