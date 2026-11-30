"""Retouch photos from inbox/ with Gemini and put the results into outbox/.

For every image in inbox/:
  * the instruction is inbox/<name>.txt if it exists, otherwise prompt.md;
  * the result is saved as outbox/<name>-retouch.jpg (original EXIF, incl. the
    capture date, is copied over);
  * the original (and its .txt) is moved to done/.

Environment:
  GEMINI_API_KEY      required, from https://aistudio.google.com
  GEMINI_IMAGE_MODEL  optional, default gemini-3.1-flash-image
"""
from __future__ import annotations

import io
import os
import shutil
import sys
from pathlib import Path

from google import genai
from google.genai import types
from PIL import Image, ImageOps

try:  # iPhone photos (.heic)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
INBOX, OUTBOX, DONE = ROOT / "inbox", ROOT / "outbox", ROOT / "done"
DEFAULT_PROMPT = ROOT / "prompt.md"
MODEL = os.environ.get("GEMINI_IMAGE_MODEL") or "gemini-3.1-flash-image"  # empty repo var -> default
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def prompt_for(photo: Path) -> str:
    own = photo.with_suffix(".txt")
    src = own if own.exists() else DEFAULT_PROMPT
    return src.read_text(encoding="utf-8").strip()


def retouch(client: genai.Client, photo: Path) -> bool:
    original = Image.open(photo)
    exif = original.info.get("exif")
    response = client.models.generate_content(
        model=MODEL,
        contents=[prompt_for(photo), ImageOps.exif_transpose(original)],
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
    )
    for cand in response.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            if part.inline_data and part.inline_data.data:
                result = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
                out = OUTBOX / f"{photo.stem}-retouch.jpg"
                kwargs = {"quality": 92}
                if exif:
                    kwargs["exif"] = exif
                result.save(out, "JPEG", **kwargs)
                print(f"  ✓ {out.relative_to(ROOT)}  ({result.width}x{result.height})")
                return True
    print(f"  ✗ model returned no image: {getattr(response, 'text', '')!r}")
    return False


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set (repo Settings → Secrets → Actions).")
        return 1
    OUTBOX.mkdir(exist_ok=True)
    DONE.mkdir(exist_ok=True)
    photos = sorted(p for p in INBOX.iterdir() if p.suffix.lower() in EXTS)
    if not photos:
        print("inbox/ is empty — nothing to do.")
        return 0
    client = genai.Client()
    try:
        image_models = sorted(m.name for m in client.models.list() if "image" in m.name)
        print(f"model in use: {MODEL}")
        print("image models available:", ", ".join(image_models) or "(none listed)")
    except Exception as e:
        print(f"could not list models: {e}")
    failed = 0
    for photo in photos:
        print(f"• {photo.name}")
        try:
            ok = retouch(client, photo)
        except Exception as e:  # network, quota, safety block ...
            msg = str(e)
            if "RESOURCE_EXHAUSTED" in msg or " 429" in msg:
                print("  ✗ quota exceeded (429). Free tier has no image quota: enable billing for the")
                print("    key's project in AI Studio, then re-run. Stopping to avoid more failed calls.")
                failed += len(photos) - photos.index(photo)
                break
            print(f"  ✗ {type(e).__name__}: {msg[:300]}")
            ok = False
        if ok:
            shutil.move(photo, DONE / photo.name)
            txt = photo.with_suffix(".txt")
            if txt.exists():
                shutil.move(txt, DONE / txt.name)
        else:
            failed += 1
    print(f"done: {len(photos) - failed} ok, {failed} failed (failed ones stay in inbox/)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
