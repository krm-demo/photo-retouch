"""Retouch photos from inbox/ with Gemini and put the results into outbox/.

For every image in inbox/:
  * the instruction is inbox/<name>.txt if it exists, otherwise prompt.md;
  * images in reference/ (if any) are sent along as references of the same
    person, e.g. older photos showing his natural tooth colour;
  * with KEEP_FACE on (default), only the inside of the mouth is taken from
    Gemini's image and pasted into the original, so lips, smile and expression
    stay untouched (see scripts/mouth.py); Gemini's full image is kept in
    outbox/raw/ for comparison;
  * the result is saved as outbox/<name>-retouch.jpg with the original EXIF;
  * inbox/<name>.face ("x y", fractions) optionally points at the face to fix;
  * the original (and its .txt/.face) is moved to done/.

Environment:
  GEMINI_API_KEY      required, from https://aistudio.google.com
  GEMINI_IMAGE_MODEL  optional, default gemini-3-pro-image
  GEMINI_IMAGE_SIZE   optional, 1K / 2K / 4K, default 2K
  KEEP_FACE           optional, "0" to keep Gemini's full image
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
INBOX, OUTBOX, DONE, REFS = ROOT / "inbox", ROOT / "outbox", ROOT / "done", ROOT / "reference"
RAW = OUTBOX / "raw"
DEFAULT_PROMPT = ROOT / "prompt.md"
MODEL = os.environ.get("GEMINI_IMAGE_MODEL") or "gemini-3-pro-image"  # empty repo var -> default
IMAGE_SIZE = os.environ.get("GEMINI_IMAGE_SIZE") or "2K"
KEEP_FACE = (os.environ.get("KEEP_FACE") or "1") != "0"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def images_in(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTS)


def prompt_for(photo: Path) -> str:
    own = photo.with_suffix(".txt")
    src = own if own.exists() else DEFAULT_PROMPT
    return src.read_text(encoding="utf-8").strip()


def load(path: Path, max_side: int | None = None) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side:
        img.thumbnail((max_side, max_side))
    return img


def ask_gemini(client: genai.Client, prompt: str, photo: Image.Image,
               refs: list[Image.Image]) -> Image.Image | None:
    contents: list = [prompt, "PHOTO TO EDIT:", photo]
    if refs:
        contents.append(
            "REFERENCE PHOTOS of the same man, taken years ago. Use them ONLY to see the natural "
            "colour and look of his own teeth; do not copy anything else from them:")
        contents.extend(refs)
    config = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(image_size=IMAGE_SIZE),
    )
    try:
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)
    except Exception as e:
        if "image_size" not in str(e) and "imageSize" not in str(e):
            raise
        # the model does not support image_size -> retry with defaults
        response = client.models.generate_content(
            model=MODEL, contents=contents,
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    for cand in response.candidates or []:
        for part in (cand.content.parts if cand.content else []) or []:
            if part.inline_data and part.inline_data.data:
                return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
    print(f"  ✗ model returned no image: {getattr(response, 'text', '')!r}")
    return None


def retouch(client: genai.Client, photo: Path, refs: list[Image.Image]) -> bool:
    exif = Image.open(photo).info.get("exif")
    original = load(photo)
    raw = RAW / f"{photo.stem}-gemini.jpg"
    if KEEP_FACE and raw.exists():
        # Gemini already answered for this photo (e.g. post-processing changed): reuse, don't pay twice.
        # Delete outbox/raw/<name>-gemini.jpg to force a new Gemini call.
        edited = Image.open(raw).convert("RGB")
        print(f"  reusing {raw.relative_to(ROOT)}")
    else:
        edited = ask_gemini(client, prompt_for(photo), original, refs)
    if edited is None:
        return False
    note = "full Gemini image"
    if KEEP_FACE:
        RAW.mkdir(parents=True, exist_ok=True)
        if not raw.exists():
            edited.save(raw, "JPEG", quality=92)
        from mouth import keep_face  # heavy import only when needed
        hint = None
        face = photo.with_suffix(".face")
        if face.exists():  # "x y" as fractions of width/height: whose mouth to fix
            x, y = (float(v) for v in face.read_text().split()[:2])
            hint = (x, y)
        edited, note = keep_face(original, edited, hint=hint)
    out = OUTBOX / f"{photo.stem}-retouch.jpg"
    kwargs = {"quality": 93}
    if exif:
        kwargs["exif"] = exif
    edited.save(out, "JPEG", **kwargs)
    print(f"  ✓ {out.relative_to(ROOT)}  ({edited.width}x{edited.height}; {note})")
    return True


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY is not set (repo Settings → Secrets → Actions).")
        return 1
    OUTBOX.mkdir(exist_ok=True)
    DONE.mkdir(exist_ok=True)
    photos = images_in(INBOX)
    if not photos:
        print("inbox/ is empty — nothing to do.")
        return 0
    refs = [load(p, 1536) for p in images_in(REFS)[:3]]
    client = genai.Client()
    print(f"model: {MODEL}, size: {IMAGE_SIZE}, keep face: {KEEP_FACE}, references: {len(refs)}")
    try:
        image_models = sorted(m.name for m in client.models.list() if "image" in m.name)
        print("image models available:", ", ".join(image_models) or "(none listed)")
    except Exception as e:
        print(f"could not list models: {e}")

    failed = 0
    for i, photo in enumerate(photos):
        print(f"• {photo.name}")
        try:
            ok = retouch(client, photo, refs)
        except Exception as e:  # network, quota, safety block ...
            msg = str(e)
            if "RESOURCE_EXHAUSTED" in msg or " 429" in msg:
                print("  ✗ quota exceeded (429): check billing/credits for the key's project in AI Studio.")
                print("    Stopping to avoid more failed calls.")
                failed += len(photos) - i
                break
            print(f"  ✗ {type(e).__name__}: {msg[:300]}")
            ok = False
        if ok:
            shutil.move(photo, DONE / photo.name)
            for side in (photo.with_suffix(".txt"), photo.with_suffix(".face")):
                if side.exists():
                    shutil.move(side, DONE / side.name)
        else:
            failed += 1
    print(f"done: {len(photos) - failed} ok, {failed} failed (failed ones stay in inbox/)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
