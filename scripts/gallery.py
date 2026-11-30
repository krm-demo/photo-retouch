"""Build GALLERY.md: a before/after table of every processed photo.

Left column: the original from done/, right column: the result from outbox/.
Run after scripts/retouch.py (the workflow does it automatically).
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DONE, OUTBOX = ROOT / "done", ROOT / "outbox"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def img(path: Path) -> str:
    rel = quote(path.relative_to(ROOT).as_posix())
    return f'<a href="{rel}"><img src="{rel}" width="420"></a>'


def main() -> None:
    rows = []
    for original in sorted(p for p in DONE.iterdir() if p.suffix.lower() in EXTS):
        result = OUTBOX / f"{original.stem}-retouch.jpg"
        if not result.exists():
            continue
        note = original.with_suffix(".txt")
        caption = f"<code>{original.stem}</code>" + (" · own instruction" if note.exists() else "")
        rows.append(f"<tr><td colspan=\"2\">{caption}</td></tr>\n"
                    f"<tr><td>{img(original)}</td><td>{img(result)}</td></tr>")
    text = (
        "# Before / after\n\n"
        f"{len(rows)} photos. Left — original (`done/`), right — retouched (`outbox/`). "
        "Click a picture to open it in full resolution.\n\n"
        "<table>\n<tr><th>Before</th><th>After</th></tr>\n" + "\n".join(rows) + "\n</table>\n"
    )
    (ROOT / "GALLERY.md").write_text(text, encoding="utf-8")
    print(f"GALLERY.md: {len(rows)} pairs")


if __name__ == "__main__":
    main()
