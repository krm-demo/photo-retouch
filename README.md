# photo-retouch

**👉 [Before / after gallery](GALLERY.md)**

Retouch photos with Gemini straight from GitHub: drop photos into `inbox/` → a couple of minutes later the results are in `outbox/`.
An example of Claude and Gemini working together: Claude writes and maintains this repository, Gemini ("Nano Banana") does the image editing.

> ⚠️ This repository is **public**: everything in `inbox/`, `outbox/` and `done/` is visible to anyone.
> For personal or family photos make it private first:
> **Settings → General → Danger Zone → Change visibility → Private**.

## Usage

1. Open `inbox/` → **Add file → Upload files** → drop the photos (works from a phone browser too) → **Commit changes**.
2. Wait 1–3 minutes (**Actions** tab → `retouch`).
3. The results land in `outbox/` as `<name>-retouch.jpg` (the original EXIF, including the capture date, is kept). Originals move to `done/`.

The instruction for Gemini lives in [`prompt.md`](prompt.md). To give a single photo its own instruction,
put a text file with the same name next to it in `inbox/`: `IMG_123.jpg` + `IMG_123.txt`.

Photos that failed stay in `inbox/` — re-run with **Actions → retouch → Run workflow**.

## Keeping the face untouched

Gemini redraws the whole picture, so lips, smile and expression drift a little.
By default (`KEEP_FACE`) the workflow finds the inner-lip contour with MediaPipe on both images and pastes
**only the inside of the mouth** from Gemini's version into the original — everything else stays original.
Gemini's full image is kept in `outbox/raw/` for comparison. Set the repo variable `KEEP_FACE=0` to turn this off.

Reference photos: put 1–3 older photos of the same person into `reference/` — Gemini uses them to match his natural tooth colour.

## Setup (once)

- **Settings → Secrets and variables → Actions → Secrets → New repository secret**:
  `GEMINI_API_KEY` = a key from [Google AI Studio](https://aistudio.google.com) (🔑 → **Create API key**).
- Optional, same page, **Variables** tab: `GEMINI_IMAGE_MODEL` to use another model
  (default `gemini-3-pro-image`, ~$0.13 per photo at 1K–2K, ~$0.24 at 4K; `gemini-3.1-flash-image` is cheaper but changes more)
  and `GEMINI_IMAGE_SIZE` (`1K`, `2K` default, `4K`). Every run prints the image models available to your key.

## How it works

- `.github/workflows/retouch.yml` runs on every push that touches `inbox/`, or manually.
- `scripts/retouch.py` sends each photo plus its instruction to the Gemini API, saves the returned image and moves the original.
- Cost: image models have **no free-tier quota** — billing must be enabled for the key's project (AI Studio → 🔑 → project → Set up billing). Then it is a few cents per photo.
- The model may return a lower resolution than the original, and generative retouching can subtly alter a face — check the results.
