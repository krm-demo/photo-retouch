"""Keep the face exactly as it was: paste back only the inside of the mouth.

Generative models redraw the whole picture, so lips, smile and expression drift.
Here we find the inner-lip contour with MediaPipe Face Landmarker on both the
original and the edited image, align the edited mouth onto the original one and
copy only the pixels inside the ORIGINAL inner-lip contour (teeth, gums,
corners of the mouth). Everything else stays byte-for-byte original.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / ".cache" / "face_landmarker.task"

# FaceMesh indices of the inner lip contour (clockwise loop)
INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,
              324, 318, 402, 317, 14, 87, 178, 88, 95]

_landmarker = None


def _get_landmarker():
    global _landmarker
    if _landmarker is None:
        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
            num_faces=12,
        )
        _landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
    return _landmarker


def _mouths(rgb: np.ndarray) -> list[np.ndarray]:
    """Inner-lip polygons (N x 2, pixel coords) for every face found."""
    h, w = rgb.shape[:2]
    result = _get_landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [np.array([[f[i].x * w, f[i].y * h] for i in INNER_LIPS], np.float32)
            for f in result.face_landmarks]


def keep_face(original: Image.Image, edited: Image.Image, pad: int = 2) -> tuple[Image.Image, str]:
    """Return the original photo with only the mouth interior taken from `edited`."""
    orig = np.array(original.convert("RGB"))
    edit = np.array(edited.convert("RGB").resize(original.size, Image.LANCZOS))

    mouths_o = _mouths(orig)
    if not mouths_o:
        return edited, "no face found — kept Gemini's full image"
    mouths_e = _mouths(edit)

    # The face to fix is the one whose mouth changed the most.
    best, best_diff = None, -1.0
    for poly in mouths_o:
        mask = np.zeros(orig.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
        if mask.sum() == 0:
            continue
        diff = float(np.abs(orig.astype(np.int16) - edit.astype(np.int16))[mask > 0].mean())
        if diff > best_diff:
            best, best_diff = poly, diff
    if best is None:
        return edited, "mouth closed — kept Gemini's full image"

    # Align the edited mouth onto the original one (Gemini may shift it a little).
    warped = edit
    if mouths_e:
        centre = best.mean(axis=0)
        match = min(mouths_e, key=lambda p: np.linalg.norm(p.mean(axis=0) - centre))
        m, _ = cv2.estimateAffinePartial2D(match, best)
        if m is not None:
            warped = cv2.warpAffine(edit, m, (orig.shape[1], orig.shape[0]),
                                    flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)

    mask = np.zeros(orig.shape[:2], np.uint8)
    cv2.fillPoly(mask, [best.astype(np.int32)], 255)
    if pad:
        mask = cv2.dilate(mask, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8))
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), max(1.0, pad / 1.5))[..., None]
    out = (orig * (1 - alpha) + warped * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out), f"pasted mouth only (diff {best_diff:.0f})"
