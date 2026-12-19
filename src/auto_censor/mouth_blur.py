"""Active-speaker mouth blurring using MediaPipe Tasks FaceLandmarker.

Compatible with Python 3.12 and Google Colab (avoids deprecated mp.solutions.face_mesh).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
FACE_LANDMARKER_HF_REPO = "litert-community/MediaPipe-FaceLandmarker"
FACE_LANDMARKER_FILENAME = "face_landmarker.task"

OUTER_LIP_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def ensure_face_landmarker_model(cache_dir: str | Path | None = None) -> Path | None:
    """Download and cache face_landmarker.task; return None if offline/unavailable."""
    target_dir = Path(cache_dir) if cache_dir else DEFAULT_MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / FACE_LANDMARKER_FILENAME
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    try:
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(model_path))
        if model_path.exists() and model_path.stat().st_size > 100_000:
            return model_path
    except Exception:
        pass

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=FACE_LANDMARKER_HF_REPO,
            filename=FACE_LANDMARKER_FILENAME,
            local_dir=str(target_dir),
        )
        p = Path(downloaded)
        if p.exists() and p.stat().st_size > 100_000:
            return p
    except Exception:
        pass

    return None


def _apply_region_blur(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    blur_mode: str = "gaussian",
    blur_strength: int = 35,
) -> np.ndarray:
    """Apply Gaussian, pixelate, or box blur strictly inside the feathered mask."""
    h, w = frame_bgr.shape[:2]
    k = max(5, int(blur_strength))
    if k % 2 == 0:
        k += 1

    # Restrict filtering to bounding box of mask for speed
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return frame_bgr

    pad = max(8, k // 2)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad + 1)

    roi = frame_bgr[y1:y2, x1:x2]
    if blur_mode == "pixelate":
        block = max(6, k // 3)
        rh, rw = roi.shape[:2]
        small_w = max(1, rw // block)
        small_h = max(1, rh // block)
        tiny = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        blurred_roi = cv2.resize(tiny, (rw, rh), interpolation=cv2.INTER_NEAREST)
    elif blur_mode == "box":
        blurred_roi = cv2.blur(roi, (k, k))
    else:
        blurred_roi = cv2.GaussianBlur(roi, (k, k), 0)

    sub_mask = mask[y1:y2, x1:x2].astype(np.float32) / 255.0
    sub_mask = cv2.GaussianBlur(sub_mask, (15, 15), 0)
    alpha = sub_mask[:, :, np.newaxis]

    blended = roi.astype(np.float32) * (1.0 - alpha) + blurred_roi.astype(np.float32) * alpha
    out = frame_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


class MouthBlurrer:
    """Detects and blurs the active speaker's mouth region on video frames."""

    def __init__(
        self,
        blur_mode: str = "gaussian",
        blur_strength: int = 35,
        mouth_margin_ratio: float = 0.45,
        blur_all_faces: bool = False,
        hold_frames: int = 5,
        max_num_faces: int = 4,
        model_cache_dir: str | Path | None = None,
    ) -> None:
        self.blur_mode = blur_mode
        self.blur_strength = int(blur_strength)
        self.mouth_margin_ratio = float(mouth_margin_ratio)
        self.blur_all_faces = bool(blur_all_faces)
        self.hold_frames = int(hold_frames)
        self.backend = "none"

        self._landmarker: Any = None
        self._mp: Any = None
        self._haar: Any = None
        self._last_polygons: list[np.ndarray] = []
        self._hold_counter: int = 0

        self._init_detector(max_num_faces=max_num_faces, model_cache_dir=model_cache_dir)

    def _init_detector(
        self, max_num_faces: int, model_cache_dir: str | Path | None
    ) -> None:
        model_path = ensure_face_landmarker_model(model_cache_dir)
        if model_path is not None:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=max_num_faces,
                    output_face_blendshapes=True,
                )
                self._landmarker = vision.FaceLandmarker.create_from_options(options)
                self._mp = mp
                self.backend = "mediapipe_tasks"
                return
            except Exception:
                self._landmarker = None

        # Graceful fallback if model download or MediaPipe init fails
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            self._haar = cascade
            self.backend = "opencv_haar"

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def _extract_lip_polygon(self, landmarks: Any, width: int, height: int) -> np.ndarray:
        pts = np.array(
            [
                [landmarks[idx].x * width, landmarks[idx].y * height]
                for idx in OUTER_LIP_INDICES
            ],
            dtype=np.float32,
        )
        center = pts.mean(axis=0)
        expanded = center + (pts - center) * (1.0 + self.mouth_margin_ratio)
        expanded[:, 0] = np.clip(expanded[:, 0], 0, width - 1)
        expanded[:, 1] = np.clip(expanded[:, 1], 0, height - 1)
        hull = cv2.convexHull(expanded.astype(np.int32))
        return hull

    def _select_mediapipe_polygons(self, result: Any, width: int, height: int) -> list[np.ndarray]:
        faces = result.face_landmarks or []
        if not faces:
            return []
        if self.blur_all_faces or len(faces) == 1:
            return [self._extract_lip_polygon(lm, width, height) for lm in faces]

        blendshapes_list = getattr(result, "face_blendshapes", None) or []
        best_idx = 0
        best_key = (-1.0, -1.0)
        for idx, lm in enumerate(faces):
            jaw_open = 0.0
            if idx < len(blendshapes_list):
                for cat in blendshapes_list[idx]:
                    if getattr(cat, "category_name", "") == "jawOpen":
                        jaw_open = float(cat.score)
                        break
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
            key = (jaw_open, area)
            if key > best_key:
                best_key = key
                best_idx = idx
        return [self._extract_lip_polygon(faces[best_idx], width, height)]

    def _detect_haar_polygons(self, frame_bgr: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) == 0:
            return []
        if not self.blur_all_faces:
            faces = [max(faces, key=lambda r: r[2] * r[3])]
        polys: list[np.ndarray] = []
        for x, y, fw, fh in faces:
            mx1 = int(x + fw * 0.22)
            mx2 = int(x + fw * 0.78)
            my1 = int(y + fh * 0.62)
            my2 = int(y + fh * 0.94)
            pts = np.array([[mx1, my1], [mx2, my1], [mx2, my2], [mx1, my2]], dtype=np.int32)
            polys.append(pts)
        return polys

    def blur_polygons_in_frame(
        self, frame_bgr: np.ndarray, polygons: list[np.ndarray]
    ) -> np.ndarray:
        """Apply configured blur strictly inside the given polygon list."""
        if not polygons:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polygons:
            cv2.fillConvexPoly(mask, poly.astype(np.int32), 255)
        return _apply_region_blur(
            frame_bgr,
            mask,
            blur_mode=self.blur_mode,
            blur_strength=self.blur_strength,
        )

    def blur_mouth_in_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        """Detect mouth region(s) and return (blurred_frame, detected_or_held)."""
        h, w = frame_bgr.shape[:2]
        polygons: list[np.ndarray] = []

        if self._landmarker is not None and self._mp is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            polygons = self._select_mediapipe_polygons(result, w, h)
        elif self._haar is not None:
            polygons = self._detect_haar_polygons(frame_bgr)

        if polygons:
            self._last_polygons = polygons
            self._hold_counter = self.hold_frames
        elif self._hold_counter > 0 and self._last_polygons:
            polygons = self._last_polygons
            self._hold_counter -= 1
        else:
            return frame_bgr, False

        return self.blur_polygons_in_frame(frame_bgr, polygons), True
