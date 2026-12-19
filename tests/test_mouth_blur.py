"""Tests for MouthBlurrer initialization and mask-localized blurring."""

import numpy as np
import pytest

from auto_censor.mouth_blur import MouthBlurrer


@pytest.mark.parametrize("blur_mode", ["gaussian", "pixelate", "box"])
def test_blur_applies_only_inside_polygon_mask(blur_mode: str):
    # High-contrast checkerboard image so blur noticeably lowers local variance
    h, w = 240, 320
    yy, xx = np.indices((h, w))
    checker = (((xx // 4) + (yy // 4)) % 2 * 255).astype(np.uint8)
    frame = np.stack([checker, checker, checker], axis=-1)

    poly = np.array([[120, 140], [200, 140], [200, 190], [120, 190]], dtype=np.int32)
    blurrer = MouthBlurrer(blur_mode=blur_mode, blur_strength=25)
    try:
        out = blurrer.blur_polygons_in_frame(frame, [poly])
    finally:
        blurrer.close()

    # Inside polygon: sharp checkerboard edges should be smoothed out
    inside_orig = frame[150:180, 130:190].astype(np.float32)
    inside_out = out[150:180, 130:190].astype(np.float32)
    assert np.mean(np.abs(inside_orig - inside_out)) > 15.0

    # Far outside polygon: pixels must be completely unchanged
    assert np.array_equal(frame[0:60, 0:80], out[0:60, 0:80])
    assert np.array_equal(frame[210:240, 260:320], out[210:240, 260:320])


def test_mouth_blurrer_backend_initialized():
    blurrer = MouthBlurrer()
    try:
        assert blurrer.backend in ("mediapipe_tasks", "opencv_haar")
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        out, detected = blurrer.blur_mouth_in_frame(blank)
        assert not detected
        assert out.shape == blank.shape
    finally:
        blurrer.close()
