"""Không cần torch: kiểm tra phần chồng heatmap lên ảnh."""
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
from ai_core.explainability.gradcam import overlay_heatmap  # noqa: E402


def test_overlay_matches_image_and_resizes_large():
    img = Image.new("RGB", (300, 200), (120, 90, 80))
    cam = np.zeros((224, 224), np.float32); cam[50:120, 60:140] = 1.0
    overlay, heat = overlay_heatmap(img, cam)
    assert overlay.shape == (200, 300, 3) == heat.shape and overlay.dtype == np.uint8
    assert not np.array_equal(overlay, np.asarray(img))
    big, _ = overlay_heatmap(Image.new("RGB", (3000, 1500)), cam, max_side=1024)
    assert big.shape[:2] == (512, 1024)


def test_overlay_marks_hot_region_and_keeps_cold():
    img = Image.new("RGB", (224, 224), (100, 100, 100))
    cam = np.zeros((224, 224), np.float32); cam[:, 112:] = 1.0
    overlay, _ = overlay_heatmap(img, cam, alpha=0.5)
    assert not np.array_equal(overlay[:, :60], overlay[:, 170:])
    with pytest.raises(ValueError):
        overlay_heatmap(img, cam, alpha=1.5)
