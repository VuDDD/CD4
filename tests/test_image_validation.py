import io

import pytest
from PIL import Image

from ai_core.inference.predictor import ImageLimits, InvalidImageError, load_image, normalize_model_name


def _bytes(fmt="PNG", size=(128, 128), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, (200, 120, 100) if mode == "RGB" else 128).save(buf, fmt)
    return buf.getvalue()


def test_accepts_path_bytes_filelike_and_pil(tmp_path):
    p = tmp_path / "a.png"
    p.write_bytes(_bytes())
    for src in (p, str(p), _bytes(), io.BytesIO(_bytes()), Image.new("RGB", (100, 100))):
        assert load_image(src).mode == "RGB"


def test_grayscale_and_rgba_become_rgb():
    assert load_image(_bytes(mode="L")).mode == "RGB"
    buf = io.BytesIO(); Image.new("RGBA", (100, 100)).save(buf, "PNG")
    assert load_image(buf.getvalue()).mode == "RGB"


def test_extension_is_not_trusted(tmp_path):
    p = tmp_path / "fake.jpg"
    p.write_bytes(b"not an image at all")
    with pytest.raises(InvalidImageError):
        load_image(p)


def test_rejects_wrong_format_small_large_empty_missing(tmp_path):
    with pytest.raises(InvalidImageError):
        load_image(_bytes("GIF"))
    with pytest.raises(InvalidImageError):
        load_image(_bytes(size=(20, 20)))
    with pytest.raises(InvalidImageError):
        load_image(_bytes(), ImageLimits(max_bytes=10))
    with pytest.raises(InvalidImageError):
        load_image(_bytes(size=(300, 300)), ImageLimits(max_side=200))
    with pytest.raises(InvalidImageError):
        load_image(b"")
    with pytest.raises(InvalidImageError):
        load_image(tmp_path / "missing.png")
    with pytest.raises(InvalidImageError):
        load_image(12345)


def test_truncated_image_rejected():
    with pytest.raises(InvalidImageError):
        load_image(_bytes()[:60])


def test_normalize_model_name():
    for n in ("ResNet18", "resnet18", " RESNET18 "):
        assert normalize_model_name(n) == "resnet18"
    for n in ("EfficientNet-B0", "efficientnet-b0", "efficientnet_b0"):
        assert normalize_model_name(n) == "efficientnet_b0"
    with pytest.raises(ValueError):
        normalize_model_name("vgg16")
