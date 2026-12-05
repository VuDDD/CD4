import io

import pytest
from PIL import Image

from backend.app.core.errors import BadRequestError, PayloadTooLargeError, UnsupportedMediaError
from backend.app.services.storage import LocalStorage, read_limited, validate_image_upload
from tests.backend.conftest import make_image_bytes


def test_valid_png_and_jpeg_accepted(settings):
    png = validate_image_upload("a.png", "image/png", make_image_bytes("PNG"), settings)
    jpg = validate_image_upload("a.JPG", "image/jpeg", make_image_bytes("JPEG"), settings)
    assert png.extension == ".png" and jpg.extension == ".jpg"


def test_wrong_extension_or_mime_rejected(settings, png_bytes):
    with pytest.raises(UnsupportedMediaError):
        validate_image_upload("a.gif", "image/png", png_bytes, settings)
    with pytest.raises(UnsupportedMediaError):
        validate_image_upload("a.png", "text/plain", png_bytes, settings)


def test_fake_image_content_rejected(settings):
    with pytest.raises(BadRequestError):
        validate_image_upload("a.png", "image/png", b"day khong phai anh" * 100, settings)


def test_extension_must_match_content(settings):
    with pytest.raises(BadRequestError):
        validate_image_upload("a.jpg", "image/jpeg", make_image_bytes("PNG"), settings)


def test_too_small_image_rejected(settings):
    with pytest.raises(BadRequestError):
        validate_image_upload("a.png", "image/png", make_image_bytes("PNG", size=(10, 10)), settings)


def test_oversize_rejected(settings):
    with pytest.raises(PayloadTooLargeError):
        read_limited(io.BytesIO(b"0" * (settings.max_upload_bytes + 1)), settings.max_upload_bytes)
    with pytest.raises(BadRequestError):
        read_limited(io.BytesIO(b""), settings.max_upload_bytes)


def test_storage_blocks_path_traversal_and_uses_random_names(tmp_path):
    storage = LocalStorage(tmp_path / "s")
    with pytest.raises(ValueError):
        storage.resolve("../secret.txt")
    with pytest.raises(ValueError):
        storage.resolve("/etc/passwd")
    rel = storage.save_bytes("images", b"abc", ".png")
    assert rel.startswith("images/") and rel.endswith(".png")
    assert storage.resolve(rel).read_bytes() == b"abc"
    storage.delete(rel)
    assert not storage.resolve(rel).exists()
    storage.delete("../outside")  # không ném lỗi, không xóa gì
