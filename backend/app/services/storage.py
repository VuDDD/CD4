"""Storage adapter (cục bộ) và kiểm tra ảnh upload. Không bao giờ dùng tên file của người dùng."""
import io
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from PIL import Image, UnidentifiedImageError

from backend.app.core.config import Settings
from backend.app.core.errors import (
    BadRequestError,
    PayloadTooLargeError,
    UnsupportedMediaError,
)

_FORMAT_TO_EXT = {"JPEG": ".jpg", "PNG": ".png"}
_EXT_ALIASES = {".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png"}


@dataclass(frozen=True)
class ValidatedImage:
    extension: str
    width: int
    height: int


class LocalStorage:
    def __init__(self, base_dir: Path):
        self.base = Path(base_dir).resolve()
        self.base.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative_path: str) -> Path:
        """Chuyển đường dẫn tương đối thành tuyệt đối, chặn path traversal."""
        candidate = (self.base / relative_path).resolve()
        if not candidate.is_relative_to(self.base):
            raise ValueError("Đường dẫn nằm ngoài thư mục lưu trữ")
        return candidate

    def save_bytes(self, subdir: str, data: bytes, extension: str) -> str:
        name = f"{uuid.uuid4().hex}{extension}"
        target_dir = self.resolve(subdir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / name).write_bytes(data)
        return f"{subdir}/{name}"

    def delete(self, relative_path: str | None) -> None:
        if not relative_path:
            return
        try:
            self.resolve(relative_path).unlink(missing_ok=True)
        except ValueError:
            return


def read_limited(fileobj: BinaryIO, limit: int) -> bytes:
    """Đọc tối đa limit byte; vượt giới hạn thì từ chối (không nạp cả file khổng lồ)."""
    data = fileobj.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLargeError(f"Ảnh vượt quá giới hạn {limit // (1024 * 1024)} MB")
    if not data:
        raise BadRequestError("File rỗng")
    return data


def validate_image_upload(
    filename: str | None, content_type: str | None, data: bytes, settings: Settings
) -> ValidatedImage:
    extension = Path(filename or "").suffix.lower()
    if extension not in settings.allowed_extensions:
        raise UnsupportedMediaError("Chỉ chấp nhận ảnh JPG hoặc PNG")
    if (content_type or "").lower() not in settings.allowed_mime_types:
        raise UnsupportedMediaError("MIME type không được hỗ trợ (chỉ image/jpeg, image/png)")
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError("Ảnh vượt quá dung lượng cho phép")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            detected_format = probe.format
            width, height = probe.size
            if width * height > settings.max_image_pixels:
                raise BadRequestError("Kích thước ảnh quá lớn")
            probe.verify()
        # verify() không giải mã toàn bộ ảnh; mở lại và load để phát hiện file hỏng.
        with Image.open(io.BytesIO(data)) as full:
            full.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise BadRequestError("File không phải ảnh hợp lệ hoặc đã bị hỏng") from exc

    if detected_format not in _FORMAT_TO_EXT:
        raise UnsupportedMediaError("Định dạng ảnh không được hỗ trợ")
    if _EXT_ALIASES[extension] != _FORMAT_TO_EXT[detected_format]:
        raise BadRequestError("Phần mở rộng không khớp với nội dung ảnh")
    if min(width, height) < settings.min_image_side:
        raise BadRequestError(f"Ảnh quá nhỏ (cạnh tối thiểu {settings.min_image_side}px)")

    return ValidatedImage(_FORMAT_TO_EXT[detected_format], width, height)
