"""Prediction Engine: load checkpoint -> kiểm tra ảnh -> tiền xử lý -> softmax -> kết quả có cấu trúc.

torch chỉ được import bên trong hàm/phương thức (lazy import) để module này import được khi chỉ cần
kiểm tra ảnh hoặc cấu hình. Dùng pathlib, chạy trên Windows/Linux, CUDA > MPS > CPU.
"""
from __future__ import annotations

import io
import logging
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ai_core.inference.confidence import ConfidenceConfig, load_confidence_config, softmax
from ai_core.models.model_factory import (
    DISPLAY_NAMES, SUPPORTED_MODELS, describe_device, load_checkpoint, read_model_metadata, resolve_device,
)

logger = logging.getLogger(__name__)

DEFAULT_CLASS_NAMES = ("acne", "eczema", "normal", "psoriasis")  # thứ tự ImageFolder (alphabet)


class InvalidImageError(ValueError):
    """Ảnh đầu vào không hợp lệ (sai định dạng, quá lớn/nhỏ, hỏng...)."""


class PredictionError(RuntimeError):
    """Mô hình trả kết quả không hợp lệ."""


@dataclass(frozen=True)
class ImageLimits:
    max_bytes: int = 10 * 1024 * 1024
    min_side: int = 64
    max_side: int = 8000
    max_pixels: int = 40_000_000
    allowed_formats: Tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP")


DEFAULT_LIMITS = ImageLimits()


# --------------------------------------------------------------------------- #
# Tên mô hình & checkpoint
# --------------------------------------------------------------------------- #
def normalize_model_name(name: str) -> str:
    """'EfficientNet-B0' / 'efficientnet-b0' / 'efficientnet_b0' -> 'efficientnet_b0'."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in SUPPORTED_MODELS:
        raise ValueError(f"Mô hình không hỗ trợ: {name!r}. Hỗ trợ: {SUPPORTED_MODELS}")
    return key


def resolve_checkpoint_path(models_dir: str | Path, model_key: str) -> Path:
    """Tìm best_<key>.pth; chấp nhận cả tên cũ của CD4 (best_efficientnet-b0.pth)."""
    models_dir = Path(models_dir)
    candidates = [models_dir / f"best_{model_key}.pth", models_dir / f"best_{model_key.replace('_', '-')}.pth"]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("Không thấy checkpoint cho '%s'. Đã tìm: %s" % (model_key, ", ".join(map(str, candidates))))


# --------------------------------------------------------------------------- #
# Kiểm tra & đọc ảnh
# --------------------------------------------------------------------------- #
def _check_size(size: Tuple[int, int], limits: ImageLimits) -> None:
    w, h = size
    if min(w, h) < limits.min_side:
        raise InvalidImageError(f"Ảnh quá nhỏ ({w}x{h}); cạnh ngắn nhất tối thiểu {limits.min_side}px.")
    if max(w, h) > limits.max_side or w * h > limits.max_pixels:
        raise InvalidImageError(f"Ảnh quá lớn ({w}x{h}); tối đa {limits.max_side}px/cạnh, {limits.max_pixels} pixel.")


def _read_bytes(source: Any, limits: ImageLimits) -> bytes:
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise InvalidImageError(f"Không thấy file ảnh: {p}")
        if p.stat().st_size > limits.max_bytes:
            raise InvalidImageError(f"File ảnh vượt {limits.max_bytes} byte.")
        return p.read_bytes()
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read(limits.max_bytes + 1)
    else:
        raise InvalidImageError(f"Kiểu dữ liệu ảnh không hỗ trợ: {type(source).__name__}")
    if len(data) > limits.max_bytes:
        raise InvalidImageError(f"Dữ liệu ảnh vượt {limits.max_bytes} byte.")
    if not data:
        raise InvalidImageError("Dữ liệu ảnh rỗng.")
    return data


def load_image(source: Any, limits: ImageLimits = DEFAULT_LIMITS):
    """Nhận đường dẫn / bytes / file-like / PIL.Image -> PIL.Image RGB đã xoay theo EXIF.
    Kiểm tra định dạng thực (không tin phần mở rộng), kích thước và tính toàn vẹn."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    if isinstance(source, Image.Image):
        _check_size(source.size, limits)
        return ImageOps.exif_transpose(source).convert("RGB")

    data = _read_bytes(source, limits)
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.format not in limits.allowed_formats:
                raise InvalidImageError(f"Định dạng {probe.format!r} không được phép; chấp nhận {limits.allowed_formats}.")
            _check_size(probe.size, limits)
            probe.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"Không đọc được ảnh: {exc}") from exc


# --------------------------------------------------------------------------- #
# Kết quả
# --------------------------------------------------------------------------- #
@dataclass
class PredictionResult:
    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: Dict[str, float]
    ranking: List[Dict[str, Any]]
    margin: float
    decision: str                 # "accepted" | "uncertain"
    threshold_configured: bool
    reasons: List[str]
    calibrated: bool              # True nếu đã áp temperature fit trên validation
    temperature: float
    model_name: str
    model_key: str
    model_version: str
    device: str
    image_size: int
    inference_ms: float

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["confidence"] = round(d["confidence"], 6)
        d["probabilities"] = {k: round(v, 6) for k, v in d["probabilities"].items()}
        d["inference_ms"] = round(d["inference_ms"], 3)
        return d


# --------------------------------------------------------------------------- #
# Predictor
# --------------------------------------------------------------------------- #
class Predictor:
    def __init__(self, model, model_key: str, class_names: Sequence[str], image_size: int = 224,
                 confidence: Optional[ConfidenceConfig] = None, model_version: str = "unknown",
                 checkpoint_path: Optional[Path] = None, limits: ImageLimits = DEFAULT_LIMITS) -> None:
        from ai_core.preprocessing.transforms import build_eval_transform

        self.model = model.eval()
        self.model_key = normalize_model_name(model_key)
        self.model_name = DISPLAY_NAMES[self.model_key]
        self.class_names = tuple(class_names)
        self.image_size = int(image_size)
        self.confidence = confidence or ConfidenceConfig()
        self.model_version = model_version
        self.checkpoint_path = checkpoint_path
        self.limits = limits
        self.device = next(model.parameters()).device
        self._transform = build_eval_transform(self.image_size)

    @classmethod
    def from_checkpoint(cls, model_name: str, models_dir: str | Path = "models", device: str = "auto",
                        confidence_config_path: Optional[str | Path] = None,
                        limits: ImageLimits = DEFAULT_LIMITS) -> "Predictor":
        key = normalize_model_name(model_name)
        path = resolve_checkpoint_path(models_dir, key)
        model, info = load_checkpoint(path, device=device, model_name=key)

        class_names = info.get("class_names")
        if not class_names:
            class_names = DEFAULT_CLASS_NAMES
            logger.warning("Checkpoint %s không có class_names (định dạng cũ). Dùng thứ tự mặc định %s - "
                           "hãy xác nhận khớp với lúc train.", path.name, DEFAULT_CLASS_NAMES)
        version = (info.get("metadata") or {}).get("model_version")
        if not version:
            try:
                version = read_model_metadata(Path(models_dir) / "model_metadata.json")["models"][key]["model_version"]
            except (FileNotFoundError, KeyError, ValueError):
                version = "legacy-unversioned"

        cfg_path = Path(confidence_config_path) if confidence_config_path else Path(models_dir) / "inference_config.json"
        return cls(model, key, class_names, int(info.get("image_size", 224)), load_confidence_config(cfg_path, key),
                   str(version), path, limits)

    # -- tiền xử lý --------------------------------------------------------- #
    def preprocess(self, source: Any):
        """-> (PIL RGB gốc, tensor [1,3,H,W] trên đúng thiết bị)."""
        pil = load_image(source, self.limits)
        return pil, self._transform(pil).unsqueeze(0).to(self.device).float()

    # -- dự đoán ------------------------------------------------------------ #
    def predict(self, source: Any) -> PredictionResult:
        import torch

        _, x = self.preprocess(source)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logits_np = logits[0].detach().float().cpu().numpy().astype(np.float64)
        if logits_np.shape[0] != len(self.class_names):
            raise PredictionError(f"Mô hình xuất {logits_np.shape[0]} lớp nhưng có {len(self.class_names)} tên lớp.")
        if not np.isfinite(logits_np).all():
            raise PredictionError("Logits chứa NaN/Inf; không thể tạo kết quả.")

        probs = softmax(logits_np, self.confidence.temperature)
        decision = self.confidence.decide(probs, self.class_names)
        order = np.argsort(probs)[::-1]
        idx = int(order[0])
        return PredictionResult(
            predicted_class=self.class_names[idx], predicted_index=idx, confidence=float(probs[idx]),
            probabilities={n: float(p) for n, p in zip(self.class_names, probs)},
            ranking=[{"class": self.class_names[i], "probability": float(probs[i])} for i in order],
            margin=decision["margin"], decision=decision["decision"],
            threshold_configured=decision["threshold_configured"], reasons=decision["reasons"],
            calibrated=self.confidence.calibrated, temperature=self.confidence.temperature,
            model_name=self.model_name, model_key=self.model_key, model_version=self.model_version,
            device=str(describe_device(self.device).get("name", self.device.type)),
            image_size=self.image_size, inference_ms=elapsed_ms,
        )


class PredictorPool:
    """Nạp lười (lazy) và cache nhiều mô hình để Backend dùng chung (ResNet18 / EfficientNet-B0)."""

    def __init__(self, models_dir: str | Path = "models", device: str = "auto",
                 confidence_config_path: Optional[str | Path] = None) -> None:
        self.models_dir, self.device, self.confidence_config_path = Path(models_dir), device, confidence_config_path
        self._cache: Dict[str, Predictor] = {}
        self._lock = threading.Lock()

    def available(self) -> List[str]:
        out = []
        for key in SUPPORTED_MODELS:
            try:
                resolve_checkpoint_path(self.models_dir, key)
                out.append(key)
            except FileNotFoundError:
                pass
        return out

    def get(self, model_name: str) -> Predictor:
        key = normalize_model_name(model_name)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = Predictor.from_checkpoint(key, self.models_dir, self.device,
                                                             self.confidence_config_path)
            return self._cache[key]
