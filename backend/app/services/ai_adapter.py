"""Cầu nối giữa backend và ai_core (Giai đoạn 3).

Toàn bộ chỗ phụ thuộc vào giao diện của ai_core nằm trong file này, đánh dấu INTEGRATION POINT.
Nếu ai_core chưa import được hoặc chưa có checkpoint, ném AIUnavailableError (HTTP 503):
backend KHÔNG trả kết quả giả. PyTorch chỉ được import khi thực sự cần (lazy import).
"""
import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.errors import AIUnavailableError, InferenceError

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str
    model_version: str | None = None
    heatmap: Image.Image | None = None
    risk_level: str | None = None
    needs_review: bool = False  # True khi ai_core từ chối dự đoán do độ tin cậy thấp
    extra: dict[str, Any] = field(default_factory=dict)


class InferenceService(Protocol):
    def list_models(self) -> dict: ...

    def analyze(
        self, image: Image.Image, model_name: str | None, explain: bool, target_class: str | None
    ) -> PredictionResult: ...


def _to_pil(obj: Any) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj.convert("RGB")
    if isinstance(obj, np.ndarray):
        arr = obj
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise InferenceError("Kết quả Grad-CAM có định dạng không được hỗ trợ")


class CoreInferenceService:
    """Triển khai thật, gọi ai_core. Predictor được nạp một lần cho mỗi model và cache lại."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._predictors: dict[str, Any] = {}
        self._lock = threading.Lock()

    def list_models(self) -> dict:
        models_dir = self._settings.models_dir
        checkpoints = []
        if models_dir.is_dir():
            checkpoints = [
                {"file": p.name, "size_bytes": p.stat().st_size} for p in sorted(models_dir.glob("*.pth"))
            ]
        metadata = None
        meta_path = models_dir / "model_metadata.json"
        if meta_path.is_file():
            try:
                metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Không đọc được model_metadata.json")
        return {"checkpoints": checkpoints, "metadata": metadata}

    def _load_predictor(self, model_name: str | None) -> Any:
        key = model_name or "default"
        with self._lock:
            if key in self._predictors:
                return self._predictors[key]
            try:
                # INTEGRATION POINT 1: lớp Predictor của ai_core/inference/predictor.py
                from ai_core.inference.predictor import Predictor

                predictor = Predictor(model_name=model_name, models_dir=self._settings.models_dir)
            except (ImportError, AttributeError, FileNotFoundError) as exc:
                logger.exception("Không nạp được ai_core predictor")
                raise AIUnavailableError("Dịch vụ AI chưa sẵn sàng (thiếu ai_core hoặc checkpoint)") from exc
            self._predictors[key] = predictor
            return predictor

    def analyze(
        self, image: Image.Image, model_name: str | None, explain: bool, target_class: str | None
    ) -> PredictionResult:
        predictor = self._load_predictor(model_name)
        # INTEGRATION POINT 2: predictor.predict(PIL.Image) -> dict theo định dạng Task 3.1
        raw = predictor.predict(image)

        heatmap = None
        if explain:
            try:
                # INTEGRATION POINT 3: ai_core/explainability/gradcam.py
                from ai_core.explainability.gradcam import generate_overlay

                heatmap = _to_pil(
                    generate_overlay(predictor, image, target_class=target_class or raw["predicted_class"])
                )
            except Exception:  # noqa: BLE001 - heatmap lỗi không được làm hỏng kết quả phân loại
                logger.exception("Không tạo được Grad-CAM; trả kết quả không kèm heatmap")
                heatmap = None

        return PredictionResult(
            predicted_class=raw["predicted_class"],
            confidence=float(raw["confidence"]),
            probabilities={k: float(v) for k, v in raw["probabilities"].items()},
            model_name=raw.get("model_name") or (model_name or "unknown"),
            model_version=raw.get("model_version"),
            heatmap=heatmap,
            risk_level=raw.get("risk_level"),
            needs_review=bool(raw.get("rejected", False)),
        )
