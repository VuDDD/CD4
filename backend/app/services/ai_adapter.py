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
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            arr = obj
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
            return Image.fromarray(arr).convert("RGB")
    except ImportError:
        pass
    raise InferenceError("Kết quả Grad-CAM có định dạng không được hỗ trợ")


class CoreInferenceService:
    """Triển khai thật, gọi ai_core. Predictor được nạp một lần cho mỗi model và cache lại."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._predictors: dict[str, Any] = {}
        self._lock = threading.Lock()

    def list_models(self) -> dict:
        from ai_core.models.model_factory import DISPLAY_NAMES, SUPPORTED_MODELS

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
        available = {item["file"] for item in checkpoints}
        models = [
            {
                "key": key,
                "name": DISPLAY_NAMES[key],
                "checkpoint": f"best_{key}.pth",
                "available": f"best_{key}.pth" in available
                or f"best_{key.replace('_', '-')}.pth" in available,
            }
            for key in SUPPORTED_MODELS
        ]
        return {"models": models, "checkpoints": checkpoints, "metadata": metadata}

    def _load_predictor(self, model_name: str | None) -> Any:
        from ai_core.models.model_factory import SUPPORTED_MODELS
        from ai_core.inference.predictor import normalize_model_name

        requested = normalize_model_name(model_name) if model_name else None
        key = requested or "default"
        with self._lock:
            if key in self._predictors:
                return self._predictors[key]
            from ai_core.inference.predictor import Predictor

            candidates = [requested] if requested else list(SUPPORTED_MODELS)
            errors = []
            for candidate in candidates:
                try:
                    predictor = Predictor.from_checkpoint(candidate, self._settings.models_dir)
                    self._predictors[key] = predictor
                    return predictor
                except (FileNotFoundError, RuntimeError, ValueError) as exc:
                    errors.append(f"{candidate}: {exc}")
            logger.info("Không nạp được checkpoint AI: %s", "; ".join(errors))
            raise AIUnavailableError(
                "Dịch vụ AI chưa sẵn sàng. Hãy đặt checkpoint ResNet18 hoặc EfficientNet-B0 trong thư mục models."
            )

    def analyze(
        self, image: Image.Image, model_name: str | None, explain: bool, target_class: str | None
    ) -> PredictionResult:
        predictor = self._load_predictor(model_name)
        prediction = predictor.predict(image)

        heatmap = None
        if explain:
            try:
                from ai_core.explainability.gradcam import Explainer

                explanation = Explainer(predictor).explain(
                    image, target_class=target_class or prediction.predicted_class
                )
                heatmap = _to_pil(explanation.overlay)
            except Exception:  # noqa: BLE001 - heatmap lỗi không được làm hỏng kết quả phân loại
                logger.exception("Không tạo được Grad-CAM; trả kết quả không kèm heatmap")
                heatmap = None

        return PredictionResult(
            predicted_class=prediction.predicted_class,
            confidence=float(prediction.confidence),
            probabilities={k: float(v) for k, v in prediction.probabilities.items()},
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            heatmap=heatmap,
            needs_review=prediction.decision == "uncertain",
            extra={"decision_reasons": prediction.reasons, "calibrated": prediction.calibrated},
        )
