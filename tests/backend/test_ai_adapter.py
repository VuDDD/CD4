from types import SimpleNamespace

import numpy as np
from PIL import Image

from backend.app.services.ai_adapter import CoreInferenceService


def test_core_adapter_uses_ai_core_predictor_and_explainer(monkeypatch, settings):
    from ai_core.explainability import gradcam
    from ai_core.inference import predictor as predictor_module

    class FakePredictor:
        @classmethod
        def from_checkpoint(cls, model_name, models_dir):
            assert model_name == "resnet18"
            assert models_dir == settings.models_dir
            return cls()

        def predict(self, image):
            assert image.mode == "RGB"
            return SimpleNamespace(
                predicted_class="eczema",
                confidence=0.72,
                probabilities={"acne": 0.08, "eczema": 0.72, "normal": 0.1, "psoriasis": 0.1},
                model_name="ResNet18",
                model_version="test-v1",
                decision="accepted",
                reasons=[],
                calibrated=False,
            )

    class FakeExplainer:
        def __init__(self, predictor):
            self.predictor = predictor

        def explain(self, image, target_class):
            assert target_class == "eczema"
            return SimpleNamespace(overlay=np.zeros((32, 32, 3), dtype=np.uint8))

    monkeypatch.setattr(predictor_module.Predictor, "from_checkpoint", FakePredictor.from_checkpoint)
    monkeypatch.setattr(gradcam, "Explainer", FakeExplainer)

    result = CoreInferenceService(settings).analyze(Image.new("RGB", (32, 32)), "resnet18", True, None)

    assert result.predicted_class == "eczema"
    assert result.confidence == 0.72
    assert result.model_version == "test-v1"
    assert result.heatmap is not None and result.heatmap.size == (32, 32)
    assert result.needs_review is False


def test_core_adapter_marks_uncertain_predictions_for_review(monkeypatch, settings):
    from ai_core.inference import predictor as predictor_module

    class FakePredictor:
        @classmethod
        def from_checkpoint(cls, model_name, models_dir):
            return cls()

        def predict(self, _image):
            return SimpleNamespace(
                predicted_class="acne",
                confidence=0.31,
                probabilities={"acne": 0.31, "eczema": 0.29, "normal": 0.2, "psoriasis": 0.2},
                model_name="ResNet18",
                model_version="test-v1",
                decision="uncertain",
                reasons=["low_confidence"],
                calibrated=False,
            )

    monkeypatch.setattr(predictor_module.Predictor, "from_checkpoint", FakePredictor.from_checkpoint)
    result = CoreInferenceService(settings).analyze(Image.new("RGB", (32, 32)), "resnet18", False, None)
    assert result.needs_review is True
