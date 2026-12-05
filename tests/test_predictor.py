"""Cần PyTorch/torchvision; tự bỏ qua nếu chưa cài. Dùng trọng số ngẫu nhiên (pretrained=False): chỉ kiểm tra
đường ống và định dạng, KHÔNG nói gì về độ chính xác."""
import io
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402

from ai_core.inference.confidence import ConfidenceConfig  # noqa: E402
from ai_core.inference.predictor import InvalidImageError, Predictor, PredictorPool  # noqa: E402
from ai_core.models.model_factory import build_model, save_checkpoint  # noqa: E402

NAMES = ("acne", "eczema", "normal", "psoriasis")


def _png(size=(256, 200)):
    buf = io.BytesIO()
    Image.effect_noise(size, 60).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    for key in ("resnet18", "efficientnet_b0"):
        save_checkpoint(d / f"best_{key}.pth", build_model(key, 4, pretrained=False), key, NAMES, 224,
                        {"model_version": "vtest"})
    return d


@pytest.mark.parametrize("name", ["ResNet18", "EfficientNet-B0"])
def test_predict_structure(models_dir, name):
    r = Predictor.from_checkpoint(name, models_dir, device="cpu").predict(_png())
    d = r.to_dict()
    assert set(d["probabilities"]) == set(NAMES)
    assert sum(d["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert d["predicted_class"] == d["ranking"][0]["class"] == max(d["probabilities"], key=d["probabilities"].get)
    assert [x["probability"] for x in d["ranking"]] == sorted((x["probability"] for x in d["ranking"]), reverse=True)
    assert d["model_name"] == name and d["model_version"] == "vtest" and d["inference_ms"] > 0
    assert d["decision"] == "accepted" and d["threshold_configured"] is False and d["calibrated"] is False
    json.dumps(d)  # phải serialize được


def test_deterministic_and_same_for_path_bytes_pil(models_dir, tmp_path):
    p = Predictor.from_checkpoint("resnet18", models_dir, device="cpu")
    data = _png()
    f = tmp_path / "x.png"; f.write_bytes(data)
    a, b, c = p.predict(data), p.predict(f), p.predict(Image.open(io.BytesIO(data)))
    for r in (b, c):
        assert r.probabilities == pytest.approx(a.probabilities, abs=1e-6)


def test_invalid_image_raises(models_dir):
    p = Predictor.from_checkpoint("resnet18", models_dir, device="cpu")
    with pytest.raises(InvalidImageError):
        p.predict(b"garbage")


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor.from_checkpoint("resnet18", tmp_path, device="cpu")


def test_legacy_state_dict_and_hyphen_filename(tmp_path):
    torch.save(build_model("efficientnet_b0", 4, pretrained=False).state_dict(), tmp_path / "best_efficientnet-b0.pth")
    p = Predictor.from_checkpoint("EfficientNet-B0", tmp_path, device="cpu")
    assert p.class_names == NAMES and p.model_version == "legacy-unversioned"
    assert p.predict(_png()).model_key == "efficientnet_b0"


def test_wrong_architecture_checkpoint_rejected(tmp_path):
    save_checkpoint(tmp_path / "best_resnet18.pth", build_model("resnet18", 4, pretrained=False), "resnet18", NAMES, 224)
    (tmp_path / "best_resnet18.pth").rename(tmp_path / "best_efficientnet_b0.pth")
    with pytest.raises(Exception):
        Predictor.from_checkpoint("efficientnet_b0", tmp_path, device="cpu")


def test_threshold_makes_prediction_uncertain(models_dir, tmp_path):
    cfg = tmp_path / "inference_config.json"
    cfg.write_text(json.dumps({"models": {"resnet18": {"reject_threshold": 0.999}}}), encoding="utf-8")
    r = Predictor.from_checkpoint("resnet18", models_dir, device="cpu", confidence_config_path=cfg).predict(_png())
    assert r.decision == "uncertain" and r.reasons and r.threshold_configured


def test_temperature_changes_confidence_and_is_flagged(models_dir):
    p = Predictor.from_checkpoint("resnet18", models_dir, device="cpu")
    base = p.predict(_png())
    p.confidence = ConfidenceConfig(temperature=5.0)
    flat = p.predict(_png())
    assert flat.confidence < base.confidence and flat.calibrated and flat.predicted_class == base.predicted_class


def test_pool_lists_loads_and_caches(models_dir):
    pool = PredictorPool(models_dir, device="cpu")
    assert set(pool.available()) == {"resnet18", "efficientnet_b0"}
    assert pool.get("ResNet18") is pool.get("resnet18")
    assert PredictorPool(models_dir / "none", device="cpu").available() == []
