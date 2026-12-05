import numpy as np
import pytest

from ai_core.inference.confidence import (
    ConfidenceConfig, calibration_metrics, fit_temperature, load_confidence_config, save_confidence_config,
    softmax, tune_per_class_thresholds, tune_reject_threshold,
)

NAMES = ["acne", "eczema", "normal", "psoriasis"]


def test_softmax_sums_to_one_and_temperature_flattens():
    z = np.array([[4.0, 1.0, 0.0, -1.0]])
    assert softmax(z).sum() == pytest.approx(1.0)
    assert softmax(z, 5.0).max() < softmax(z, 1.0).max()
    with pytest.raises(ValueError):
        softmax(z, 0)


def test_default_config_never_rejects_and_says_so():
    d = ConfidenceConfig().decide([0.3, 0.3, 0.2, 0.2], NAMES)
    assert d["decision"] == "accepted" and d["threshold_configured"] is False


def test_threshold_and_margin_reject():
    cfg = ConfidenceConfig(reject_threshold=0.6, margin_threshold=0.2)
    assert cfg.decide([0.5, 0.2, 0.2, 0.1], NAMES)["decision"] == "uncertain"
    assert cfg.decide([0.9, 0.05, 0.03, 0.02], NAMES)["decision"] == "accepted"
    assert cfg.decide([0.62, 0.38, 0.0, 0.0], NAMES)["decision"] == "accepted"   # margin 0.24, conf 0.62
    assert cfg.decide([0.55, 0.45, 0.0, 0.0], NAMES)["decision"] == "uncertain"  # cả hai điều kiện đều rớt


def test_per_class_threshold_overrides_global():
    cfg = ConfidenceConfig(reject_threshold=0.5, per_class_thresholds={"eczema": 0.9})
    assert cfg.decide([0.1, 0.8, 0.05, 0.05], NAMES)["decision"] == "uncertain"
    assert cfg.decide([0.8, 0.1, 0.05, 0.05], NAMES)["decision"] == "accepted"


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        ConfidenceConfig(reject_threshold=1.5)
    with pytest.raises(ValueError):
        ConfidenceConfig(temperature=0)


def test_config_roundtrip_keeps_other_models(tmp_path):
    p = tmp_path / "inference_config.json"
    save_confidence_config(p, "resnet18", ConfidenceConfig(reject_threshold=0.7, temperature=1.4))
    save_confidence_config(p, "efficientnet_b0", ConfidenceConfig(per_class_thresholds={"acne": 0.6}))
    a, b = load_confidence_config(p, "resnet18"), load_confidence_config(p, "efficientnet_b0")
    assert a.reject_threshold == 0.7 and a.temperature == 1.4 and a.calibrated
    assert b.per_class_thresholds == {"acne": 0.6}
    assert load_confidence_config(p, "unknown").threshold_configured is False
    assert load_confidence_config(tmp_path / "missing.json", "resnet18").temperature == 1.0


def _overconfident(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, n)
    z = rng.normal(0, 1.0, (n, 4))
    z[np.arange(n), y] += 1.5            # tín hiệu vừa phải
    return z * 4.0, y                    # nhân 4 => quá tự tin


def test_temperature_scaling_reduces_ece_and_nll():
    z, y = _overconfident()
    t = fit_temperature(z, y)
    assert t is not None and t > 1.5
    before = calibration_metrics(softmax(z), y)
    after = calibration_metrics(softmax(z, t), y)
    assert after["ece"] < before["ece"] and after["nll"] < before["nll"]


def test_insufficient_data_is_reported_not_faked():
    z, y = _overconfident(n=30)
    assert fit_temperature(z, y) is None
    assert calibration_metrics(softmax(z), y)["status"] == "insufficient_data"
    assert tune_reject_threshold(softmax(z), y, 0.9)["threshold"] is None


def test_perfectly_calibrated_probs_have_low_ece():
    rng = np.random.default_rng(1)
    n = 5000
    p = rng.dirichlet(np.ones(4), n)
    y = np.array([rng.choice(4, p=row) for row in p])
    assert calibration_metrics(p, y)["ece"] < 0.05


def test_tune_threshold_hits_target_or_reports_unattainable():
    z, y = _overconfident()
    probs = softmax(z, fit_temperature(z, y))
    ok = tune_reject_threshold(probs, y, target_accuracy=0.8, min_coverage=0.2)
    assert ok["status"] == "ok" and ok["chosen"]["accuracy_on_accepted"] >= 0.8 and ok["chosen"]["coverage"] >= 0.2
    bad = tune_reject_threshold(probs, y, target_accuracy=1.01)
    assert bad["status"] == "unattainable" and bad["threshold"] is None


def test_per_class_tuning_skips_rare_classes():
    z, y = _overconfident()
    probs = softmax(z, fit_temperature(z, y))
    probs[:, 3] = 0.0                    # lớp cuối không bao giờ được dự đoán
    probs = probs / probs.sum(axis=1, keepdims=True)
    out = tune_per_class_thresholds(probs, y, NAMES, target_precision=0.7, min_coverage=0.2)
    assert out["psoriasis"]["status"] == "insufficient_data"
    assert set(out) == set(NAMES)
