import json

import numpy as np
import pandas as pd
import pytest

from ai_core.evaluation.evaluate import (
    build_comparison_table, compute_metrics, pairwise_confusion, plot_confusion_matrix,
    plot_dataset_distribution, plot_model_comparison, plot_training_curves, save_evaluation_report,
)

NAMES = ("acne", "eczema", "normal", "psoriasis")
Y_TRUE = [0, 0, 1, 1, 2, 2, 3, 3]
Y_PRED = [0, 1, 1, 1, 2, 3, 3, 3]


def test_metrics_match_hand_computation():
    m = compute_metrics(Y_TRUE, Y_PRED, class_names=NAMES)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["confusion_matrix"] == [[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 1, 1], [0, 0, 0, 2]]
    assert m["per_class"]["eczema"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["eczema"]["recall"] == pytest.approx(1.0)
    assert m["per_class"]["eczema"]["specificity"] == pytest.approx(5 / 6)
    assert m["per_class"]["acne"]["specificity"] == pytest.approx(1.0)
    assert m["per_class"]["acne"]["sensitivity"] == pytest.approx(0.5)
    assert m["roc_auc_macro_ovr"] is None  # không có xác suất
    json.dumps(m)  # phải serialize được


def test_missing_class_does_not_crash_and_has_no_auc():
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1], np.full((4, 4), 0.25), NAMES)
    assert m["per_class"]["normal"]["support"] == 0
    assert m["roc_auc_macro_ovr"] is None and "Thiếu" in m["roc_auc_note"]
    json.dumps(m)


def test_roc_auc_with_perfect_probabilities():
    prob = np.eye(4, dtype=np.float32)[Y_TRUE] * 0.9 + 0.025
    m = compute_metrics(Y_TRUE, prob.argmax(1), prob, NAMES)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["roc_auc_macro_ovr"] == pytest.approx(1.0)
    assert m["per_class"]["psoriasis"]["roc_auc"] == pytest.approx(1.0)


def test_pairwise_confusion_eczema_psoriasis():
    cm = [[5, 0, 0, 0], [0, 8, 0, 2], [0, 0, 6, 0], [0, 3, 0, 7]]
    r = pairwise_confusion(cm, NAMES)
    assert r["eczema_as_psoriasis"] == 2 and r["psoriasis_as_eczema"] == 3
    assert r["eczema_as_psoriasis_rate"] == pytest.approx(0.2)
    assert r["psoriasis_as_eczema_rate"] == pytest.approx(0.3)


def test_plots_and_reports_are_written(tmp_path):
    m = compute_metrics(Y_TRUE, Y_PRED, class_names=NAMES)
    hist = pd.DataFrame({"epoch": [1, 2], "train_loss": [1.0, 0.8], "train_acc": [0.5, 0.6],
                         "val_loss": [1.1, 0.9], "val_acc": [0.5, 0.6], "val_macro_f1": [0.4, 0.55]})
    dist = pd.DataFrame({"split": ["train", "val"] * 4, "class_name": np.repeat(NAMES, 2), "count": range(8)})
    table = build_comparison_table({"resnet18": m, "efficientnet_b0": m},
                                   {"resnet18": {"ms_per_image": 5.0, "device": "cpu"}})
    paths = [
        plot_training_curves(hist, tmp_path / "curves.png"),
        plot_confusion_matrix(m["confusion_matrix"], NAMES, tmp_path / "cm.png"),
        plot_confusion_matrix(m["confusion_matrix"], NAMES, tmp_path / "cmn.png", normalize=True),
        plot_dataset_distribution(dist, tmp_path / "dist.png"),
        plot_model_comparison(table, tmp_path / "cmp.png"),
    ]
    assert all(p.is_file() and p.stat().st_size > 0 for p in paths)
    out = save_evaluation_report(m, tmp_path / "rep", "resnet18", "val")
    assert all(p.is_file() for p in out.values())
    assert json.loads(out["json"].read_text(encoding="utf-8"))["evaluated_on"] == "val"
