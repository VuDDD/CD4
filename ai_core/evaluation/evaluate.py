"""Đánh giá mô hình: metric, biểu đồ, so sánh mô hình.

Phần metric/biểu đồ không cần torch. torch chỉ được import trong các hàm chạy mô hình.
Dùng matplotlib.figure.Figure (không dùng pyplot) nên an toàn khi chạy không có màn hình.

Chạy:  python -m ai_core.evaluation.evaluate --data-dir my_dataset --models resnet18 efficientnet_b0
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from ai_core.datasets.skin_dataset import CLASS_NAMES

logger = logging.getLogger(__name__)


def _f(x) -> Optional[float]:
    """numpy -> float thuần; NaN -> None (JSON hợp lệ)."""
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else x


# --------------------------------------------------------------------------- #
# Metric
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, y_prob=None, class_names: Sequence[str] = CLASS_NAMES) -> Dict[str, Any]:
    from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                                 roc_auc_score)

    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(class_names)
    labels = list(range(k))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    total = int(cm.sum())
    per_class: Dict[str, Any] = {}
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = total - tp - fn - fp
        per_class[name] = {
            "precision": _f(p[i]), "recall": _f(r[i]), "f1": _f(f1[i]), "support": int(support[i]),
            "sensitivity": _f(tp / (tp + fn)) if (tp + fn) else None,
            "specificity": _f(tn / (tn + fp)) if (tn + fp) else None,
            "roc_auc": None,
        }

    roc_macro, roc_note = None, "Không có xác suất đầu vào"
    if y_prob is not None:
        prob = np.asarray(y_prob, dtype=np.float64)
        prob = prob / prob.sum(axis=1, keepdims=True)  # tránh sai số float32 của softmax
        present = all(0 < (y_true == i).sum() < len(y_true) for i in labels)
        if prob.shape[1] != k:
            roc_note = f"Số cột xác suất {prob.shape[1]} != số lớp {k}"
        elif not present:
            roc_note = "Thiếu mẫu dương hoặc âm của ít nhất một lớp trong tập đánh giá"
        else:
            roc_macro = _f(roc_auc_score(y_true, prob, multi_class="ovr", average="macro", labels=labels))
            for i, name in enumerate(class_names):
                per_class[name]["roc_auc"] = _f(roc_auc_score((y_true == i).astype(int), prob[:, i]))
            roc_note = "OvR macro"

    return {
        "n_samples": total,
        "accuracy": _f(accuracy_score(y_true, y_pred)),
        "precision_macro": _f(mp), "recall_macro": _f(mr), "macro_f1": _f(mf),
        "precision_weighted": _f(wp), "recall_weighted": _f(wr), "weighted_f1": _f(wf),
        "roc_auc_macro_ovr": roc_macro, "roc_auc_note": roc_note,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }


def pairwise_confusion(cm, class_names: Sequence[str], a: str = "eczema", b: str = "psoriasis") -> Dict[str, Any]:
    """Phân tích mức nhầm lẫn giữa hai lớp khó (mặc định Eczema <-> Psoriasis)."""
    cm = np.asarray(cm)
    ia, ib = list(class_names).index(a), list(class_names).index(b)
    a_total, b_total = int(cm[ia].sum()), int(cm[ib].sum())
    a_to_b, b_to_a = int(cm[ia, ib]), int(cm[ib, ia])
    return {
        f"{a}_as_{b}": a_to_b, f"{b}_as_{a}": b_to_a,
        f"{a}_as_{b}_rate": _f(a_to_b / a_total) if a_total else None,
        f"{b}_as_{a}_rate": _f(b_to_a / b_total) if b_total else None,
        f"{a}_total": a_total, f"{b}_total": b_total,
    }


# --------------------------------------------------------------------------- #
# Chạy mô hình
# --------------------------------------------------------------------------- #
def predict_loader(model, loader, device, criterion=None) -> Dict[str, Any]:
    import torch

    model.eval()
    ys, probs, total_loss, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device)
            logits = model(x)
            if criterion is not None:
                total_loss += criterion(logits, y).item() * x.size(0)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            ys.append(y.cpu().numpy())
            n += x.size(0)
    if n == 0:
        raise RuntimeError("Loader rỗng, không có mẫu để đánh giá.")
    y_prob = np.concatenate(probs)
    return {"y_true": np.concatenate(ys), "y_prob": y_prob, "y_pred": y_prob.argmax(axis=1),
            "loss": total_loss / n if criterion is not None else None}


def measure_inference_time(model, device, image_size: int = 224, n_runs: int = 50, warmup: int = 10) -> Dict[str, Any]:
    """Thời gian suy luận trung bình / 1 ảnh (batch=1, chỉ phần forward, không gồm đọc/tiền xử lý ảnh).
    Giá trị phụ thuộc phần cứng nên luôn kèm thông tin thiết bị."""
    import torch

    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        sync()
    return {"ms_per_image": (time.perf_counter() - t0) * 1000.0 / n_runs, "device": device.type,
            "n_runs": n_runs, "batch_size": 1}


def evaluate_model(model, loader, device, class_names: Sequence[str] = CLASS_NAMES) -> Dict[str, Any]:
    out = predict_loader(model, loader, device)
    metrics = compute_metrics(out["y_true"], out["y_pred"], out["y_prob"], class_names)
    if "eczema" in class_names and "psoriasis" in class_names:
        metrics["eczema_psoriasis_confusion"] = pairwise_confusion(metrics["confusion_matrix"], class_names)
    return metrics


# --------------------------------------------------------------------------- #
# Biểu đồ
# --------------------------------------------------------------------------- #
def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path


def plot_training_curves(history: pd.DataFrame, path: str | Path) -> Path:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(14, 4))
    ax1, ax2, ax3 = fig.subplots(1, 3)
    ax1.plot(history["epoch"], history["train_loss"], label="Train loss")
    ax1.plot(history["epoch"], history["val_loss"], label="Validation loss")
    ax1.set(title="Loss", xlabel="Epoch")
    ax2.plot(history["epoch"], history["train_acc"], label="Train acc")
    ax2.plot(history["epoch"], history["val_acc"], label="Validation acc")
    ax2.set(title="Accuracy", xlabel="Epoch")
    ax3.plot(history["epoch"], history["val_macro_f1"], label="Validation macro F1")
    ax3.set(title="F1-score", xlabel="Epoch")
    for ax in (ax1, ax2, ax3):
        ax.legend()
        ax.grid(alpha=0.3)
    return _save(fig, Path(path))


def plot_confusion_matrix(cm, class_names: Sequence[str], path: str | Path, title: str = "Confusion matrix",
                          normalize: bool = False) -> Path:
    from matplotlib.figure import Figure

    cm = np.asarray(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    im = ax.imshow(shown, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)), xticklabels=class_names,
           yticklabels=class_names, xlabel="Predicted", ylabel="True", title=title)
    thresh = shown.max() / 2 if shown.max() > 0 else 0
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if shown[i, j] > thresh else "black")
    return _save(fig, Path(path))


def plot_dataset_distribution(dist: pd.DataFrame, path: str | Path) -> Path:
    from matplotlib.figure import Figure

    pivot = dist.pivot(index="class_name", columns="split", values="count")
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    pivot.plot(kind="bar", ax=ax)
    ax.set(title="Dataset distribution", xlabel="Class", ylabel="Images")
    ax.tick_params(axis="x", rotation=0)
    return _save(fig, Path(path))


def build_comparison_table(metrics_by_model: Dict[str, Dict[str, Any]],
                           timing_by_model: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
    rows = []
    for name, m in metrics_by_model.items():
        row = {"model": name, "accuracy": m["accuracy"], "precision_macro": m["precision_macro"],
               "recall_macro": m["recall_macro"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
               "roc_auc_macro_ovr": m["roc_auc_macro_ovr"]}
        for cname, pc in m["per_class"].items():
            row[f"f1_{cname}"] = pc["f1"]
        if timing_by_model and name in timing_by_model:
            row["inference_ms_per_image"] = timing_by_model[name]["ms_per_image"]
            row["inference_device"] = timing_by_model[name]["device"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_model_comparison(table: pd.DataFrame, path: str | Path,
                          metrics: Sequence[str] = ("accuracy", "precision_macro", "recall_macro", "macro_f1")) -> Path:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    width = 0.8 / max(len(table), 1)
    x = np.arange(len(metrics))
    for i, (_, row) in enumerate(table.iterrows()):
        vals = [row[m] if row[m] is not None else 0 for m in metrics]
        ax.bar(x + i * width, vals, width, label=row["model"])
    ax.set(xticks=x + width * (len(table) - 1) / 2, xticklabels=list(metrics), ylim=(0, 1), title="Model comparison")
    ax.legend()
    return _save(fig, Path(path))


def save_evaluation_report(metrics: Dict[str, Any], out_dir: str | Path, model_name: str, split: str,
                           timing: Optional[Dict[str, Any]] = None) -> Dict[str, Path]:
    """Ghi JSON + CSV per-class + ảnh confusion matrix cho một mô hình."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(metrics, model=model_name, evaluated_on=split)
    if timing:
        payload["inference_timing"] = timing
    json_path = out / f"evaluation_{model_name}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = out / f"per_class_{model_name}.csv"
    pd.DataFrame(metrics["per_class"]).T.rename_axis("class").to_csv(csv_path, encoding="utf-8-sig")
    cm_path = plot_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"],
                                    out / f"confusion_matrix_{model_name}.png", title=f"{model_name} ({split})")
    return {"json": json_path, "per_class_csv": csv_path, "confusion_matrix": cm_path}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> None:
    from ai_core.datasets.skin_dataset import SkinDataset, build_manifest
    from ai_core.models.model_factory import SUPPORTED_MODELS, checkpoint_filename, load_checkpoint, resolve_device
    from ai_core.preprocessing.transforms import build_eval_transform
    from torch.utils.data import DataLoader

    ap = argparse.ArgumentParser(description="Đánh giá checkpoint CD4")
    ap.add_argument("--data-dir", default="my_dataset")
    ap.add_argument("--split", default="val", help="Tập đánh giá (val hoặc test nếu có)")
    ap.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS)
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device = resolve_device(args.device)
    manifest = build_manifest(args.data_dir, splits=(args.split,), compute_hashes=False)
    metrics_by_model, timing_by_model = {}, {}
    for name in args.models:
        model, info = load_checkpoint(Path(args.models_dir) / checkpoint_filename(name), device, model_name=name)
        size = int(info.get("image_size", 224))
        loader = DataLoader(SkinDataset(manifest.records(args.split), build_eval_transform(size)),
                            batch_size=args.batch_size, shuffle=False)
        metrics = evaluate_model(model, loader, device, info.get("class_names", CLASS_NAMES))
        timing = measure_inference_time(model, device, size)
        save_evaluation_report(metrics, args.reports_dir, name, args.split, timing)
        metrics_by_model[name], timing_by_model[name] = metrics, timing
        logger.info("%s: acc=%.4f macro_f1=%.4f", name, metrics["accuracy"], metrics["macro_f1"])

    table = build_comparison_table(metrics_by_model, timing_by_model)
    table.to_csv(Path(args.reports_dir) / "model_comparison_new.csv", index=False, encoding="utf-8-sig")
    plot_model_comparison(table, Path(args.reports_dir) / "model_comparison.png")


if __name__ == "__main__":
    main()
