"""Hiệu chuẩn xác suất và (tùy chọn) tune ngưỡng từ chối trên tập validation.

Chạy:  python -m ai_core.inference.calibrate --data-dir my_dataset --models resnet18 efficientnet_b0
       python -m ai_core.inference.calibrate --models efficientnet_b0 --target-accuracy 0.95 --apply-temperature --write

Mặc định chỉ BÁO CÁO (reports/calibration_<model>.json). Chỉ ghi models/inference_config.json khi có --write,
và chỉ đặt ngưỡng khi có --target-accuracy. Cảnh báo: validation cũng là tập chọn checkpoint tốt nhất nên
số liệu sau tune là lạc quan; nên dùng tập test độc lập (--split test) khi có.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai_core.inference.confidence import (
    ConfidenceConfig, calibration_metrics, fit_temperature, save_confidence_config, softmax,
    tune_per_class_thresholds, tune_reject_threshold,
)
from ai_core.inference.predictor import normalize_model_name, resolve_checkpoint_path
from ai_core.models.model_factory import SUPPORTED_MODELS, load_checkpoint, resolve_device

logger = logging.getLogger(__name__)


def collect_logits(model, loader, device):
    import torch

    model.eval()
    zs, ys = [], []
    with torch.inference_mode():
        for x, y in loader:
            zs.append(model(x.to(device)).float().cpu().numpy())
            ys.append(y.numpy())
    if not zs:
        raise RuntimeError("Loader rỗng.")
    return np.concatenate(zs).astype(np.float64), np.concatenate(ys).astype(np.int64)


def calibrate_model(logits: np.ndarray, labels: np.ndarray, class_names, target_accuracy: Optional[float],
                    min_coverage: float, per_class: bool, apply_temperature: bool) -> Dict[str, Any]:
    before = calibration_metrics(softmax(logits), labels)
    temperature = fit_temperature(logits, labels)
    after = calibration_metrics(softmax(logits, temperature or 1.0), labels) if temperature else None
    use_t = temperature if (apply_temperature and temperature) else 1.0
    probs = softmax(logits, use_t)
    report: Dict[str, Any] = {"n": int(len(labels)), "fitted_temperature": temperature, "applied_temperature": use_t,
                              "before": before, "after_temperature": after}
    if target_accuracy is not None:
        report["reject_threshold"] = tune_reject_threshold(probs, labels, target_accuracy, min_coverage)
        if per_class:
            report["per_class_thresholds"] = tune_per_class_thresholds(
                probs, labels, class_names, target_accuracy, min_coverage)
    return report


def main(argv: Optional[List[str]] = None) -> None:
    from torch.utils.data import DataLoader

    from ai_core.datasets.skin_dataset import SkinDataset, build_manifest
    from ai_core.preprocessing.transforms import build_eval_transform

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="my_dataset")
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS))
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--config-path", default=None, help="Mặc định: <models-dir>/inference_config.json")
    ap.add_argument("--target-accuracy", type=float, default=None, help="Đặt ngưỡng từ chối; bỏ trống = không đặt")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--per-class", action="store_true", help="Tune thêm ngưỡng theo từng lớp")
    ap.add_argument("--apply-temperature", action="store_true", help="Dùng T đã fit khi tune/ghi cấu hình")
    ap.add_argument("--write", action="store_true", help="Ghi kết quả vào file cấu hình inference")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    device = resolve_device(args.device)
    manifest = build_manifest(args.data_dir, splits=(args.split,), compute_hashes=False)
    cfg_path = Path(args.config_path) if args.config_path else Path(args.models_dir) / "inference_config.json"
    for name in args.models:
        key = normalize_model_name(name)
        model, info = load_checkpoint(resolve_checkpoint_path(args.models_dir, key), device, model_name=key)
        size = int(info.get("image_size", 224))
        class_names = info.get("class_names") or ["acne", "eczema", "normal", "psoriasis"]
        loader = DataLoader(SkinDataset(manifest.records(args.split), build_eval_transform(size)),
                            batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        logits, labels = collect_logits(model, loader, device)
        report = calibrate_model(logits, labels, class_names, args.target_accuracy, args.min_coverage,
                                 args.per_class, args.apply_temperature)
        report.update({"model": key, "split": args.split})
        out = Path(args.reports_dir) / f"calibration_{key}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("%s: n=%d T=%s ECE trước=%s -> báo cáo %s", key, report["n"], report["fitted_temperature"],
                    (report["before"] or {}).get("ece"), out)

        if args.write:
            thr = (report.get("reject_threshold") or {}).get("threshold")
            per = {c: v["threshold"] for c, v in (report.get("per_class_thresholds") or {}).items()
                   if v.get("threshold") is not None}
            cfg = ConfidenceConfig(
                reject_threshold=thr, per_class_thresholds=per, temperature=report["applied_temperature"],
                source=f"tune trên split '{args.split}' (n={report['n']}), target_accuracy={args.target_accuracy}")
            save_confidence_config(cfg_path, key, cfg, fit_info={"report": str(out)})
            logger.info("Đã ghi %s cho %s", cfg_path, key)


if __name__ == "__main__":
    main()
