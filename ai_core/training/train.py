"""Training engine cho CD4 (ResNet18 / EfficientNet-B0, 4 lớp).

Chạy:
    python -m ai_core.training.train --data-dir my_dataset --models resnet18 efficientnet_b0

Không ghi đè file train.py gốc của CD4 ở thư mục gốc repository.
Các siêu tham số mặc định lấy từ CD4 chỉ để làm điểm xuất phát; chúng đều cấu hình được
và KHÔNG được coi là tối ưu.

Lưu ý phương pháp: checkpoint tốt nhất được chọn theo tập validation, vì vậy chỉ số
validation của checkpoint đó là ước lượng lạc quan. Muốn số liệu cuối cùng không thiên lệch,
hãy cung cấp tập test riêng (--test-dir) và chỉ đánh giá trên đó MỘT lần ở cuối.
"""
from __future__ import annotations

import argparse
import copy
import logging
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ai_core.datasets.skin_dataset import (
    CLASS_NAMES, SkinDataset, build_manifest, check_leakage, class_distribution, compare_with_expected,
    compute_class_weights, detect_imbalance, export_problems_csv, export_stats_csv, write_split_manifest,
)
from ai_core.evaluation.evaluate import (
    compute_metrics, pairwise_confusion, plot_confusion_matrix, plot_dataset_distribution,
    plot_training_curves, predict_loader,
)
from ai_core.models.model_factory import (
    SUPPORTED_MODELS, build_model, checkpoint_filename, count_parameters, describe_device,
    environment_info, new_model_version, resolve_device, save_checkpoint, update_model_metadata,
)
from ai_core.preprocessing.transforms import build_eval_transform, build_train_transform, preprocessing_config

logger = logging.getLogger("cd4.train")


@dataclass
class TrainConfig:
    data_dir: str = "my_dataset"
    output_dir: str = "models"
    reports_dir: str = "reports"
    model_name: str = "efficientnet_b0"
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    image_size: int = 224
    num_workers: int = 0           # 0 an toàn nhất trên Windows; tăng khi đã có `if __name__ == "__main__"`
    seed: int = 42
    pretrained: bool = True
    trainable: str = "all"         # "all" | "head"
    use_class_weights: bool = True
    early_stopping_patience: int = 0   # 0 = tắt
    min_delta: float = 0.0
    selection_metric: str = "val_macro_f1"   # hoặc "val_loss"
    device: str = "auto"
    leakage_policy: str = "error"  # "error" | "exclude_eval"
    near_duplicate_threshold: int = 4
    imbalance_ratio_threshold: float = 1.5
    deterministic: bool = False
    test_dir: Optional[str] = None  # thư mục có cấu trúc lớp/ảnh, dùng đánh giá cuối cùng


def set_seed(seed: int, deterministic: bool = False) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _setup_file_logging(reports_dir: Path, model_name: str) -> logging.Handler:
    reports_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(reports_dir / f"train_{model_name}.log", mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    return handler


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        n += bs
    return total_loss / n, correct / n


def _is_better(value: float, best: Optional[float], metric: str, min_delta: float) -> bool:
    if best is None:
        return True
    return value < best - min_delta if metric == "val_loss" else value > best + min_delta


def run_training(cfg: TrainConfig) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader

    if cfg.model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model_name phải thuộc {SUPPORTED_MODELS}")
    if cfg.selection_metric not in {"val_macro_f1", "val_loss"}:
        raise ValueError("selection_metric phải là 'val_macro_f1' hoặc 'val_loss'")

    out_dir, rep_dir = Path(cfg.output_dir), Path(cfg.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = _setup_file_logging(rep_dir, cfg.model_name)
    try:
        set_seed(cfg.seed, cfg.deterministic)
        device = resolve_device(cfg.device)
        logger.info("Thiết bị: %s", describe_device(device))

        # ---- 1. Dữ liệu: quét, kiểm tra ảnh, thống kê, chống leakage ----
        manifest = build_manifest(cfg.data_dir, splits=("train", "val"))
        export_problems_csv(manifest, rep_dir / "dataset_problems.csv")
        leakage = check_leakage(manifest, "train", "val", cfg.leakage_policy, cfg.near_duplicate_threshold)
        stats = export_stats_csv(manifest, rep_dir / "dataset_statistics.csv")
        plot_dataset_distribution(class_distribution(manifest), rep_dir / "dataset_distribution.png")
        for line in compare_with_expected(manifest):
            logger.warning("Lệch so với tài liệu: %s", line)
        train_recs, val_recs = manifest.records("train"), manifest.records("val")
        if not train_recs or not val_recs:
            raise RuntimeError("Tập train hoặc val rỗng sau khi kiểm tra.")
        train_counts = {n: sum(r.label == i for r in train_recs) for i, n in enumerate(CLASS_NAMES)}
        imbalance = detect_imbalance(train_counts, cfg.imbalance_ratio_threshold)
        logger.info("Phân bố train: %s | mất cân bằng: %s", train_counts, imbalance)
        write_split_manifest(manifest, rep_dir, cfg.seed,
                             "Dùng nguyên chia sẵn train/ và val/ của dataset; không có mã bệnh nhân nên "
                             "chỉ kiểm tra trùng lặp theo nội dung ảnh (SHA-256, dHash).")

        pin = device.type == "cuda"
        gen = torch.Generator()
        gen.manual_seed(cfg.seed)
        train_loader = DataLoader(SkinDataset(train_recs, build_train_transform(cfg.image_size)),
                                  batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                                  pin_memory=pin, generator=gen)
        val_loader = DataLoader(SkinDataset(val_recs, build_eval_transform(cfg.image_size)),
                                batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                                pin_memory=pin)

        # ---- 2. Mô hình, loss, optimizer, scheduler ----
        model = build_model(cfg.model_name, len(CLASS_NAMES), cfg.pretrained, cfg.trainable).to(device)
        params = count_parameters(model)
        logger.info("Tham số: %s", params)
        weights = None
        if cfg.use_class_weights:
            w = compute_class_weights([train_counts[n] for n in CLASS_NAMES])
            weights = torch.tensor(w, dtype=torch.float32, device=device)
            logger.info("Class weights: %s", dict(zip(CLASS_NAMES, [round(x, 3) for x in w])))
        criterion = nn.CrossEntropyLoss(weight=weights)
        val_criterion = nn.CrossEntropyLoss()  # không trọng số, để val_loss so sánh được giữa các lần chạy
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad],
                          lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

        # ---- 3. Vòng huấn luyện ----
        history: List[Dict[str, Any]] = []
        best_value, best_epoch, best_state, bad_epochs = None, 0, None, 0
        t_start = time.time()
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            out = predict_loader(model, val_loader, device, val_criterion)
            vm = compute_metrics(out["y_true"], out["y_pred"], out["y_prob"])
            scheduler.step()
            row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": out["loss"],
                   "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"],
                   "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
            history.append(row)
            logger.info("Epoch %d/%d | train_loss %.4f acc %.4f | val_loss %.4f acc %.4f macroF1 %.4f",
                        epoch, cfg.epochs, tr_loss, tr_acc, out["loss"], vm["accuracy"], vm["macro_f1"])

            current = row[cfg.selection_metric]
            if _is_better(current, best_value, cfg.selection_metric, cfg.min_delta):
                best_value, best_epoch, bad_epochs = current, epoch, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                bad_epochs += 1
                if cfg.early_stopping_patience and bad_epochs >= cfg.early_stopping_patience:
                    logger.info("Early stopping tại epoch %d (best epoch %d)", epoch, best_epoch)
                    break

        # ---- 4. Khôi phục best, đánh giá, lưu ----
        model.load_state_dict(best_state)
        out = predict_loader(model, val_loader, device, val_criterion)
        val_metrics = compute_metrics(out["y_true"], out["y_pred"], out["y_prob"])
        val_metrics["eczema_psoriasis_confusion"] = pairwise_confusion(val_metrics["confusion_matrix"], CLASS_NAMES)

        test_metrics = None
        if cfg.test_dir:
            tm = build_manifest(Path(cfg.test_dir).parent, splits=(Path(cfg.test_dir).name,))
            test_loader = DataLoader(SkinDataset(tm.records(Path(cfg.test_dir).name),
                                                 build_eval_transform(cfg.image_size)),
                                     batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
            to = predict_loader(model, test_loader, device)
            test_metrics = compute_metrics(to["y_true"], to["y_pred"], to["y_prob"])

        hist_df = pd.DataFrame(history)
        hist_path = out_dir / f"training_history_{cfg.model_name}.csv"
        hist_df.to_csv(hist_path, index=False, encoding="utf-8-sig")
        plot_training_curves(hist_df, rep_dir / f"training_curves_{cfg.model_name}.png")
        plot_confusion_matrix(val_metrics["confusion_matrix"], CLASS_NAMES,
                              rep_dir / f"confusion_matrix_{cfg.model_name}_val.png",
                              title=f"{cfg.model_name} (val, best epoch {best_epoch})")

        version = new_model_version()
        metadata = {
            "model_name": cfg.model_name,
            "model_version": version,
            "num_classes": len(CLASS_NAMES),
            "class_mapping": {str(i): n for i, n in enumerate(CLASS_NAMES)},
            "image_size": cfg.image_size,
            "preprocessing": preprocessing_config(cfg.image_size),
            "validation_metrics": {k: val_metrics[k] for k in
                                   ("n_samples", "accuracy", "precision_macro", "recall_macro", "macro_f1",
                                    "weighted_f1", "roc_auc_macro_ovr", "per_class", "confusion_matrix")},
            "validation_note": "Checkpoint được chọn theo tập validation; số liệu này là ước lượng lạc quan.",
            "test_metrics": test_metrics,
            "training_timestamp": datetime.now().isoformat(timespec="seconds"),
            "training_seconds": round(time.time() - t_start, 1),
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "selection_metric": cfg.selection_metric,
            "pretrained": cfg.pretrained,
            "parameters": params,
            "config": asdict(cfg),
            "dataset": {"train_counts": train_counts,
                        "val_counts": {n: sum(r.label == i for r in val_recs) for i, n in enumerate(CLASS_NAMES)},
                        "excluded_problem_files": len(manifest.problems),
                        "leakage": {"exact_duplicates": len(leakage["exact_duplicates"]),
                                    "near_duplicate_candidates": len(leakage["near_duplicates"]),
                                    "excluded_eval_images": len(leakage["excluded_eval_paths"])},
                        "imbalance": imbalance},
            "device": describe_device(device),
            "environment": environment_info(),
        }
        ckpt_path = save_checkpoint(out_dir / checkpoint_filename(cfg.model_name), model, cfg.model_name,
                                    CLASS_NAMES, cfg.image_size, metadata)
        update_model_metadata(out_dir / "model_metadata.json", cfg.model_name, metadata)
        logger.info("Đã lưu checkpoint: %s (best epoch %d, %s=%.4f)", ckpt_path, best_epoch,
                    cfg.selection_metric, best_value)
        return {"checkpoint": str(ckpt_path), "best_epoch": best_epoch, "best_value": best_value,
                "val_metrics": val_metrics, "test_metrics": test_metrics, "stats": stats}
    finally:
        logging.getLogger().removeHandler(fh)
        fh.close()


def parse_args(argv: Optional[List[str]] = None):
    d = TrainConfig()
    ap = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại bệnh da CD4")
    ap.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS)
    ap.add_argument("--data-dir", default=d.data_dir)
    ap.add_argument("--output-dir", default=d.output_dir)
    ap.add_argument("--reports-dir", default=d.reports_dir)
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch-size", type=int, default=d.batch_size)
    ap.add_argument("--lr", type=float, default=d.learning_rate)
    ap.add_argument("--weight-decay", type=float, default=d.weight_decay)
    ap.add_argument("--image-size", type=int, default=d.image_size)
    ap.add_argument("--num-workers", type=int, default=d.num_workers)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--trainable", choices=["all", "head"], default=d.trainable)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--patience", type=int, default=d.early_stopping_patience, help="0 = tắt early stopping")
    ap.add_argument("--selection-metric", choices=["val_macro_f1", "val_loss"], default=d.selection_metric)
    ap.add_argument("--device", default=d.device)
    ap.add_argument("--leakage-policy", choices=["error", "exclude_eval"], default=d.leakage_policy)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--test-dir", default=None, help="Thư mục test (có thư mục con theo lớp), tùy chọn")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for name in args.models:
        cfg = TrainConfig(
            data_dir=args.data_dir, output_dir=args.output_dir, reports_dir=args.reports_dir, model_name=name,
            epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, weight_decay=args.weight_decay,
            image_size=args.image_size, num_workers=args.num_workers, seed=args.seed,
            pretrained=not args.no_pretrained, trainable=args.trainable,
            use_class_weights=not args.no_class_weights, early_stopping_patience=args.patience,
            selection_metric=args.selection_metric, device=args.device, leakage_policy=args.leakage_policy,
            deterministic=args.deterministic, test_dir=args.test_dir,
        )
        res = run_training(cfg)
        print(f"[{name}] best_epoch={res['best_epoch']} val_acc={res['val_metrics']['accuracy']:.4f} "
              f"val_macro_f1={res['val_metrics']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
