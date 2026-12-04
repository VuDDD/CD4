"""Độ tin cậy, hiệu chuẩn (calibration) và ngưỡng từ chối. Chỉ cần numpy (không cần torch).

Lưu ý quan trọng:
- `confidence` ở đây là xác suất softmax cao nhất của mô hình, KHÔNG phải xác suất chẩn đoán đã hiệu chuẩn.
  Chỉ khi `temperature` được khớp trên dữ liệu validation (xem `fit_temperature`) và ECE được kiểm tra
  thì xác suất mới đáng tin hơn, và vẫn không phải xác suất lâm sàng.
- Không có ngưỡng mặc định: ngưỡng từ chối chỉ tồn tại khi được tune trên dữ liệu và ghi vào file cấu hình.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

MIN_CALIBRATION_SAMPLES = 100
MIN_SAMPLES_PER_CLASS_THRESHOLD = 20


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature phải > 0")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------- #
# Cấu hình ngưỡng
# --------------------------------------------------------------------------- #
@dataclass
class ConfidenceConfig:
    reject_threshold: Optional[float] = None            # ngưỡng chung; None = không từ chối theo confidence
    per_class_thresholds: Dict[str, float] = field(default_factory=dict)  # ghi đè theo lớp được dự đoán
    margin_threshold: Optional[float] = None            # (top1 - top2) tối thiểu; None = không dùng
    temperature: float = 1.0                            # 1.0 = chưa hiệu chuẩn
    source: str = "default (chưa cấu hình, chưa tune trên validation)"

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature phải > 0")
        for name, v in [("reject_threshold", self.reject_threshold), ("margin_threshold", self.margin_threshold),
                        *[(f"per_class_thresholds[{k}]", v) for k, v in self.per_class_thresholds.items()]]:
            if v is not None and not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"{name} phải nằm trong [0, 1], nhận {v}")

    @property
    def threshold_configured(self) -> bool:
        return (self.reject_threshold is not None or bool(self.per_class_thresholds)
                or self.margin_threshold is not None)

    @property
    def calibrated(self) -> bool:
        return abs(self.temperature - 1.0) > 1e-9

    def decide(self, probs: Sequence[float], class_names: Sequence[str]) -> Dict[str, Any]:
        p = np.asarray(probs, dtype=np.float64)
        order = np.argsort(p)[::-1]
        idx = int(order[0])
        conf = float(p[idx])
        margin = conf - float(p[order[1]]) if len(p) > 1 else conf
        thr = self.per_class_thresholds.get(class_names[idx], self.reject_threshold)
        reasons = []
        if thr is not None and conf < thr:
            reasons.append(f"confidence {conf:.3f} thấp hơn ngưỡng {thr:.3f}")
        if self.margin_threshold is not None and margin < self.margin_threshold:
            reasons.append(f"chênh lệch top1-top2 {margin:.3f} thấp hơn ngưỡng {self.margin_threshold:.3f}")
        return {"decision": "uncertain" if reasons else "accepted", "threshold": thr, "margin": margin,
                "reasons": reasons, "threshold_configured": self.threshold_configured}


def load_confidence_config(path: str | Path, model_key: str) -> ConfidenceConfig:
    """Đọc cấu hình của một mô hình. File/mô hình không có -> cấu hình mặc định (không từ chối, T=1)."""
    path = Path(path)
    if not path.is_file():
        return ConfidenceConfig()
    entry = json.loads(path.read_text(encoding="utf-8")).get("models", {}).get(model_key)
    if not entry:
        return ConfidenceConfig()
    allowed = {f.name for f in fields(ConfidenceConfig)}
    return ConfidenceConfig(**{k: v for k, v in entry.items() if k in allowed})


def save_confidence_config(path: str | Path, model_key: str, cfg: ConfidenceConfig,
                           fit_info: Optional[Dict[str, Any]] = None) -> None:
    """Ghi/gộp cấu hình của một mô hình (không ghi đè mô hình khác)."""
    path = Path(path)
    data: Dict[str, Any] = {"models": {}}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("models", {})
    entry = asdict(cfg)
    if fit_info:
        entry["fit_info"] = fit_info
    data["models"][model_key] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Hiệu chuẩn
# --------------------------------------------------------------------------- #
def _nll(logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(labels)), labels].mean())


def fit_temperature(logits, labels, t_min: float = 0.05, t_max: float = 10.0,
                    min_samples: int = MIN_CALIBRATION_SAMPLES) -> Optional[float]:
    """Temperature scaling: T tối thiểu hóa NLL trên tập validation. Trả None nếu không đủ mẫu."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) < min_samples:
        logger.warning("Chỉ có %d mẫu (< %d): bỏ qua fit temperature.", len(y), min_samples)
        return None
    grid = np.exp(np.linspace(np.log(t_min), np.log(t_max), 200))
    losses = [_nll(z, y, t) for t in grid]
    i = int(np.argmin(losses))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 200)
    return float(fine[int(np.argmin([_nll(z, y, t) for t in fine]))])


def calibration_metrics(probs, labels, n_bins: int = 10,
                        min_samples: int = MIN_CALIBRATION_SAMPLES) -> Dict[str, Any]:
    """ECE, Brier (đa lớp), NLL, bảng reliability. Không đủ mẫu -> status='insufficient_data'."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if n < min_samples:
        return {"status": "insufficient_data", "n": n, "min_samples": min_samples}
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else (conf >= edges[0]) & (conf <= edges[1])
        if not m.any():
            continue
        acc_b, conf_b = float(correct[m].mean()), float(conf[m].mean())
        ece += m.mean() * abs(acc_b - conf_b)
        bins.append({"range": [float(edges[b]), float(edges[b + 1])], "n": int(m.sum()),
                     "accuracy": acc_b, "mean_confidence": conf_b})
    onehot = np.eye(p.shape[1])[y]
    return {"status": "ok", "n": n, "accuracy": float(correct.mean()), "mean_confidence": float(conf.mean()),
            "ece": float(ece), "brier": float(((p - onehot) ** 2).sum(axis=1).mean()),
            "nll": float(-np.log(np.clip(p[np.arange(n), y], 1e-12, 1.0)).mean()), "bins": bins}


# --------------------------------------------------------------------------- #
# Tune ngưỡng từ chối
# --------------------------------------------------------------------------- #
def _tune(conf: np.ndarray, correct: np.ndarray, target: float, min_coverage: float, grid) -> Dict[str, Any]:
    curve, chosen = [], None
    for t in grid:
        m = conf >= t
        if not m.any():
            continue
        row = {"threshold": float(t), "coverage": float(m.mean()), "accuracy_on_accepted": float(correct[m].mean())}
        curve.append(row)
        if chosen is None and row["accuracy_on_accepted"] >= target and row["coverage"] >= min_coverage:
            chosen = row
    return {"status": "ok" if chosen else "unattainable", "threshold": chosen["threshold"] if chosen else None,
            "chosen": chosen, "curve": curve, "target": target, "min_coverage": min_coverage}


def tune_reject_threshold(probs, labels, target_accuracy: float, min_coverage: float = 0.5,
                          grid=None, min_samples: int = MIN_CALIBRATION_SAMPLES) -> Dict[str, Any]:
    """Ngưỡng nhỏ nhất sao cho độ chính xác trên các mẫu được chấp nhận >= target và coverage >= min_coverage.
    'unattainable' nghĩa là không có ngưỡng nào đạt cả hai điều kiện -> KHÔNG đặt ngưỡng."""
    p, y = np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    if len(y) < min_samples:
        return {"status": "insufficient_data", "n": len(y), "threshold": None}
    grid = np.round(np.arange(0.25, 1.0, 0.01), 2) if grid is None else grid
    out = _tune(p.max(axis=1), (p.argmax(axis=1) == y).astype(float), target_accuracy, min_coverage, grid)
    out["n"] = len(y)
    return out


def tune_per_class_thresholds(probs, labels, class_names: Sequence[str], target_precision: float,
                              min_coverage: float = 0.5, grid=None) -> Dict[str, Dict[str, Any]]:
    """Ngưỡng riêng cho từng lớp được dự đoán (theo precision của lớp đó). Lớp ít mẫu bị bỏ qua."""
    p, y = np.asarray(probs, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    grid = np.round(np.arange(0.25, 1.0, 0.01), 2) if grid is None else grid
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    result: Dict[str, Dict[str, Any]] = {}
    for c, name in enumerate(class_names):
        m = pred == c
        if m.sum() < MIN_SAMPLES_PER_CLASS_THRESHOLD:
            result[name] = {"status": "insufficient_data", "n_predicted": int(m.sum()), "threshold": None}
            continue
        out = _tune(conf[m], (y[m] == c).astype(float), target_precision, min_coverage, grid)
        out["n_predicted"] = int(m.sum())
        result[name] = out
    return result
