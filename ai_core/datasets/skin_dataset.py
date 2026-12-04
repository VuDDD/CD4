"""Dataset pipeline cho CD4 (4 lớp: acne, eczema, normal, psoriasis).

Module này KHÔNG import torch ở mức module (lazy import) nên có thể dùng cho
việc audit/thống kê dữ liệu mà không cần cài PyTorch.

Nguyên tắc:
- Không bao giờ xóa/sửa dữ liệu gốc. Ảnh lỗi hoặc bị loại chỉ bị loại khỏi pipeline và được ghi log.
- Phát hiện trùng lặp (SHA-256 cho bản sao y hệt, dHash cho ảnh gần giống) để chống data leakage.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# Thứ tự alphabet == thứ tự class_to_idx của torchvision ImageFolder.
CLASS_NAMES: Tuple[str, ...] = ("acne", "eczema", "normal", "psoriasis")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

# Số lượng ghi trong tài liệu CD4 (README/MASTER PROMPT). CHỈ để đối chiếu,
# số liệu thực tế luôn lấy từ việc quét thư mục.
EXPECTED_COUNTS: Dict[str, Dict[str, int]] = {
    "train": {"acne": 594, "eczema": 1010, "normal": 1646, "psoriasis": 820},
    "val": {"acne": 65, "eczema": 108, "normal": 66, "psoriasis": 79},
}


class DatasetError(RuntimeError):
    """Lỗi cấu trúc dataset (thiếu thư mục, lớp lạ...)."""


class DataLeakageError(RuntimeError):
    """Phát hiện ảnh trùng lặp giữa các tập."""


@dataclass
class ImageRecord:
    path: str
    label: int
    class_name: str
    split: str
    sha256: Optional[str] = None
    dhash: Optional[int] = None  # 64-bit perceptual hash


@dataclass
class ScanProblem:
    path: str
    split: str
    reason: str


@dataclass
class Manifest:
    data_dir: str
    class_names: Tuple[str, ...]
    records_by_split: Dict[str, List[ImageRecord]] = field(default_factory=dict)
    problems: List[ScanProblem] = field(default_factory=list)

    def records(self, split: str) -> List[ImageRecord]:
        if split not in self.records_by_split:
            raise DatasetError(f"Không có split '{split}'. Có: {list(self.records_by_split)}")
        return self.records_by_split[split]


# --------------------------------------------------------------------------- #
# Quét & kiểm tra ảnh
# --------------------------------------------------------------------------- #
def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _dhash(im: Image.Image) -> int:
    """Difference hash 64-bit (8 hàng x 9 cột)."""
    gray = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def _check_image(path: Path, compute_hash: bool) -> Tuple[Optional[int], Optional[str]]:
    """Trả về (dhash, lỗi). Lỗi None nghĩa là ảnh đọc được hoàn toàn."""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()  # bắt lỗi file bị cắt cụt mà verify() bỏ sót
            dh = _dhash(im) if compute_hash else None
        return dh, None
    except Exception as exc:  # noqa: BLE001 - mọi lỗi đọc ảnh đều là "ảnh lỗi"
        return None, f"{type(exc).__name__}: {exc}"


def discover_classes(split_dir: Path, expected: Sequence[str] = CLASS_NAMES) -> Dict[str, Path]:
    """Ánh xạ tên lớp chuẩn (lowercase) -> thư mục thực tế. Báo lỗi nếu thiếu/thừa lớp."""
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise DatasetError(f"Không tìm thấy thư mục: {split_dir}")
    found = {p.name.lower(): p for p in split_dir.iterdir() if p.is_dir()}
    missing = [c for c in expected if c not in found]
    extra = [c for c in found if c not in expected]
    if missing or extra:
        raise DatasetError(
            f"Lớp trong {split_dir} không khớp. Thiếu: {missing}; thừa: {extra}; mong đợi: {list(expected)}"
        )
    return {c: found[c] for c in expected}


def scan_split(
    split_dir: Path,
    split: str,
    class_names: Sequence[str] = CLASS_NAMES,
    verify: bool = True,
    compute_hashes: bool = True,
) -> Tuple[List[ImageRecord], List[ScanProblem]]:
    records: List[ImageRecord] = []
    problems: List[ScanProblem] = []
    class_dirs = discover_classes(Path(split_dir), class_names)
    for label, name in enumerate(class_names):
        files = sorted(p for p in class_dirs[name].rglob("*") if p.is_file())
        for p in files:
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                problems.append(ScanProblem(str(p), split, f"Định dạng không hỗ trợ: {p.suffix or '(none)'}"))
                continue
            dh = None
            if verify or compute_hashes:
                dh, err = _check_image(p, compute_hashes)
                if err:
                    problems.append(ScanProblem(str(p), split, err))
                    continue
            sha = _sha256_file(p) if compute_hashes else None
            records.append(ImageRecord(str(p), label, name, split, sha, dh))
    for pr in problems:
        logger.warning("Loại khỏi pipeline [%s] %s -> %s", pr.split, pr.path, pr.reason)
    return records, problems


def build_manifest(
    data_dir: str | Path,
    splits: Sequence[str] = ("train", "val"),
    class_names: Sequence[str] = CLASS_NAMES,
    verify: bool = True,
    compute_hashes: bool = True,
) -> Manifest:
    root = Path(data_dir)
    manifest = Manifest(str(root), tuple(class_names))
    for split in splits:
        recs, probs = scan_split(root / split, split, class_names, verify, compute_hashes)
        manifest.records_by_split[split] = recs
        manifest.problems.extend(probs)
        logger.info("Split '%s': %d ảnh hợp lệ, %d bị loại", split, len(recs), len(probs))
    return manifest


# --------------------------------------------------------------------------- #
# Thống kê / mất cân bằng / trọng số lớp
# --------------------------------------------------------------------------- #
def class_distribution(manifest: Manifest) -> pd.DataFrame:
    rows = []
    for split, recs in manifest.records_by_split.items():
        total = len(recs)
        for name in manifest.class_names:
            n = sum(1 for r in recs if r.class_name == name)
            rows.append({"split": split, "class_name": name, "count": n,
                         "percent_of_split": round(100.0 * n / total, 2) if total else 0.0})
    return pd.DataFrame(rows)


def detect_imbalance(counts: Dict[str, int], ratio_threshold: float = 1.5) -> Dict[str, object]:
    """Cờ mất cân bằng theo tỉ lệ lớp lớn nhất / lớp nhỏ nhất. Ngưỡng có thể cấu hình."""
    if any(v == 0 for v in counts.values()):
        empty = [k for k, v in counts.items() if v == 0]
        return {"ratio": None, "imbalanced": True, "note": f"Lớp không có ảnh: {empty}"}
    mx, mn = max(counts, key=counts.get), min(counts, key=counts.get)
    ratio = counts[mx] / counts[mn]
    return {"ratio": round(ratio, 3), "majority": mx, "minority": mn,
            "imbalanced": ratio > ratio_threshold, "ratio_threshold": ratio_threshold}


def compute_class_weights(counts_in_label_order: Sequence[int]) -> List[float]:
    """Trọng số 'balanced': n_total / (n_classes * n_c)."""
    counts = np.asarray(counts_in_label_order, dtype=np.float64)
    if (counts <= 0).any():
        raise DatasetError(f"Không thể tính class weight, có lớp không có mẫu: {counts.tolist()}")
    return (counts.sum() / (len(counts) * counts)).tolist()


def export_stats_csv(manifest: Manifest, path: str | Path) -> pd.DataFrame:
    df = class_distribution(manifest)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")  # utf-8-sig để Excel/Windows đọc đúng
    return df


def compare_with_expected(manifest: Manifest, expected=EXPECTED_COUNTS) -> List[str]:
    """Trả về danh sách sai lệch giữa số ảnh thực tế và số trong tài liệu."""
    diffs = []
    for split, exp in expected.items():
        if split not in manifest.records_by_split:
            continue
        recs = manifest.records_by_split[split]
        for name, n_exp in exp.items():
            n_act = sum(1 for r in recs if r.class_name == name)
            if n_act != n_exp:
                diffs.append(f"{split}/{name}: thực tế {n_act}, tài liệu {n_exp}")
        if len(recs) != sum(exp.values()):
            diffs.append(f"{split} tổng: thực tế {len(recs)}, tài liệu {sum(exp.values())}")
    return diffs


def export_problems_csv(manifest: Manifest, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "reason"])
        for p in manifest.problems:
            w.writerow([p.split, p.path, p.reason])


# --------------------------------------------------------------------------- #
# Trùng lặp & data leakage
# --------------------------------------------------------------------------- #
def find_exact_duplicates_across(train: Sequence[ImageRecord], other: Sequence[ImageRecord]) -> List[Dict]:
    """Ảnh trong `other` có nội dung byte-identical với ảnh trong `train`."""
    index: Dict[str, List[ImageRecord]] = {}
    for r in train:
        if r.sha256:
            index.setdefault(r.sha256, []).append(r)
    out = []
    for r in other:
        for t in index.get(r.sha256 or "", []):
            out.append({"other_path": r.path, "train_path": t.path, "other_class": r.class_name,
                        "train_class": t.class_name, "label_conflict": r.label != t.label})
    return out


def find_exact_duplicates_within(records: Sequence[ImageRecord]) -> List[List[str]]:
    groups: Dict[str, List[str]] = {}
    for r in records:
        if r.sha256:
            groups.setdefault(r.sha256, []).append(r.path)
    return [paths for paths in groups.values() if len(paths) > 1]


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def find_near_duplicates_across(
    train: Sequence[ImageRecord], other: Sequence[ImageRecord], max_hamming: int = 4, chunk: int = 256
) -> List[Dict]:
    """Cặp ảnh có dHash cách nhau <= max_hamming bit. Đây là ỨNG VIÊN cần xem xét thủ công
    (có thể là dương tính giả với ảnh da phẳng, ít chi tiết)."""
    tr = [r for r in train if r.dhash is not None]
    ot = [r for r in other if r.dhash is not None]
    if not tr or not ot:
        return []
    tr_h = np.array([r.dhash for r in tr], dtype=np.uint64)
    out = []
    for start in range(0, len(ot), chunk):
        part = ot[start:start + chunk]
        part_h = np.array([r.dhash for r in part], dtype=np.uint64)
        xor = np.ascontiguousarray(part_h[:, None] ^ tr_h[None, :])
        dist = _POPCOUNT[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=-1)
        for i, j in zip(*np.nonzero(dist <= max_hamming)):
            out.append({"other_path": part[i].path, "train_path": tr[j].path, "hamming": int(dist[i, j]),
                        "exact_bytes": part[i].sha256 is not None and part[i].sha256 == tr[j].sha256,
                        "other_class": part[i].class_name, "train_class": tr[j].class_name})
    return out


def check_leakage(
    manifest: Manifest, train_split: str = "train", eval_split: str = "val",
    policy: str = "error", near_threshold: Optional[int] = 4,
) -> Dict[str, object]:
    """Kiểm tra rò rỉ train -> eval.

    policy="error": ném DataLeakageError nếu có bản sao y hệt.
    policy="exclude_eval": loại các ảnh eval bị trùng khỏi pipeline (file gốc giữ nguyên).
    Ảnh gần giống (dHash) chỉ được báo cáo, không tự động loại.
    """
    if policy not in {"error", "exclude_eval"}:
        raise ValueError("policy phải là 'error' hoặc 'exclude_eval'")
    train, ev = manifest.records(train_split), manifest.records(eval_split)
    exact = find_exact_duplicates_across(train, ev)
    near = [] if near_threshold is None else [
        d for d in find_near_duplicates_across(train, ev, near_threshold) if not d["exact_bytes"]]
    report = {"exact_duplicates": exact, "near_duplicates": near, "excluded_eval_paths": []}
    if exact:
        msg = f"{len(exact)} cặp ảnh '{eval_split}' trùng y hệt ảnh '{train_split}'"
        if policy == "error":
            raise DataLeakageError(msg + ". Dùng leakage_policy='exclude_eval' để loại chúng khỏi pipeline.")
        bad = {d["other_path"] for d in exact}
        manifest.records_by_split[eval_split] = [r for r in ev if r.path not in bad]
        report["excluded_eval_paths"] = sorted(bad)
        logger.error("%s -> đã loại %d ảnh khỏi pipeline (file gốc giữ nguyên).", msg, len(bad))
    if near:
        logger.warning("%d cặp ảnh gần giống train/%s cần xem xét thủ công.", len(near), eval_split)
    return report


def split_by_group(
    records: Sequence[ImageRecord], groups: Sequence, val_fraction: float = 0.2, seed: int = 42
) -> Tuple[List[int], List[int]]:
    """Chia train/val theo nhóm (patient/lesion ID), cân bằng lớp ở mức có thể.
    Chỉ dùng khi dữ liệu có mã định danh bệnh nhân/tổn thương."""
    from sklearn.model_selection import StratifiedGroupKFold

    if len(records) != len(groups):
        raise ValueError("records và groups phải cùng độ dài")
    n_splits = max(2, round(1.0 / val_fraction))
    y = np.array([r.label for r in records])
    g = np.asarray(groups)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(y)), y, groups=g))
    if set(g[train_idx]) & set(g[val_idx]):
        raise DataLeakageError("Một nhóm xuất hiện ở cả train và val")
    return train_idx.tolist(), val_idx.tolist()


def write_split_manifest(manifest: Manifest, out_dir: str | Path, seed: int, strategy: str) -> None:
    """Ghi lại chính xác cách chia dữ liệu để tái lập."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "split_manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "class_name", "label", "path", "sha256"])
        for split, recs in manifest.records_by_split.items():
            for r in recs:
                w.writerow([split, r.class_name, r.label, r.path, r.sha256])
    info = {"seed": seed, "strategy": strategy, "class_names": list(manifest.class_names),
            "counts": {s: len(r) for s, r in manifest.records_by_split.items()},
            "excluded_problem_files": len(manifest.problems)}
    (out / "split_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Dataset (duck-typed map-style, tương thích torch DataLoader, không cần import torch)
# --------------------------------------------------------------------------- #
class SkinDataset:
    def __init__(self, records: Sequence[ImageRecord], transform=None):
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    @property
    def targets(self) -> List[int]:
        return [r.label for r in self.records]

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        with Image.open(rec.path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")  # xử lý ảnh chụp điện thoại bị xoay
        if self.transform is not None:
            img = self.transform(img)
        return img, rec.label
