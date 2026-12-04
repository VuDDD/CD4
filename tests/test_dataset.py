"""Test dataset pipeline bằng ảnh tổng hợp (mock chỉ dùng trong test, không phải dữ liệu thật)."""
import numpy as np
import pytest
from PIL import Image

from ai_core.datasets.skin_dataset import (
    CLASS_NAMES, DatasetError, DataLeakageError, SkinDataset, build_manifest, check_leakage,
    class_distribution, compare_with_expected, compute_class_weights, detect_imbalance, export_stats_csv,
    find_exact_duplicates_within, split_by_group, write_split_manifest,
)


def _structured(seed: int, size: int = 64) -> Image.Image:
    """Ảnh có cấu trúc thấp tần (để dHash ổn định), mỗi seed một ảnh khác nhau."""
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 255, (9, 9, 3), dtype=np.uint8)
    return Image.fromarray(low).resize((size, size), Image.Resampling.BICUBIC)


def _make_dataset(root, n_per_class=3):
    seed = 0
    for split in ("train", "val"):
        for cname in CLASS_NAMES:
            d = root / split / cname
            d.mkdir(parents=True)
            for i in range(n_per_class):
                seed += 1
                _structured(seed).save(d / f"{cname}_{i}.png")
    return root


def test_manifest_counts_and_stats(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    m = build_manifest(root)
    assert len(m.records("train")) == 12 and len(m.records("val")) == 12
    assert not m.problems
    df = export_stats_csv(m, tmp_path / "stats.csv")
    assert (tmp_path / "stats.csv").is_file()
    assert df[(df.split == "train") & (df.class_name == "acne")]["count"].iloc[0] == 3
    # số liệu mock không khớp tài liệu => phải có báo cáo lệch
    assert compare_with_expected(m)


def test_corrupt_and_unsupported_files_are_excluded_not_deleted(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    bad = root / "train" / "acne" / "broken.jpg"
    bad.write_bytes(b"this is not an image")
    txt = root / "train" / "acne" / "notes.txt"
    txt.write_text("x")
    m = build_manifest(root)
    reasons = {p.path: p.reason for p in m.problems}
    assert str(bad) in reasons and str(txt) in reasons
    assert len(m.records("train")) == 12  # ảnh lỗi không vào pipeline
    assert bad.exists() and txt.exists()  # nhưng file gốc không bị xóa


def test_wrong_class_folders_raise(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    (root / "train" / "unknown_class").mkdir()
    with pytest.raises(DatasetError):
        build_manifest(root)


def test_exact_duplicate_leakage_policies(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    src = root / "train" / "eczema" / "eczema_0.png"
    (root / "val" / "eczema" / "copy.png").write_bytes(src.read_bytes())
    m = build_manifest(root)
    with pytest.raises(DataLeakageError):
        check_leakage(m, policy="error")
    rep = check_leakage(m, policy="exclude_eval")
    assert len(rep["excluded_eval_paths"]) == 1
    assert len(m.records("val")) == 12  # 13 - 1
    assert (root / "val" / "eczema" / "copy.png").exists()


def test_near_duplicate_detected_but_not_removed(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    base = _structured(1)
    near = Image.fromarray(np.clip(np.asarray(base, dtype=np.int16) + 2, 0, 255).astype(np.uint8))
    near.save(root / "val" / "psoriasis" / "near.jpg", quality=90)
    m = build_manifest(root)
    n_val = len(m.records("val"))
    rep = check_leakage(m, policy="error", near_threshold=6)
    assert any(d["other_path"].endswith("near.jpg") for d in rep["near_duplicates"])
    assert len(m.records("val")) == n_val


def test_duplicates_within_split(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    src = root / "train" / "acne" / "acne_0.png"
    (root / "train" / "normal" / "dup.png").write_bytes(src.read_bytes())
    groups = find_exact_duplicates_within(build_manifest(root).records("train"))
    assert len(groups) == 1 and len(groups[0]) == 2


def test_class_weights_and_imbalance():
    w = compute_class_weights([594, 1010, 1646, 820])
    assert w[0] > w[3] > w[1] > w[2]  # lớp càng ít ảnh, trọng số càng lớn
    assert abs(sum(c * x for c, x in zip([594, 1010, 1646, 820], w)) - 4070) < 1e-6
    assert detect_imbalance({"a": 10, "b": 10})["imbalanced"] is False
    assert detect_imbalance({"a": 10, "b": 30})["imbalanced"] is True
    assert detect_imbalance({"a": 10, "b": 0})["imbalanced"] is True
    with pytest.raises(DatasetError):
        compute_class_weights([5, 0, 3, 2])


def test_group_split_has_no_group_overlap(tmp_path):
    root = _make_dataset(tmp_path / "ds", n_per_class=10)
    recs = build_manifest(root).records("train")
    groups = [i // 2 for i in range(len(recs))]  # mỗi bệnh nhân 2 ảnh
    tr, va = split_by_group(recs, groups, val_fraction=0.25, seed=7)
    assert tr and va and not (set(tr) & set(va))
    assert not ({groups[i] for i in tr} & {groups[i] for i in va})
    assert (tr, va) == split_by_group(recs, groups, val_fraction=0.25, seed=7)  # tái lập theo seed


def test_dataset_getitem_and_split_manifest(tmp_path):
    root = _make_dataset(tmp_path / "ds")
    m = build_manifest(root)
    ds = SkinDataset(m.records("train"))
    img, label = ds[0]
    assert img.mode == "RGB" and label == 0 and len(ds) == 12
    write_split_manifest(m, tmp_path / "rep", seed=42, strategy="test")
    assert (tmp_path / "rep" / "split_manifest.csv").is_file()
    assert (tmp_path / "rep" / "split_info.json").is_file()
    assert class_distribution(m)["count"].sum() == 24
