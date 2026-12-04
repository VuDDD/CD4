# IMPLEMENTATION PROGRESS – CD4

## Giai đoạn 2 – Xử lý dữ liệu và huấn luyện Deep Learning

**Trạng thái: MÃ NGUỒN ĐÃ VIẾT, CHƯA HUẤN LUYỆN, CHƯA ĐẠT Checkpoint 2.**

### Điều kiện và giới hạn khi thực hiện (cần đọc trước)

- Môi trường làm việc không có Internet nên **chưa đọc được repository CD4/DACN2**. Giai đoạn 0 (Audit) cũng chưa thực hiện được.
  Mọi giả định về CD4 lấy từ MASTER PROMPT: 4 lớp, thư mục `my_dataset/train|val/<lớp>`, ResNet18, EfficientNet-B0, `models/`, `reports/`.
- Môi trường không có PyTorch/torchvision và không có dataset thật, nên **chưa train, chưa load checkpoint, chưa có số liệu Accuracy/F1 nào**.
  Các con số 80.76% / 89.59% trong tài liệu cũ chỉ là tham khảo, không phải kết quả của mã mới.
- Kích thước ảnh 224 và các hyperparameter mặc định là giả định, cần đối chiếu với `train.py` gốc của CD4 khi làm Audit.

### Task đã hoàn thành (mức mã nguồn)

| Task | File | Trạng thái |
|---|---|---|
| 2.1 Dataset pipeline | `ai_core/datasets/skin_dataset.py` | Viết xong, **test đạt** (torch-free) |
| 2.2 Preprocessing | `ai_core/preprocessing/transforms.py` | Viết xong, **chưa chạy** (cần torchvision) |
| 2.3 Chống data leakage | `skin_dataset.py` (`check_leakage`, `split_by_group`, `write_split_manifest`) | Viết xong, **test đạt** |
| 2.4 Model registry | `ai_core/models/model_factory.py` | Viết xong; phần metadata **test đạt**, phần torch **chưa chạy** |
| 2.5 Training engine | `ai_core/training/train.py` | Viết xong; **chưa chạy** (import không cần torch đã kiểm tra) |
| 2.6 Evaluation | `ai_core/evaluation/evaluate.py` | Viết xong, metric/biểu đồ **test đạt**; phần chạy mô hình **chưa chạy** |
| 2.7 Checkpoint + metadata | `model_factory.py`, `train.py` | Viết xong, **chưa chạy** |

### Kết quả kiểm thử

Đã chạy (bằng trình chạy tạm thay pytest vì sandbox không cài pytest): `test_dataset.py`, `test_evaluation.py`, `test_model_metadata.py` → **16/16 đạt**.
Dữ liệu trong các test là ảnh tổng hợp chỉ dùng cho test, không phải dữ liệu bệnh da.

**Chưa chạy** (cần PyTorch): `tests/test_model_factory.py`, `tests/test_transforms.py`. Chúng tự bỏ qua khi không có torch.
Chưa chạy pytest thật; cần chạy `python -m pytest tests -v` trên máy của bạn.

### Quyết định thiết kế cần lưu ý

1. **Lazy import**: `torch`/`torchvision` chỉ import trong hàm; `SkinDataset` là lớp map-style không kế thừa `torch.utils.data.Dataset` (DataLoader vẫn dùng được).
2. **Ảnh lỗi/định dạng lạ** bị loại khỏi pipeline và ghi vào `reports/dataset_problems.csv`; file gốc không bị xóa.
3. **Leakage**: mặc định (`leakage_policy="error"`) dừng huấn luyện nếu có ảnh val trùng byte với ảnh train. `exclude_eval` loại ảnh val trùng khỏi pipeline. Ảnh *gần giống* (dHash) chỉ được báo cáo để xem tay, vì có thể là dương tính giả.
4. **Không có mã bệnh nhân** trong dữ liệu hiện biết, nên chưa thể chia theo bệnh nhân; hàm `split_by_group` sẵn sàng khi có ID. Việc chia train/val hiện tại được ghi vào `reports/split_manifest.csv` và `split_info.json`.
5. **Không có tập test riêng**. Checkpoint tốt nhất chọn theo validation nên số liệu val là ước lượng lạc quan (đã ghi vào metadata). Khuyến nghị tạo tập test độc lập, dùng `--test-dir`.
6. **Val loss** dùng CrossEntropy không trọng số để so sánh được giữa các lần chạy; loss huấn luyện dùng class weights.
7. **Lệch so với đặc tả**: `training_history.csv` được tách thành `training_history_<model>.csv`, và `model_metadata.json` chứa cả hai mô hình dưới khóa `models`, để huấn luyện mô hình thứ hai không ghi đè mô hình thứ nhất.
8. **Chưa làm**: AMP/mixed precision, hiệu chuẩn xác suất và ngưỡng từ chối (thuộc Giai đoạn 3), Grad-CAM (Giai đoạn 3).
9. Sai lệch 318 vs 317 mẫu validation: chưa thể kết luận. `dataset_problems.csv` và `dataset_statistics.csv` sẽ cho biết số ảnh đọc được thực tế khi chạy trên dữ liệu thật.

### File đã tạo

`ai_core/{datasets,preprocessing,models,training,evaluation}/` (kèm `__init__.py`), `tests/conftest.py`,
`tests/test_dataset.py`, `tests/test_evaluation.py`, `tests/test_model_metadata.py`, `tests/test_model_factory.py`,
`tests/test_transforms.py`, `docs/IMPLEMENTATION_PROGRESS.md`.

File đã sửa: không có. `train.py` và `app.py` gốc của CD4 không bị đụng tới.

### Cách chạy trên máy của bạn

```powershell
pip install torch torchvision scikit-learn pandas numpy pillow matplotlib pytest
python -m pytest tests -v
python -m ai_core.training.train --data-dir my_dataset --models resnet18 efficientnet_b0
python -m ai_core.evaluation.evaluate --data-dir my_dataset
```

Mẹo thử nhanh trước khi train đầy đủ: `--epochs 1 --device cpu`.

### Để đạt Checkpoint 2 còn cần

- [ ] Chạy toàn bộ pytest (kể cả test torch) và sửa lỗi nếu có.
- [ ] Chạy huấn luyện thật trên `my_dataset`; xem `reports/dataset_problems.csv`, kết quả kiểm tra leakage.
- [ ] Xác nhận checkpoint load được, evaluation sinh báo cáo.
- [ ] Đối chiếu với `train.py` gốc (kích thước ảnh, augmentation, thứ tự lớp) khi làm Giai đoạn 0.

### Rủi ro còn tồn tại

- Mã torch chưa từng được chạy; khả năng còn lỗi nhỏ về API/phiên bản.
- Checkpoint cũ của CD4 có thể có định dạng khác; `load_checkpoint` hỗ trợ state_dict thuần nhưng cần truyền `model_name`.
- Windows: giữ `--num-workers 0` nếu gặp lỗi DataLoader đa tiến trình.
