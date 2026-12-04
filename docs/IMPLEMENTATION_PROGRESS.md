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


---

# Giai đoạn 3 – AI Inference Engine

## Trạng thái: CHƯA đạt Checkpoint 3 (cần chạy test torch trên máy có PyTorch)

### Task hoàn thành (mã đã viết)
- 3.1 `ai_core/inference/predictor.py`: `Predictor`, `PredictorPool`, `load_image` (kiểm tra định dạng thật/kích thước/toàn vẹn), `PredictionResult`.
- 3.2 `ai_core/explainability/gradcam.py`: Grad-CAM và HiResCAM cài trực tiếp bằng PyTorch, `Explainer`, `overlay_heatmap`. Ném `ExplanationError` khi heatmap rỗng/NaN thay vì trả ảnh giả.
- 3.3 `ai_core/inference/confidence.py` + `calibrate.py`: softmax có temperature, ECE/Brier/NLL, tune ngưỡng toàn cục và theo lớp, cấu hình lưu ở `models/inference_config.json`.
- 3.4 `ai_core/inference/care_guidance.{py,json}`: hướng dẫn chăm sóc theo lớp, tách khỏi mô hình.

### Quyết định / lệch so với CD4 gốc
1. **Không có ngưỡng từ chối mặc định.** Ngưỡng chỉ tồn tại sau khi chạy `calibrate --target-accuracy ... --write`. Kết quả luôn có `threshold_configured` và `calibrated` để hạ tầng phía sau biết.
2. `confidence` là xác suất softmax, không phải xác suất chẩn đoán. Khi `calibrated=False` không được trình bày như xác suất bệnh.
3. **Grad-CAM tự cài** (không dùng `pytorch-grad-cam`); `app.py` gốc vẫn dùng thư viện cũ, không bị sửa.
4. **Target layer ResNet18 = `layer4[-1]`**, app.py gốc dùng `layer3[-1]`. Heatmap sẽ khác bản cũ; có thể truyền `target_layer` để giữ lại layer cũ.
5. **`risk` trong app.py gốc** (Thấp/Trung bình/Cao) chưa có căn cứ lâm sàng: giữ lại dưới tên `legacy_risk_label`, không dùng để kết luận. Lời khuyên bỏ tên hoạt chất cụ thể (Salicylic Acid, Benzoyl Peroxide) theo nguyên tắc không kê đơn.
6. Predictor đọc cả `best_<key>.pth` (Giai đoạn 2) lẫn tên cũ `best_efficientnet-b0.pth`. Checkpoint cũ không có `class_names` -> dùng thứ tự alphabet mặc định (có cảnh báo trong log), cần xác nhận khớp lúc train.

### File đã tạo
`ai_core/inference/{__init__,predictor,confidence,calibrate,care_guidance}.py`, `ai_core/inference/care_guidance.json`,
`ai_core/explainability/{__init__,gradcam}.py`,
`tests/{test_confidence,test_care_guidance,test_image_validation,test_overlay,test_predictor,test_gradcam}.py`.
File đã sửa: chỉ `docs/IMPLEMENTATION_PROGRESS.md` (thêm mục này).

### Kết quả kiểm thử
- Đã chạy (không cần torch): `test_confidence`, `test_care_guidance`, `test_image_validation`, `test_overlay` -> 27 passed. Toàn bộ `pytest tests` trong môi trường không có torch: 43 passed, 4 skipped (các file test torch cũ và mới tự bỏ qua).
- **Chưa chạy**: `test_predictor.py`, `test_gradcam.py`, `calibrate.py` (môi trường soạn thảo không cài được PyTorch). Chưa có bằng chứng các phần này chạy đúng.

### Cần làm để đạt Checkpoint 3
- [ ] `python -m pytest tests -v` trên máy có torch; sửa lỗi nếu có.
- [ ] Thử Predictor + Explainer trên checkpoint thật và vài ảnh thật; xem mắt overlay có hợp lý không.
- [ ] `python -m ai_core.inference.calibrate --data-dir my_dataset` (chỉ báo cáo) và xem ECE trước/sau.
- [ ] Quyết định có đặt ngưỡng từ chối không (`--target-accuracy`), tốt nhất trên tập test độc lập.

### Rủi ro còn tồn tại
- Validation vừa chọn checkpoint vừa dùng tune T/ngưỡng -> số liệu sau tune lạc quan. Chưa có tập test riêng.
- Với ~318 mẫu validation, ECE và ngưỡng theo lớp có sai số lớn (lớp ít mẫu bị bỏ qua tự động).
- `Explainer` đăng ký forward hook tạm thời trên model dùng chung; chưa an toàn nếu nhiều luồng dùng cùng một model đồng thời (xử lý ở Giai đoạn 4).
- Lớp `normal` chỉ nghĩa "không thuộc 3 bệnh đã học", không loại trừ bệnh da khác; model chưa có lớp "ngoài phân phối".

---

# Task 3 – FastAPI Backend & PDF/Excel

## Trạng thái: backend đã triển khai; API integration tests đạt 4/4

### Đã hoàn thành
- Cấu hình SQLite và storage neo theo `backend/`, SQLAlchemy models, request-scoped DB session, bcrypt password hashing, JWT bearer auth, seed tài khoản admin khi khởi động.
- Auth API (`register`, form `login`, JSON `login-json`, `me`); CRUD/search bệnh nhân, mã `PAT-YYYY-XXXX`, Fitzpatrick I–VI.
- Upload ảnh có giới hạn 30 MB, kiểm tra nội dung, chuyển TIFF sang PNG; serve ảnh upload và duyệt dataset mẫu.
- API phân tích tạo background job, status/result/history; inference adapter gọi AI Core khi checkpoint phù hợp có sẵn và trả `failed/unavailable` rõ ràng khi thiếu model.
- Dashboard statistics, recent analyses, phân bố 7 lớp, đọc training history CSV.
- PDF từng ca và tải lại PDF; Excel 2 sheet từng ca và 3 sheet tổng hợp.
- `tests/test_backend_api.py`: auth, patient CRUD, ảnh PNG/TIFF, analysis, dashboard, PDF/Excel export.

### Kiểm chứng
- `python -m pytest tests/test_backend_api.py -q` → **4 passed**.
- `python -m compileall -q backend` → hoàn tất không lỗi cú pháp.
- Full/combined pytest bị dừng do chạy kéo dài, chưa có kết quả tổng hợp; chưa xác nhận inference với checkpoint và dữ liệu y tế thật.

### Còn giới hạn
- Celery/Redis chưa được kết nối; hiện dùng FastAPI `BackgroundTasks` fallback.
- Checkpoint hiện tại thuộc bộ lớp acne/eczema/normal/psoriasis, còn API dashboard/export có schema HAM10000 7 lớp theo prompt tổng thể; cần thống nhất mô hình/dataset trước khi đưa vào vận hành.
- Font Unicode sử dụng Arial/DejaVuSans nếu máy có font; nếu không có thì fallback Helvetica (không đảm bảo hiển thị dấu tiếng Việt trên môi trường tối giản).
- Auto-seed `admin / admin123` phục vụ cấu hình phát triển theo yêu cầu; phải đổi mật khẩu trước khi triển khai.
