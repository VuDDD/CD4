# Giai đoạn 4 – Backend và quản lý dữ liệu (dán vào docs/IMPLEMENTATION_PROGRESS.md)

## Trạng thái kiểm chứng (đọc trước)

| Hạng mục | Trạng thái |
|---|---|
| Biên dịch cú pháp toàn bộ `backend/` và `tests/backend/` | Đã chạy, không lỗi |
| Băm mật khẩu, JWT (hết hạn, bị sửa, sai key, alg=none), cấu hình SECRET_KEY | Đã chạy, 7/7 test đạt |
| Kiểm tra ảnh upload, giới hạn dung lượng, chặn path traversal | Đã chạy, 7/7 test đạt |
| PDF tiếng Việt (ReportLab): sinh file, kiểm tra cấu trúc, đọc lại chữ có dấu bằng pypdf | Đã chạy, 3/3 test đạt |
| FastAPI app, SQLAlchemy models/services, toàn bộ endpoint | **CHƯA CHẠY**: môi trường soạn thảo không có fastapi/sqlalchemy/pytest và không có mạng |
| `tests/backend/test_api_flow.py` (8 test tích hợp: luồng đầy đủ, cô lập dữ liệu giữa người dùng, logout, upload sai, CRUD, 503 khi AI lỗi) | **CHƯA CHẠY** |
| Nối với `ai_core` thật (Giai đoạn 3) | **CHƯA KIỂM CHỨNG**: chưa thấy code Giai đoạn 3, xem "Điểm tích hợp" |
| Docker | Chưa làm (thuộc Giai đoạn 6) |

Chưa được ghi "API working" hay "all tests passed" cho tới khi bạn chạy `pytest` trên máy có đủ thư viện.

## Task đã triển khai

- 4.1 FastAPI phân tầng: `api/` (router) → `services/` → `models/` (ORM), `schemas/`, `core/`, `database/`. App factory `create_app()`.
- 4.2 Auth: register, login, JWT (jti, exp), `/me`, logout có thu hồi token (bảng `revoked_tokens`), scrypt hash, phân quyền `admin`/`user`.
  Đăng ký công khai luôn tạo role `user` (gửi `role` bị 422). Admin đầu tiên tạo qua `BOOTSTRAP_ADMIN_USERNAME/PASSWORD`.
- 4.3 Bệnh nhân: CRUD, tìm kiếm (escape `%`/`_`), phân trang, xóa mềm.
- 4.4 Analysis: `upload` (lưu ảnh gốc, status `pending`) → `predict` (suy luận + Grad-CAM, lưu `DiagnosisDetails`) → `history`, `{id}`, `{id}/image`, `{id}/heatmap`.
- 4.5 Report: ReportLab + font Unicode, có thông tin hồ sơ, ảnh gốc, nhãn, xác suất 4 lớp, Grad-CAM, mô hình/phiên bản, thời gian, cảnh báo y khoa; kiểm tra PDF sau khi tạo; tải qua endpoint có JWT.
- 4.6 Bảo mật: xem bên dưới.
- Bổ sung: `/api/users` (admin), `/api/models`, `/api/dashboard/statistics`, `/api/health`.

## Khác với thiết kế Giai đoạn 1 (cần bạn duyệt)

1. Bảng `patients` thêm `created_by` (chủ sở hữu) và `deleted_at` (xóa mềm). Cần để thực hiện "không xem hồ sơ người khác" và "xóa theo chính sách lưu trữ".
2. Bảng `users` thêm `is_active`; thêm bảng `revoked_tokens`; bảng `analyses` thêm `error_message`.
3. `risk_level` chỉ lưu nếu `ai_core` trả về; backend không tự đặt ngưỡng nguy cơ lâm sàng.
4. Mật khẩu dùng `hashlib.scrypt` (thư viện chuẩn) thay vì bcrypt để bớt phụ thuộc.
5. Tạo bảng bằng `create_all` khi khởi động. Chưa có Alembic; chuyển sang PostgreSQL ở Giai đoạn 6 nên bổ sung migration.

## Điểm tích hợp với ai_core (cần đối chiếu với code Giai đoạn 3)

Toàn bộ nằm trong `backend/app/services/ai_adapter.py`, 3 chỗ đánh dấu `INTEGRATION POINT`:

1. `from ai_core.inference.predictor import Predictor`, gọi `Predictor(model_name=..., models_dir=...)`.
2. `predictor.predict(PIL.Image)` trả dict: `predicted_class`, `confidence`, `probabilities`, tùy chọn `model_name`, `model_version`, `risk_level`, `rejected`.
3. `from ai_core.explainability.gradcam import generate_overlay`, gọi `generate_overlay(predictor, image, target_class=...)` trả `PIL.Image` hoặc `numpy.ndarray`.

Tên/chữ ký thật của Giai đoạn 3 có thể khác; chỉ cần sửa file này. Nếu import lỗi hoặc thiếu checkpoint, API trả **503**, không trả dữ liệu giả.
Nếu Grad-CAM lỗi, kết quả phân loại vẫn được lưu nhưng không có heatmap (PDF và API nói rõ là không có).

## Bảo mật đã áp dụng

- Secret từ biến môi trường, bắt buộc >= 32 ký tự, không có giá trị mặc định.
- JWT không bị ghi log; token hết hạn/sai chữ ký/đã logout đều trả 401.
- Hồ sơ, phân tích, ảnh, heatmap, PDF: người ngoài sở hữu nhận **404** (không lộ sự tồn tại); admin xem được tất cả.
- Upload: whitelist đuôi + MIME, kiểm tra nội dung bằng Pillow, đuôi phải khớp định dạng thật, giới hạn dung lượng (mặc định 10 MB) và số pixel, tên file lưu là UUID, chặn path traversal.
- Chưa có: giới hạn tần suất đăng nhập (rate limit), khóa tài khoản sau nhiều lần sai, HTTPS (làm ở tầng reverse proxy/Docker).

## Cách chạy

```powershell
pip install -r requirements.txt -r requirements-backend.txt
python -c "import secrets; print(secrets.token_urlsafe(48))"   # dán vào SECRET_KEY trong .env
uvicorn backend.app.main:create_app --factory --reload
# Swagger: http://127.0.0.1:8000/docs
pytest tests/backend -v
```

Thêm vào `.env.example`:

```
SECRET_KEY=
DATABASE_URL=sqlite:///storage/cd4.db
ACCESS_TOKEN_EXPIRE_MINUTES=60
MAX_UPLOAD_MB=10
CORS_ORIGINS=http://localhost:5173,http://localhost:8501
BOOTSTRAP_ADMIN_USERNAME=
BOOTSTRAP_ADMIN_PASSWORD=
# PDF_FONT_PATH=C:/Windows/Fonts/arial.ttf
```

Font PDF tự tìm theo thứ tự: `PDF_FONT_PATH`, `backend/app/assets/fonts/`, DejaVu đi kèm matplotlib, Arial/Segoe UI của Windows. Không tìm được thì báo lỗi rõ ràng, không xuất PDF mất dấu.

## Việc còn lại / rủi ro

- Chạy `pytest tests/backend -v` và sửa lỗi (nếu có) trên máy của bạn, đặc biệt `test_api_flow.py`.
- Đối chiếu 3 điểm tích hợp ai_core.
- Suy luận chạy đồng bộ trong thread pool của FastAPI; nhiều người dùng đồng thời sẽ chậm. Hàng đợi tác vụ nền chỉ nên thêm nếu thực sự cần.
- `.gitignore` nên loại `storage/` (ảnh bệnh nhân, PDF, file `.db`).
- Dữ liệu ảnh bệnh nhân là dữ liệu nhạy cảm: cần chính sách lưu trữ/mã hóa khi triển khai thật.
