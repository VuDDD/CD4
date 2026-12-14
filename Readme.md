<div align="center">

# 🩺 CD4 – Nhận Diện Bệnh Da Bằng Ảnh với AI

**Tải ảnh da lên → AI dự đoán bệnh → xem vùng mô hình "nhìn" → nhận gợi ý chăm sóc**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Status](https://img.shields.io/badge/M%C3%B4%20h%C3%ACnh%20t%E1%BB%91t%20nh%E1%BA%A5t-EfficientNet--B0-success)

</div>

---

> ⚠️ **Tuyên bố miễn trừ trách nhiệm:** Đây là công cụ AI **hỗ trợ tham khảo**, phục vụ học tập và nghiên cứu. Kết quả **không thay thế chẩn đoán của bác sĩ da liễu**. Nếu có triệu chứng bất thường, hãy đến cơ sở y tế để được thăm khám.

---

## 📑 Mục lục

1. [Giới thiệu](#-giới-thiệu)
2. [Tính năng nổi bật](#-tính-năng-nổi-bật)
3. [Bài toán & 4 lớp bệnh](#-bài-toán--4-lớp-bệnh)
4. [Dataset](#-dataset)
5. [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
6. [Công nghệ sử dụng](#-công-nghệ-sử-dụng)
7. [Cài đặt](#-cài-đặt)
8. [Cách chạy](#-cách-chạy)
9. [Hướng dẫn sử dụng ứng dụng](#-hướng-dẫn-sử-dụng-ứng-dụng)
10. [Quy trình huấn luyện mô hình](#-quy-trình-huấn-luyện-mô-hình)
11. [Kết quả & so sánh mô hình](#-kết-quả--so-sánh-mô-hình)
12. [Giải thích kết quả bằng Grad-CAM / HiResCAM](#-giải-thích-kết-quả-bằng-grad-cam--hirescam)
13. [Kiểm thử](#-kiểm-thử)
14. [Hạn chế & lưu ý](#-hạn-chế--lưu-ý)
15. [Hướng phát triển](#-hướng-phát-triển)
16. [Câu hỏi thường gặp (FAQ)](#-câu-hỏi-thường-gặp-faq)
17. [Đóng góp](#-đóng-góp)

---

## 📖 Giới thiệu

**CD4** là một ứng dụng AI giúp **nhận diện bệnh da qua hình ảnh**. Dự án được xây dựng bằng **PyTorch** (huấn luyện mô hình) và **Streamlit** (giao diện web), trong đó **huấn luyện và so sánh 2 mô hình học sâu**:

| Mô hình | Mô tả ngắn |
|---|---|
| **ResNet18** | Mạng CNN nhẹ, kinh điển, dùng làm baseline |
| **EfficientNet-B0** | Mạng CNN hiệu quả hơn, cho kết quả tốt hơn rõ rệt trong dự án này |

Cả hai mô hình đều được **pretrain trên ImageNet** rồi **fine-tune** cho bài toán phân loại 4 lớp ảnh da.

Ngoài việc dự đoán, ứng dụng còn:

- Hiển thị **độ tin cậy** và **mức rủi ro** của dự đoán.
- Vẽ **heatmap (HiResCAM/Grad-CAM)** để người dùng thấy **vùng nào trên ảnh** khiến mô hình đưa ra quyết định.
- Đưa ra **gợi ý chăm sóc da** tương ứng với từng kết quả.
- Cho phép **so sánh trực tiếp 2 mô hình** trên cùng một ảnh.

---

## ✨ Tính năng nổi bật

- 📤 **Upload một hoặc nhiều ảnh** cùng lúc để dự đoán.
- 🧠 **Chọn mô hình** (ResNet18 / EfficientNet-B0) ngay ở thanh bên (sidebar).
- 📊 **Biểu đồ xác suất 4 lớp** cho từng ảnh.
- 🔥 **Heatmap HiResCAM / Grad-CAM** giải thích vùng ảnh quan trọng.
- 🆚 **Bảng so sánh dự đoán giữa 2 mô hình** trên cùng ảnh.
- 💡 **Lời khuyên chăm sóc** theo từng loại bệnh.
- 📈 **Tab so sánh mô hình**: accuracy, precision, recall, F1 + biểu đồ.
- 📑 **Tab báo cáo chi tiết**: confusion matrix và classification report cho từng mô hình.
- ⚖️ **Xử lý mất cân bằng dữ liệu** bằng class weights.
- 🔄 **Tăng cường dữ liệu (augmentation)** đa dạng khi huấn luyện.

---

## 🎯 Bài toán & 4 lớp bệnh

Dự án giải bài toán **phân loại ảnh (image classification)** với **4 lớp**:

| Nhãn (tên thư mục) | Tiếng Việt | Ghi chú |
|---|---|---|
| `acne` | Mụn trứng cá | Tổn thương dạng mụn, viêm nang lông |
| `eczema` | Viêm da cơ địa | Da khô, ngứa, đỏ, bong tróc |
| `normal` | Da bình thường | Da khỏe mạnh |
| `psoriasis` | Vảy nến | Mảng đỏ, có vảy trắng bạc |

---

## 🗂️ Dataset

Dữ liệu nằm trong thư mục `my_dataset/` theo định dạng của `torchvision.datasets.ImageFolder`.

### Cấu trúc bắt buộc

```text
my_dataset/
├── train/
│   ├── acne/
│   ├── eczema/
│   ├── normal/
│   └── psoriasis/
└── val/
    ├── acne/
    ├── eczema/
    ├── normal/
    └── psoriasis/
```

> Tên thư mục con chính là **nhãn lớp**. Nếu đổi tên hoặc thiếu thư mục, quá trình huấn luyện sẽ lỗi hoặc cho ra nhãn sai.

### Thống kê số lượng ảnh

**Tập huấn luyện (train)**

| Lớp | Số ảnh |
|---|---:|
| acne | 594 |
| eczema | 1010 |
| normal | 1646 |
| psoriasis | 820 |
| **Tổng** | **4070** |

**Tập kiểm định (validation)**

| Lớp | Số ảnh |
|---|---:|
| acne | 65 |
| eczema | 108 |
| normal | 66 |
| psoriasis | 79 |
| **Tổng** | **318** |

### Nhận xét về dữ liệu

- Dữ liệu **bị lệch lớp**: lớp `normal` chiếm nhiều nhất (~40% tập train), lớp `acne` ít nhất. Dự án xử lý bằng **class weights** trong hàm loss.
- Classification report ghi tổng `support = 317` trong khi thống kê thư mục là `318`. Chênh lệch 1 ảnh có thể do file ẩn, ảnh lỗi không đọc được, hoặc báo cáo được sinh ở thời điểm dữ liệu khác một chút.

---

## 📁 Cấu trúc thư mục

```text
CD4/
├── app.py                  # Ứng dụng Streamlit (giao diện dự đoán + so sánh + báo cáo)
├── train.py                # Script huấn luyện & đánh giá 2 mô hình
├── model_comparison.csv    # Bảng so sánh chỉ số 2 mô hình
├── requirements.txt        # Danh sách thư viện Python
├── docker-compose.yml      # Cấu hình chạy dự án bằng Docker
├── start_dev.bat           # Script khởi động môi trường dev (Windows)
├── .env.example            # Mẫu biến môi trường (copy thành .env)
├── .gitignore
├── Readme.md               # Tài liệu này
│
├── my_dataset/             # Dataset (train / val, mỗi lớp một thư mục)
├── models/                 # Trọng số mô hình đã huấn luyện
│   ├── best_resnet18.pth
│   └── best_efficientnet-b0.pth
├── reports/                # Biểu đồ & báo cáo (confusion matrix, training plot, ...)
│
├── ai/                     # Mã nguồn / tài nguyên liên quan phần AI
├── ai_core/                # Lõi xử lý AI
├── backend/                # Phần backend (API / xử lý phía server)
├── frontend/src/           # Mã nguồn giao diện frontend
├── data/                   # Dữ liệu bổ sung
├── docs/                   # Tài liệu dự án
└── tests/                  # Các file kiểm thử
```

> 📝 **Ghi chú cho người viết README:** các thư mục `ai/`, `ai_core/`, `backend/`, `frontend/`, `data/`, `docs/`, `tests/` được mô tả theo tên thư mục. Hãy đối chiếu và chỉnh lại phần giải thích cho khớp với nội dung thực tế mà nhóm đã đẩy vào.

---

## 🛠️ Công nghệ sử dụng

| Nhóm | Thư viện / công cụ |
|---|---|
| Deep Learning | `torch`, `torchvision` |
| Giải thích mô hình | `pytorch-grad-cam` (HiResCAM / Grad-CAM) |
| Giao diện web | `streamlit` |
| Xử lý dữ liệu | `numpy`, `pandas`, `Pillow (PIL)` |
| Trực quan hóa | `matplotlib`, `seaborn` |
| Đánh giá mô hình | `scikit-learn` |
| Tiện ích | `tqdm` |
| Triển khai | `Docker`, `docker-compose` |

---

## ⚙️ Cài đặt

### Yêu cầu hệ thống

- **Python 3.9 trở lên** (khuyến nghị 3.10 hoặc 3.11)
- **pip** (trình quản lý gói Python)
- (Tùy chọn) **Git**, **Docker**
- RAM tối thiểu 8 GB; có GPU sẽ huấn luyện nhanh hơn

### Bước 1 – Tải mã nguồn

```bash
git clone https://github.com/VuDDD/CD4.git
cd CD4
```

### Bước 2 – Tạo môi trường ảo (khuyến nghị)

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Bước 3 – Cài thư viện

```bash
pip install -r requirements.txt
```

### Bước 4 – Cấu hình biến môi trường (nếu cần)

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Sau đó mở file `.env` và điền các giá trị cần thiết theo hướng dẫn trong `.env.example`.

---

## 🚀 Cách chạy

### Cách 1 – Chạy ứng dụng Streamlit (nhanh nhất)

```bash
streamlit run app.py
```

Mở trình duyệt tại địa chỉ hiển thị trong terminal (mặc định `http://localhost:8501`).

> Cần có sẵn 2 file mô hình trong thư mục `models/`: `best_resnet18.pth` và `best_efficientnet-b0.pth`.

### Cách 2 – Chạy bằng script dev (Windows)

Nhấp đúp hoặc chạy trong terminal:

```bat
start_dev.bat
```

### Cách 3 – Chạy bằng Docker

```bash
docker-compose up --build
```

### Cách 4 – Huấn luyện lại mô hình

```bash
python train.py
```

Script sẽ huấn luyện cả 2 mô hình, lưu trọng số tốt nhất và sinh toàn bộ báo cáo (xem phần [Quy trình huấn luyện](#-quy-trình-huấn-luyện-mô-hình)).

---

## 🖥️ Hướng dẫn sử dụng ứng dụng

Giao diện Streamlit gồm **3 tab**:

### Tab 1 – 🔍 Dự đoán

1. Ở **sidebar**, chọn mô hình muốn dùng (mô hình này cũng được dùng để vẽ heatmap).
2. Bấm **Upload** và chọn **một hoặc nhiều ảnh** da.
3. Ứng dụng sẽ hiển thị cho mỗi ảnh:
   - Ảnh gốc
   - **Bệnh được dự đoán**
   - **Độ tin cậy** (%)
   - **Mức rủi ro**
   - **Biểu đồ xác suất** của 4 lớp
   - **Heatmap HiResCAM** (vùng mô hình tập trung)
   - **Bảng so sánh dự đoán** giữa ResNet18 và EfficientNet-B0
   - **Lời khuyên chăm sóc** phù hợp

**Mẹo để có kết quả tốt:**

- Chụp ảnh **đủ sáng, rõ nét**, không bị rung.
- **Đưa vùng da cần xem vào giữa khung hình**, tránh nhiều vật thể nền.
- Tránh dùng filter làm sai lệch màu da.

### Tab 2 – 📊 So sánh mô hình

- Đọc dữ liệu từ `model_comparison.csv`.
- Hiển thị các chỉ số **accuracy, precision, recall, F1**.
- **Tự động khuyến nghị mô hình tốt nhất** (ưu tiên F1, sau đó đến accuracy).
- Hiển thị các biểu đồ: `model_comparison.png`, `dataset_distribution.png` và biểu đồ quá trình huấn luyện của từng mô hình.

### Tab 3 – 📑 Báo cáo chi tiết

- Chọn mô hình cần xem.
- Xem **confusion matrix** (ma trận nhầm lẫn).
- Xem **classification report** (precision / recall / F1 / support của từng lớp).

---

## 🧪 Quy trình huấn luyện mô hình

Toàn bộ quy trình nằm trong `train.py`.

### 1. Chọn thiết bị tính toán

- Ưu tiên **`mps`** nếu chạy trên Apple Silicon (M1/M2/M3...).
- Nếu không thì dùng **`cpu`**.
- ⚠️ Code hiện **chưa ưu tiên `cuda`**, nên trên máy có GPU NVIDIA sẽ **không tự dùng GPU** (xem [Hạn chế](#-hạn-chế--lưu-ý) để biết cách sửa).

### 2. Nạp dữ liệu

```python
datasets.ImageFolder("my_dataset/train")
datasets.ImageFolder("my_dataset/val")
```

### 3. Tiền xử lý & tăng cường dữ liệu

| Giai đoạn | Các bước |
|---|---|
| **Train** | Resize 256×256 → `RandomResizedCrop` 224 → `RandomHorizontalFlip` → `RandomRotation` (±30°) → `ColorJitter` → `GaussianBlur` → Normalize (chuẩn ImageNet) |
| **Validation** | Resize 224×224 → Normalize (chuẩn ImageNet) |

### 4. Mô hình

- **ResNet18** (pretrained ImageNet)
- **EfficientNet-B0** (pretrained ImageNet)
- Thay **lớp phân loại cuối** để đầu ra là **4 lớp**.

### 5. Hàm mất mát & tối ưu

| Thành phần | Cấu hình |
|---|---|
| Loss | `CrossEntropyLoss` **có class weights** (bù cho dữ liệu lệch lớp) |
| Optimizer | `AdamW` (`lr = 0.001`, `weight_decay = 1e-4`) |
| Scheduler | `CosineAnnealingLR` |
| Số epoch | **15** cho mỗi mô hình |

### 6. Lưu mô hình tốt nhất

Mô hình được lưu theo **validation accuracy cao nhất**:

- `best_resnet18.pth`
- `best_efficientnet-b0.pth`

### 7. Báo cáo được sinh ra

- Confusion matrix
- Classification report
- Biểu đồ quá trình huấn luyện (training plot)
- Biểu đồ phân bố dataset
- `model_comparison.csv` + biểu đồ so sánh mô hình

---

## 🏆 Kết quả & so sánh mô hình

### Chỉ số tổng thể (trên tập validation)

| Mô hình | Accuracy | Precision | Recall | F1 (macro) |
|---|---:|---:|---:|---:|
| ResNet18 | 80.76% | 81.54% | 82.22% | 81.81% |
| **EfficientNet-B0** 🥇 | **89.59%** | **90.48%** | **90.78%** | **90.58%** |

👉 **Kết luận:** **EfficientNet-B0** vượt trội ResNet18 ở mọi chỉ số, nên là **mô hình được khuyến nghị để triển khai**.

### F1-score theo từng lớp

| Lớp | ResNet18 | EfficientNet-B0 |
|---|---:|---:|
| acne | 81.75% | **96.18%** |
| eczema | 76.42% | **85.71%** |
| normal | **98.48%** | 97.71% |
| psoriasis | 70.59% | **82.72%** |

### Nhận xét

- ✅ Cả hai mô hình nhận diện lớp **`normal`** rất tốt (F1 > 97%).
- ⚠️ Hai lớp **khó nhất** là **`psoriasis`** và **`eczema`** vì hình thái bệnh dễ nhầm lẫn với nhau.
- 🚀 **EfficientNet-B0 cải thiện rõ rệt** ở `acne` (+14.4 điểm F1), `psoriasis` (+12.1 điểm) và `eczema` (+9.3 điểm).

Xem thêm biểu đồ và confusion matrix chi tiết trong thư mục [`reports/`](reports/).

---

## 🔥 Giải thích kết quả bằng Grad-CAM / HiResCAM

Mô hình học sâu thường bị xem là "hộp đen". Để minh bạch hơn, ứng dụng dùng thư viện **`pytorch-grad-cam`** để tạo **heatmap**:

- Vùng **đỏ/nóng**: khu vực ảnh có ảnh hưởng **lớn** đến quyết định của mô hình.
- Vùng **xanh/lạnh**: khu vực ảnh có ảnh hưởng **nhỏ**.

**Lợi ích:**

- Kiểm tra mô hình có đang "nhìn" đúng **vùng tổn thương da** hay chỉ nhìn vào nền/vật thể không liên quan.
- Tăng độ tin cậy và dễ giải thích kết quả cho người dùng.
- Phát hiện lỗi dữ liệu hoặc hiện tượng mô hình học sai đặc trưng.

> Heatmap được tạo từ **mô hình đang chọn ở sidebar**.

---

## ✅ Kiểm thử

Các file kiểm thử nằm trong thư mục `tests/`. Chạy bằng:

```bash
pytest tests/
```

> Nếu chưa cài `pytest`: `pip install pytest`.

---

## ⚠️ Hạn chế & lưu ý

| # | Vấn đề | Gợi ý xử lý |
|---|---|---|
| 1 | **Lỗi encoding tiếng Việt** trong `app.py` và `train.py` (hiện ký tự lỗi dạng `MÃ¡`, `Ä`, `ðŸ`...) | Lưu lại file ở chuẩn **UTF-8** |
| 2 | `train.py` **chưa hỗ trợ CUDA** (chỉ `mps`/`cpu`) | Thêm kiểm tra `torch.cuda.is_available()` trước `mps` |
| 3 | `train.py` lưu output ở **thư mục gốc**, còn model/report đang để trong `models/` và `reports/` | App đã đọc được cả hai vị trí; nên thống nhất về một chỗ |
| 4 | **Dữ liệu lệch lớp** (`normal` nhiều nhất) | Đã dùng class weights; có thể thử thêm oversampling / thu thập thêm dữ liệu |
| 5 | Lệch 1 ảnh giữa thống kê val (318) và classification report (317) | Kiểm tra ảnh lỗi/file ẩn trong `my_dataset/val` |
| 6 | Tập validation nhỏ (318 ảnh) | Kết quả có thể dao động; nên đánh giá thêm trên tập test độc lập |
| 7 | Chỉ phân loại **4 lớp** | Ảnh ngoài 4 lớp này vẫn sẽ bị ép vào 1 trong 4 lớp |

**Ví dụ sửa chọn thiết bị để hỗ trợ GPU NVIDIA:**

```python
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
```

---

## 🔭 Hướng phát triển

- [ ] Thêm hỗ trợ **CUDA** và huấn luyện đa GPU.
- [ ] Mở rộng thêm nhiều **loại bệnh da** khác.
- [ ] Thử các kiến trúc mạnh hơn (EfficientNet-B3, ConvNeXt, Vision Transformer...).
- [ ] Thêm **tập test độc lập** và **cross-validation**.
- [ ] Thêm cơ chế **phát hiện ảnh không phải da** (out-of-distribution).
- [ ] Hoàn thiện **API backend** và **giao diện frontend** riêng.
- [ ] Triển khai lên **cloud** (Hugging Face Spaces, Streamlit Cloud, VPS...).
- [ ] Hỗ trợ **đa ngôn ngữ** cho giao diện.

---

## ❓ Câu hỏi thường gặp (FAQ)

**1. Vì sao nên dùng EfficientNet-B0 thay vì ResNet18?**
Vì EfficientNet-B0 đạt accuracy 89.59% và F1 90.58%, cao hơn hẳn ResNet18 (80.76% / 81.81%), đặc biệt ở các lớp khó như `psoriasis` và `eczema`.

**2. Chạy app báo không tìm thấy model?**
Kiểm tra hai file `best_resnet18.pth` và `best_efficientnet-b0.pth` đã nằm trong thư mục `models/` (hoặc thư mục gốc) chưa. Nếu chưa có, chạy `python train.py` để huấn luyện lại.

**3. Máy có GPU NVIDIA nhưng huấn luyện vẫn chậm?**
Code hiện chưa chọn `cuda`. Xem đoạn sửa ở phần [Hạn chế & lưu ý](#-hạn-chế--lưu-ý).

**4. Chữ tiếng Việt trong app bị lỗi font?**
Đó là lỗi encoding. Mở `app.py` và `train.py` rồi lưu lại ở chuẩn **UTF-8**.

**5. Có thể dùng kết quả để chẩn đoán bệnh không?**
**Không.** Đây chỉ là công cụ tham khảo, không thay thế bác sĩ.

**6. Muốn thêm một loại bệnh mới thì làm sao?**
Tạo thêm thư mục lớp mới trong `my_dataset/train/` và `my_dataset/val/`, cập nhật số lớp đầu ra, danh sách nhãn và lời khuyên trong `app.py`, rồi huấn luyện lại.

---

## 🤝 Đóng góp

Mọi đóng góp đều được hoan nghênh!

1. **Fork** repository.
2. Tạo nhánh mới: `git checkout -b feature/ten-tinh-nang`
3. Commit thay đổi: `git commit -m "Thêm tính năng ..."`
4. Push lên nhánh: `git push origin feature/ten-tinh-nang`
5. Mở **Pull Request**.

---

## 📜 Giấy phép

Dự án hiện chưa khai báo giấy phép. Nhóm có thể bổ sung file `LICENSE` (ví dụ MIT) nếu muốn công khai chia sẻ.

---

<div align="center">

**Được thực hiện bởi nhóm CD4** · Repo: [VuDDD/CD4](https://github.com/VuDDD/CD4)

⭐ Nếu thấy hữu ích, hãy cho dự án một ngôi sao nhé!

</div>
