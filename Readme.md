Dự án này là một app AI nhận diện bệnh da bằng ảnh, dùng PyTorch + Streamlit, huấn luyện và so sánh 2 mô hình: ResNet18 và EfficientNet-B0.
Tổng Quan
File chính để chạy app: app.py
File huấn luyện model: train.py
Dataset: my_dataset/train và my_dataset/val
Model đã train: models/best_resnet18.pth, models/best_efficientnet-b0.pth
Báo cáo/biểu đồ: reports/
Kết quả so sánh: model_comparison.csv
Bài Toán
Dự án phân loại ảnh da thành 4 lớp:
text



acne       -> mụn trứng cá
eczema     -> viêm da cơ địa
normal     -> da bình thường
psoriasis  -> vảy nến

App cho phép upload ảnh da, dự đoán bệnh, hiển thị độ tin cậy, gợi ý chăm sóc, và tạo heatmap HiResCAM/Grad-CAM để xem vùng ảnh nào khiến model ra quyết định.
Cấu Trúc Dataset
Train:
text



acne:       594 ảnh
eczema:    1010 ảnh
normal:    1646 ảnh
psoriasis:  820 ảnh
Tổng train: 4070 ảnh

Validation:
text



acne:        65 ảnh
eczema:     108 ảnh
normal:      66 ảnh
psoriasis:   79 ảnh
Tổng val:   318 ảnh theo thống kê thư mục

Lưu ý nhỏ: classification report ghi tổng support là 317, trong khi thống kê file validation là 318. Có thể có 1 file không được ImageFolder đọc, file ẩn, ảnh lỗi, hoặc khác biệt lúc train/report được tạo.
Luồng Huấn Luyện Trong train.py
Chọn thiết bị:
Ưu tiên mps nếu chạy trên Apple Silicon.
Nếu không thì dùng cpu.
Code hiện chưa ưu tiên cuda, nên trên máy NVIDIA sẽ không tự dùng GPU CUDA.

Load dataset bằng:

python



datasets.ImageFolder("my_dataset/train")
datasets.ImageFolder("my_dataset/val")

Cấu trúc thư mục phải đúng dạng:
text



my_dataset/
  train/
    acne/
    eczema/
    normal/
    psoriasis/
  val/
    acne/
    eczema/
    normal/
    psoriasis/

Augmentation train:
Resize 256x256
RandomResizedCrop 224
RandomHorizontalFlip
RandomRotation 30 độ
ColorJitter
GaussianBlur
Normalize ImageNet

Validation transform:
Resize 224x224
Normalize ImageNet

Train 2 model:
ResNet18 pretrained ImageNet
EfficientNet-B0 pretrained ImageNet

Thay lớp cuối để output 4 lớp.

Loss:
CrossEntropyLoss
Có dùng class weights để xử lý lệch dữ liệu.

Optimizer:
AdamW(lr=0.001, weight_decay=1e-4)

Scheduler:
CosineAnnealingLR

Mỗi model train 15 epochs.

Lưu model tốt nhất theo validation accuracy:

text



best_resnet18.pth
best_efficientnet-b0.pth

Sinh báo cáo:confusion matrix
classification report
training plot
dataset distribution
model comparison CSV + chart

Kết Quả Model
Theo model_comparison.csv:
text



ResNet18:
accuracy  = 80.76%
precision = 81.54%
recall    = 82.22%
f1        = 81.81%

EfficientNet-B0:
accuracy  = 89.59%
precision = 90.48%
recall    = 90.78%
f1        = 90.58%

=> EfficientNet-B0 là model nên triển khai, vì F1 macro và accuracy đều cao hơn ResNet18.
Hiệu Năng Theo Lớp
ResNet18:
text



acne:      f1 81.75%
eczema:    f1 76.42%
normal:    f1 98.48%
psoriasis: f1 70.59%

EfficientNet-B0:
text



acne:      f1 96.18%
eczema:    f1 85.71%
normal:    f1 97.71%
psoriasis: f1 82.72%

Điểm đáng chú ý: cả hai model đều nhận diện normal rất tốt. Lớp khó hơn là psoriasis và eczema, nhưng EfficientNet-B0 cải thiện rõ.
Luồng App Trong app.py
App Streamlit có 3 tab:
text



1. Dự đoán
2. So sánh mô hình
3. Báo cáo chi tiết

Tab Dự đoán:
Upload một hoặc nhiều ảnh.
Chạy dự đoán bằng model đã load.
Model được chọn ở sidebar sẽ dùng để tạo HiResCAM.
Hiển thị:ảnh gốc
dự đoán bệnh
độ tin cậy
mức rủi ro
biểu đồ xác suất 4 lớp
heatmap HiResCAM
bảng so sánh dự đoán giữa 2 model
lời khuyên chăm sóc

Tab So sánh mô hình:
Đọc model_comparison.csv.
Hiển thị metric accuracy, precision, recall, f1.
Tự khuyến nghị model tốt nhất theo f1, sau đó accuracy.
Hiển thị ảnh:model_comparison.png
dataset_distribution.png
training plot từng model

Tab Báo cáo chi tiết:
Chọn model.
Xem confusion matrix.
Xem classification report.
Các Thư Viện Chính
Dự án dùng:
streamlit
torch
torchvision
pytorch-grad-cam
numpy
pandas
PIL
matplotlib
seaborn
scikit-learn
tqdm
Hiện chưa thấy requirements.txt, nên nếu muốn chạy lại trên máy khác thì nên tạo file này.
Cách Chạy
Chạy app:
powershell



streamlit run app.py

Train lại model:
powershell



python train.py

Điểm Cần Chú Ý
Text tiếng Việt trong app.py và train.py đang bị lỗi encoding kiểu MÃ¡, Ä, ðŸ.... Nên sửa file về UTF-8 chuẩn.
train.py lưu output ở root project, còn app ưu tiên đọc cả root và thư mục models/reports. Hiện model nằm trong models, report nằm trong reports, app vẫn đọc được.
train.py hiện chỉ chọn mps hoặc cpu, chưa chọn cuda.
Đây là app hỗ trợ tham khảo, không thay thế chẩn đoán bác sĩ. App đã có cảnh báo này, đúng hướng.
Dataset bị lệch lớp, nhất là normal nhiều hơn các lớp khác; code đã dùng class weights để giảm ảnh hưởng.
Nói ngắn gọn: đây là một pipeline khá đầy đủ cho bài toán phân loại ảnh bệnh da: train 2 CNN pretrained, đánh giá bằng nhiều metric, lưu model/report, rồi triển khai Streamlit với dự đoán + Grad-CAM + khuyến nghị chăm sóc.