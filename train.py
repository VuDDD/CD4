# =====================================================
# IMPORT THƯ VIỆN
# =====================================================
# PyTorch là framework chính dùng để huấn luyện mô hình Deep Learning.
import torch
import torch.nn as nn
import torch.optim as optim

# csv dùng để ghi bảng so sánh kết quả các mô hình.
import csv
import os

# datasets.ImageFolder đọc dataset theo cấu trúc thư mục class; transforms xử lý/augment ảnh.
from torchvision import datasets, transforms

# Hai kiến trúc CNN được dùng trong dự án và bộ trọng số pretrained trên ImageNet.
from torchvision.models import resnet18, efficientnet_b0
from torchvision.models import ResNet18_Weights, EfficientNet_B0_Weights

# Các metric đánh giá chất lượng mô hình phân loại.
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

# Cấu hình cache ngay trong project để tránh lỗi quyền ghi và giúp tải pretrained weights ổn định hơn.
os.environ.setdefault("XDG_CACHE_HOME", ".cache")
os.environ.setdefault("MPLCONFIGDIR", ".matplotlib-cache")
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Matplotlib dùng backend Agg để vẽ biểu đồ ra file PNG mà không cần mở cửa sổ giao diện.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ===== 1. Device =====
# Chọn thiết bị huấn luyện: ưu tiên MPS trên Apple Silicon, nếu không có thì dùng CPU.
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# ===== 2. Transform (Đã tối ưu) =====
# Transform cho tập train có augmentation để model thấy nhiều biến thể ảnh hơn và giảm overfitting.
train_transform = transforms.Compose([
    # Resize trước để ảnh đầu vào có kích thước đủ lớn cho bước crop.
    transforms.Resize((256, 256)),
    # Cắt ngẫu nhiên vùng 224x224, mô phỏng việc ảnh được chụp ở khoảng cách/vị trí khác nhau.
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    # Lật ngang ảnh với xác suất 50%, hữu ích vì tổn thương da có thể xuất hiện ở hai bên mặt/cơ thể.
    transforms.RandomHorizontalFlip(p=0.5),
    # Xoay ảnh ngẫu nhiên giúp model ít phụ thuộc vào góc chụp.
    transforms.RandomRotation(30),
    # Thay đổi sáng/tương phản/màu để model bền hơn với điều kiện ánh sáng khác nhau.
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
    # Làm mờ nhẹ để tăng khả năng tổng quát hóa với ảnh không hoàn toàn sắc nét.
    transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 2.0)),
    # Chuyển PIL Image sang Tensor PyTorch.
    transforms.ToTensor(),
    # Chuẩn hóa theo mean/std của ImageNet vì model pretrained cũng được học với chuẩn này.
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Transform validation không dùng augmentation để đánh giá khách quan trên ảnh gốc.
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ===== 3. Load dataset =====
# ImageFolder yêu cầu mỗi class là một thư mục con, ví dụ my_dataset/train/acne, eczema, normal, psoriasis.
train_dataset = datasets.ImageFolder("my_dataset/train", transform=train_transform)
val_dataset = datasets.ImageFolder("my_dataset/val", transform=val_transform)

# pin_memory chỉ có lợi khi dùng CUDA; num_workers=0 an toàn trên Windows và tránh lỗi multiprocessing.
pin_memory = device.type == "cuda"
num_workers = 0

# DataLoader chia dataset thành từng batch để train/validate hiệu quả.
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

# Danh sách lớp được lấy tự động từ tên thư mục, thứ tự này phải khớp với output của model.
class_names = train_dataset.classes
print("Classes:", class_names)

# ===== 4. Danh sách 2 mô hình =====
# Mỗi phần tử gồm hàm tạo model và bộ pretrained weights mặc định.
model_configs = {
    "ResNet18": (resnet18, ResNet18_Weights.DEFAULT),
    "EfficientNet-B0": (efficientnet_b0, EfficientNet_B0_Weights.DEFAULT),
}

# Class weights
# Tính số ảnh mỗi lớp để xử lý mất cân bằng dữ liệu.
class_counts = torch.bincount(torch.tensor(train_dataset.targets), minlength=len(class_names)).float()
# Lớp có ít ảnh sẽ có trọng số lớn hơn trong CrossEntropyLoss.
weights = 1.0 / class_counts
weights = weights / weights.sum()
print("Class counts:", class_counts.tolist())
print("Class weights:", weights.tolist())


def model_slug(model_name):
    """Chuyển tên model thành chuỗi dùng trong tên file output."""
    return model_name.lower()


def plot_dataset_distribution():
    """Vẽ biểu đồ số lượng ảnh train/validation theo từng lớp bệnh."""
    train_counts = torch.bincount(torch.tensor(train_dataset.targets), minlength=len(class_names)).tolist()
    val_counts = torch.bincount(torch.tensor(val_dataset.targets), minlength=len(class_names)).tolist()

    x = range(len(class_names))
    width = 0.35

    plt.figure(figsize=(10, 6))
    plt.bar([i - width / 2 for i in x], train_counts, width=width, label="Train")
    plt.bar([i + width / 2 for i in x], val_counts, width=width, label="Validation")
    plt.xticks(list(x), class_names)
    plt.xlabel("Class")
    plt.ylabel("Number of images")
    plt.title("Dataset Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("dataset_distribution.png", dpi=150)
    plt.close()


def plot_training_history(model_name, history):
    """Vẽ loss train, loss validation và validation accuracy theo từng epoch."""
    slug = model_slug(model_name)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, history["val_loss"], marker="o", label="Val Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")

    ax2 = ax1.twinx()
    ax2.plot(epochs, history["val_acc"], marker="s", label="Val Accuracy", color="#2ca02c")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1)

    lines = ax1.get_lines() + ax2.get_lines()
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")
    plt.title(f"Training History - {model_name}")
    plt.tight_layout()
    plt.savefig(f"training_plot_{slug}.png", dpi=150)
    plt.close()


def evaluate_model(model, model_name):
    """Đánh giá model trên validation set và sinh confusion matrix/classification report."""
    slug = model_slug(model_name)
    # eval() chuyển model sang chế độ suy luận, không cập nhật batchnorm/dropout.
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            # Forward pass để lấy logits, sau đó chọn class có logit lớn nhất.
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Confusion matrix cho biết từng lớp bị nhầm sang lớp nào.
    cm = confusion_matrix(y_true, y_pred)
    cm_path = f"confusion_matrix_{slug}.png"
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # Classification report gồm precision, recall, f1-score và support cho từng lớp.
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    report_path = f"classification_report_{slug}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Classification Report for {model_name}\n")
        f.write("=" * 60 + "\n")
        f.write(report)

    # Macro average xem các lớp quan trọng ngang nhau, phù hợp khi dataset có mất cân bằng.
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm_path,
        "classification_report": report_path,
    }


def save_model_comparison(results):
    """Lưu metric của các model vào CSV và vẽ biểu đồ so sánh."""
    csv_path = "model_comparison.csv"
    fieldnames = ["model", "accuracy", "precision", "recall", "f1", "best_model_path"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "model": result["model"],
                "accuracy": f"{result['accuracy']:.4f}",
                "precision": f"{result['precision']:.4f}",
                "recall": f"{result['recall']:.4f}",
                "f1": f"{result['f1']:.4f}",
                "best_model_path": result["best_model_path"],
            })

    labels = [result["model"] for result in results]
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = range(len(labels))
    width = 0.18

    plt.figure(figsize=(11, 6))
    for idx, metric in enumerate(metrics):
        offsets = [i + (idx - 1.5) * width for i in x]
        values = [result[metric] for result in results]
        plt.bar(offsets, values, width=width, label=metric.capitalize())

    plt.xticks(list(x), labels)
    plt.ylim(0, 1)
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.close()


# ====================== TRAINING FUNCTION ======================
def train_one_model(model_name, model_fn, weights_enum, epochs=15):
    """Huấn luyện một model, lưu trọng số tốt nhất và đánh giá lại sau khi train."""
    print(f"\n{'='*80}")
    print(f"🚀 TRAINING {model_name.upper()}")
    print(f"{'='*80}")

    slug = model_slug(model_name)

    # Khởi tạo model với pretrained ImageNet để áp dụng transfer learning.
    model = model_fn(weights=weights_enum)
    
    # Điều chỉnh lớp đầu ra để model dự đoán đúng số class của dataset bệnh da.
    if "ResNet" in model_name:
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, len(class_names))
    elif model_name == "EfficientNet-B0":
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, len(class_names))

    model = model.to(device)

    # CrossEntropyLoss phù hợp cho phân loại đa lớp; weight giúp giảm ảnh hưởng mất cân bằng lớp.
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    # AdamW là optimizer ổn định, weight_decay hỗ trợ regularization để giảm overfitting.
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    # Scheduler giảm learning rate theo chu kỳ cosine trong suốt quá trình train.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_model_path = f"best_{slug}.pth"
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        # Giai đoạn training: bật chế độ train để model cập nhật trọng số.
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1:2d}"):
            images, labels = images.to(device), labels.to(device)

            # Quy trình chuẩn: xóa gradient cũ -> forward -> tính loss -> backward -> cập nhật trọng số.
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_dataset)

        # Validation
        # Giai đoạn validation: không cập nhật trọng số, chỉ đo loss và accuracy.
        model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * images.size(0)
                total += labels.size(0)
                correct += (preds == labels).sum().item()

        acc = correct / total
        epoch_val_loss = val_loss / len(val_dataset)
        # Lưu lịch sử để vẽ biểu đồ sau khi train xong.
        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(acc)

        print(
            f"Epoch {epoch+1:2d} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f} | "
            f"Val Acc: {acc:.4f}"
        )

        # Chỉ lưu model khi validation accuracy tốt hơn các epoch trước.
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_model_path)

        # Cập nhật learning rate cho epoch kế tiếp.
        scheduler.step()

    print(f"✅ {model_name} training completed!")
    print(f"   Best model saved → {best_model_path}")
    print(f"   Best Accuracy: {best_acc:.4f}")
    plot_training_history(model_name, history)

    # Load lại trọng số tốt nhất trước khi tạo confusion matrix và report cuối cùng.
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"   Đang tạo Confusion Matrix và Classification Report cho {model_name}...")
    result = evaluate_model(model, model_name)
    result["best_model_path"] = best_model_path
    result["best_val_acc"] = best_acc

    print(
        f"   Evaluation completed | "
        f"Accuracy: {result['accuracy']:.4f} | "
        f"Precision: {result['precision']:.4f} | "
        f"Recall: {result['recall']:.4f} | "
        f"F1: {result['f1']:.4f}"
    )
    print(f"   Report saved → {result['classification_report']}\n")
    return result


# ===== MAIN: Train tất cả 2 mô hình =====
if __name__ == "__main__":
    # Đây là điểm bắt đầu khi chạy: python train.py
    print("BẮT ĐẦU HUẤN LUYỆN 2 MÔ HÌNH\n")
    plot_dataset_distribution()

    model_results = []
    # Train lần lượt từng kiến trúc trong model_configs.
    for model_name, (model_fn, weights_enum) in model_configs.items():
        result = train_one_model(model_name, model_fn, weights_enum, epochs=15)
        model_results.append(result)

    # Sau khi train xong cả hai model, lưu bảng và biểu đồ so sánh.
    save_model_comparison(model_results)

    print("🎉 HOÀN TẤT! Đã train xong 2 mô hình và tạo đầy đủ báo cáo.")
