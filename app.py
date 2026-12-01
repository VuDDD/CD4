# ==============================
# IMPORT THƯ VIỆN
# ==============================
# Path giúp xử lý đường dẫn file/thư mục ổn định trên nhiều hệ điều hành.
from pathlib import Path
import os

# NumPy và Pandas dùng để xử lý mảng số, bảng xác suất và bảng so sánh model.
import numpy as np
import pandas as pd

# Streamlit dùng để xây dựng giao diện web cho ứng dụng.
import streamlit as st

# PyTorch dùng để xây dựng, load và chạy suy luận mô hình Deep Learning.
import torch
import torch.nn as nn

# PIL dùng để đọc và chuyển đổi ảnh upload từ người dùng.
from PIL import Image

# HiResCAM/Grad-CAM dùng để giải thích vùng ảnh mà mô hình chú ý khi dự đoán.
from pytorch_grad_cam import HiResCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Torchvision cung cấp transform xử lý ảnh và hai kiến trúc CNN đã dùng.
from torchvision import transforms
from torchvision.models import efficientnet_b0, resnet18


# ===== CONFIG =====
# Cấu hình tiêu đề, icon và layout rộng cho giao diện Streamlit.
st.set_page_config(page_title="Skin AI", page_icon="🧴", layout="wide")

# Các đường dẫn gốc giúp app tìm model, báo cáo và file so sánh dù chạy ở thư mục nào.
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
COMPARISON_PATH = BASE_DIR / "model_comparison.csv"

# Danh sách nhãn đầu ra. Thứ tự này phải khớp với thứ tự class khi train model.
CLASS_NAMES = ["acne", "eczema", "normal", "psoriasis"]

# Cấu hình từng model: slug dùng cho tên file báo cáo, model_paths là các vị trí có thể chứa trọng số .pth.
MODEL_CONFIGS = {
    "ResNet18": {
        "slug": "resnet18",
        "model_paths": [
            BASE_DIR / "best_resnet18.pth",
            MODELS_DIR / "best_resnet18.pth",
        ],
    },
    "EfficientNet-B0": {
        "slug": "efficientnet-b0",
        "model_paths": [
            BASE_DIR / "best_efficientnet-b0.pth",
            MODELS_DIR / "best_efficientnet-b0.pth",
        ],
    },
}

# Transform dùng khi dự đoán: resize ảnh về 224x224, đổi sang tensor và chuẩn hóa theo ImageNet.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# Thông tin diễn giải kết quả cho từng lớp bệnh: tên tiếng Việt, lời khuyên và mức rủi ro.
solutions = {
    "acne": {
        "desc": "Mụn trứng cá",
        "advice": """
Rửa mặt dịu nhẹ 2 lần/ngày.
Dùng Salicylic Acid hoặc Benzoyl Peroxide khi phù hợp.
Tránh nặn mụn và hạn chế sản phẩm gây bít tắc.
""",
        "risk": "Trung bình",
    },
    "eczema": {
        "desc": "Viêm da cơ địa",
        "advice": """
Dưỡng ẩm thường xuyên.
Tránh xà phòng mạnh và tác nhân kích ứng.
Không gãi vùng da tổn thương.
Nên khám bác sĩ nếu đỏ, ngứa hoặc lan rộng.
""",
        "risk": "Cao",
    },
    "psoriasis": {
        "desc": "Vảy nến",
        "advice": """
Dưỡng ẩm da đều đặn.
Tránh stress và tổn thương da.
Không tự dùng thuốc mạnh khi chưa có chỉ định.
Nên khám chuyên khoa da liễu.
""",
        "risk": "Cao",
    },
    "normal": {
        "desc": "Da bình thường",
        "advice": """
Duy trì skincare cơ bản.
Dùng chống nắng.
Theo dõi nếu có dấu hiệu bất thường mới.
""",
        "risk": "Thấp",
    },
}


def build_model(model_name):
    """Khởi tạo đúng kiến trúc model và trả về layer dùng để tạo Grad-CAM."""
    if model_name == "ResNet18":
        # Load kiến trúc ResNet18 không kèm pretrained weights vì app sẽ nạp trọng số đã train từ file .pth.
        model = resnet18(weights=None)
        # Thay fully-connected layer cuối để model dự đoán đúng 4 lớp bệnh da.
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        # Chọn một convolution layer sâu làm target layer để tạo heatmap Grad-CAM.
        target_layer = model.layer3[-1]
    elif model_name == "EfficientNet-B0":
        # Load kiến trúc EfficientNet-B0 và thay classifier cuối cho bài toán 4 lớp.
        model = efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model, target_layer


def first_existing_path(paths):
    """Trả về đường dẫn đầu tiên tồn tại trong danh sách, dùng để tìm model/report linh hoạt."""
    for path in paths:
        if path.exists():
            return path
    return None


@st.cache_resource
def load_models():
    """Load toàn bộ model một lần và cache lại để Streamlit không nạp lại sau mỗi lần rerender."""
    # Ưu tiên MPS trên macOS Apple Silicon, nếu không có thì dùng CPU.
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    loaded = {}

    for model_name, config in MODEL_CONFIGS.items():
        # Tìm file trọng số model trong root project hoặc thư mục models.
        model_path = first_existing_path(config["model_paths"])
        if model_path is None:
            candidates = ", ".join(
                str(path.relative_to(BASE_DIR)) for path in config["model_paths"]
            )
            loaded[model_name] = {
                "model": None,
                "target_layer": None,
                "error": f"Không tìm thấy model ở: {candidates}",
            }
            continue

        # Khởi tạo kiến trúc trước, sau đó nạp trọng số đã học.
        model, target_layer = build_model(model_name)
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model = model.to(device)
        # eval() tắt các hành vi huấn luyện như dropout/batchnorm update, phù hợp cho suy luận.
        model.eval()
        loaded[model_name] = {
            "model": model,
            "target_layer": target_layer,
            "path": model_path,
            "error": None,
        }

    return loaded, device


@st.cache_data
def load_comparison():
    """Đọc bảng so sánh metric giữa các model từ CSV."""
    if not COMPARISON_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(COMPARISON_PATH)


def read_report(model_name):
    """Đọc classification report dạng text của model được chọn."""
    slug = MODEL_CONFIGS[model_name]["slug"]
    report_path = first_existing_path([
        BASE_DIR / f"classification_report_{slug}.txt",
        REPORTS_DIR / f"classification_report_{slug}.txt",
    ])
    if report_path is None:
        return None
    return report_path.read_text(encoding="utf-8")


def image_path(name):
    """Tìm ảnh báo cáo ở root project hoặc trong thư mục reports."""
    return first_existing_path([
        BASE_DIR / name,
        REPORTS_DIR / name,
    ])


def predict(model, image, device):
    """Tiền xử lý ảnh, chạy forward pass và trả về xác suất dự đoán."""
    # unsqueeze(0) thêm batch dimension: từ [C, H, W] thành [1, C, H, W].
    img = transform(image).unsqueeze(0).to(device).float()
    with torch.no_grad():
        # outputs là logits thô từ model; softmax chuyển logits thành xác suất.
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        # Lấy class có xác suất cao nhất và độ tin cậy tương ứng.
        confidence, pred = torch.max(probs, 1)

    return img, probs, pred.item(), confidence.item()


def make_cam(model, target_layer, img_tensor, image, class_idx):
    """Tạo ảnh heatmap HiResCAM để trực quan hóa vùng ảnh ảnh hưởng đến dự đoán."""
    with HiResCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=img_tensor,
            targets=[ClassifierOutputTarget(class_idx)],
        )[0]

    # Ảnh gốc được resize cùng kích thước input để chồng heatmap lên đúng vị trí.
    rgb_img = np.array(image.resize((224, 224))).astype(np.float32) / 255.0
    return show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.7)


def format_percent(value):
    """Đổi số thập phân như 0.8959 thành chuỗi phần trăm 89.59%."""
    return f"{value * 100:.2f}%"


def render_model_status(loaded_models):
    """Hiển thị trạng thái nạp model ở sidebar."""
    for model_name in MODEL_CONFIGS:
        item = loaded_models[model_name]
        if item["error"]:
            st.error(f"{model_name}: {item['error']}")
        else:
            model_path = item["path"].relative_to(BASE_DIR)
            st.success(model_name)
            st.caption(str(model_path))


def render_recommendation(comparison_df):
    """Chọn model triển khai tốt nhất dựa trên F1 macro, sau đó xét thêm accuracy."""
    if comparison_df.empty:
        st.info("Chưa có model_comparison.csv để đưa ra khuyến nghị.")
        return

    df = comparison_df.copy()
    for metric in ["accuracy", "precision", "recall", "f1"]:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    best = df.sort_values(["f1", "accuracy"], ascending=False).iloc[0]
    st.success(
        f"Khuyến nghị triển khai: {best['model']} "
        f"vì có F1 macro {format_percent(best['f1'])} và accuracy {format_percent(best['accuracy'])}."
    )

    if len(df) == 2:
        other = df[df["model"] != best["model"]].iloc[0]
        f1_gap = best["f1"] - other["f1"]
        acc_gap = best["accuracy"] - other["accuracy"]
        st.write(
            f"So với {other['model']}, {best['model']} cao hơn "
            f"{format_percent(f1_gap)} F1 macro và {format_percent(acc_gap)} accuracy."
        )


# Load model và bảng metric ngay khi app khởi động.
loaded_models, device = load_models()
comparison_df = load_comparison()
available_models = [
    name for name, item in loaded_models.items()
    if item["model"] is not None
]

st.title("Skin AI")
st.caption("Nhận diện ảnh da và so sánh ResNet18 với EfficientNet-B0")
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        border: 1px solid rgba(49, 51, 63, 0.16);
        border-radius: 8px;
        padding: 0.7rem 0.9rem;
        background: rgba(250, 250, 250, 0.72);
    }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {
        padding: 0.55rem 0.7rem;
    }
    div[data-testid="stImage"] img {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar chứa các thiết lập điều khiển dự đoán và thông tin model đang có.
with st.sidebar:
    st.subheader("Thiết lập")
    st.write(f"Thiết bị: `{device}`")
    selected_model = st.selectbox("Model tạo Grad-CAM", available_models or list(MODEL_CONFIGS))
    show_all_predictions = st.toggle("So sánh dự đoán 2 model", value=True)
    st.divider()
    render_model_status(loaded_models)

tabs = st.tabs(["Dự đoán", "So sánh mô hình", "Báo cáo chi tiết"])

# ==============================
# TAB 1: DỰ ĐOÁN ẢNH
# ==============================
with tabs[0]:
    uploaded_files = st.file_uploader(
        "Chọn ảnh",
        type=["jpg", "png", "jpeg"],
        accept_multiple_files=True,
    )

    if not available_models:
        st.error("Chưa có model hợp lệ. App sẽ tìm ở root project và thư mục models.")
    elif uploaded_files:
        # App hỗ trợ nhiều ảnh; mỗi ảnh được dự đoán và hiển thị kết quả riêng.
        for idx, uploaded_file in enumerate(uploaded_files, start=1):
            st.subheader(f"Ảnh {idx}: {uploaded_file.name}")
            try:
                image = Image.open(uploaded_file).convert("RGB")
            except Exception as exc:
                st.error(f"Không đọc được ảnh `{uploaded_file.name}`: {exc}")
                st.divider()
                continue

            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Ảnh upload", use_container_width=True)

            prediction_rows = []
            selected_prediction = None

            with st.spinner("Đang phân tích ảnh..."):
                # Chạy dự đoán trên tất cả model để có bảng so sánh kết quả.
                for model_name in available_models:
                    item = loaded_models[model_name]
                    img_tensor, probs, pred_idx, confidence = predict(item["model"], image, device)
                    prediction_rows.append({
                        "Model": model_name,
                        "Dự đoán": solutions[CLASS_NAMES[pred_idx]]["desc"],
                        "Lớp": CLASS_NAMES[pred_idx],
                        "Độ tin cậy": confidence,
                    })
                    if model_name == selected_model:
                        selected_prediction = {
                            "img_tensor": img_tensor,
                            "probs": probs,
                            "pred_idx": pred_idx,
                            "confidence": confidence,
                        }

                # Chỉ model được chọn trong sidebar được dùng để tạo ảnh HiResCAM.
                selected_item = loaded_models[selected_model]
                try:
                    cam_image = make_cam(
                        selected_item["model"],
                        selected_item["target_layer"],
                        selected_prediction["img_tensor"],
                        image,
                        selected_prediction["pred_idx"],
                    )
                    cam_error = None
                except Exception as exc:
                    cam_image = None
                    cam_error = exc

            predicted_class = CLASS_NAMES[selected_prediction["pred_idx"]]
            info = solutions[predicted_class]

            # Khu vực bên phải hiển thị kết quả chính: model, bệnh, độ tin cậy và mức rủi ro.
            with right:
                st.metric("Model Grad-CAM", selected_model)
                st.metric("Dự đoán", info["desc"])
                st.metric("Độ tin cậy", format_percent(selected_prediction["confidence"]))
                if info["risk"] == "Cao":
                    st.error(f"Mức rủi ro: {info['risk']}")
                elif info["risk"] == "Trung bình":
                    st.warning(f"Mức rủi ro: {info['risk']}")
                else:
                    st.success(f"Mức rủi ro: {info['risk']}")

            cam_col, chart_col = st.columns([1, 1])
            with cam_col:
                # Heatmap giúp người xem biết model tập trung vào vùng nào trên ảnh.
                if cam_image is not None:
                    st.image(cam_image, caption=f"HiResCAM - {selected_model}", use_container_width=True)
                else:
                    st.warning(f"Không tạo được HiResCAM cho ảnh này: {cam_error}")

            with chart_col:
                # Biểu đồ xác suất cho thấy model phân bổ niềm tin giữa 4 lớp bệnh.
                prob_df = pd.DataFrame({
                    "Bệnh": CLASS_NAMES,
                    "Xác suất": selected_prediction["probs"].cpu().numpy()[0],
                })
                st.bar_chart(prob_df.set_index("Bệnh"))

            if show_all_predictions:
                # Bảng này dùng để so sánh nhanh ResNet18 và EfficientNet-B0 trên cùng một ảnh.
                compare_predictions = pd.DataFrame(prediction_rows)
                compare_predictions["Độ tin cậy"] = compare_predictions["Độ tin cậy"].map(format_percent)
                st.dataframe(compare_predictions, use_container_width=True, hide_index=True)

            st.info(info["advice"])
            if selected_prediction["confidence"] < 0.6:
                st.warning("Độ tin cậy thấp, nên kiểm tra thêm bằng ảnh rõ hơn hoặc model khác.")
            st.warning("Kết quả AI chỉ hỗ trợ tham khảo và không thay thế chẩn đoán của bác sĩ.")
            st.divider()
    else:
        st.info("Chưa có ảnh được chọn.")

# ==============================
# TAB 2: SO SÁNH MÔ HÌNH
# ==============================
with tabs[1]:
    st.subheader("Tổng quan kết quả")
    if not comparison_df.empty:
        display_df = comparison_df.copy()
        for metric in ["accuracy", "precision", "recall", "f1"]:
            display_df[metric] = pd.to_numeric(display_df[metric], errors="coerce")
            display_df[metric] = display_df[metric].map(format_percent)
        st.dataframe(display_df, use_container_width=True, hide_index=True)
        render_recommendation(comparison_df)
    else:
        st.info("Chưa tìm thấy model_comparison.csv.")

    comparison_img = image_path("model_comparison.png")
    distribution_img = image_path("dataset_distribution.png")
    col1, col2 = st.columns(2)
    with col1:
        if comparison_img:
            st.image(comparison_img, caption="So sánh mô hình", use_container_width=True)
    with col2:
        if distribution_img:
            st.image(distribution_img, caption="Phân bố dataset", use_container_width=True)

    st.subheader("Quá trình huấn luyện")
    train_cols = st.columns(2)
    for col, model_name in zip(train_cols, MODEL_CONFIGS):
        slug = MODEL_CONFIGS[model_name]["slug"]
        plot_path = image_path(f"training_plot_{slug}.png")
        with col:
            st.markdown(f"**{model_name}**")
            if plot_path:
                st.image(plot_path, use_container_width=True)
            else:
                st.info("Chưa có training plot.")

# ==============================
# TAB 3: BÁO CÁO CHI TIẾT
# ==============================
with tabs[2]:
    selected_report_model = st.selectbox("Chọn model để xem báo cáo", list(MODEL_CONFIGS), key="report_model")
    slug = MODEL_CONFIGS[selected_report_model]["slug"]

    cm_col, report_col = st.columns([1, 1])
    with cm_col:
        cm_path = image_path(f"confusion_matrix_{slug}.png")
        st.subheader("Confusion Matrix")
        if cm_path:
            st.image(cm_path, use_container_width=True)
        else:
            st.info("Chưa có confusion matrix.")

    with report_col:
        st.subheader("Classification Report")
        report = read_report(selected_report_model)
        if report:
            st.text(report)
        else:
            st.info("Chưa có classification report.")
