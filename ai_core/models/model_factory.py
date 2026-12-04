"""Model registry: ResNet18 / EfficientNet-B0, chọn thiết bị, checkpoint, metadata.

torch/torchvision chỉ được import bên trong hàm (lazy import) để các module
cấu hình/API có thể import file này mà không tải thư viện nặng.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = ("resnet18", "efficientnet_b0")
DISPLAY_NAMES = {"resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}
CHECKPOINT_FORMAT_VERSION = 1


class CheckpointCompatibilityError(RuntimeError):
    """Checkpoint không khớp với kiến trúc yêu cầu."""


def checkpoint_filename(model_name: str) -> str:
    return f"best_{model_name}.pth"


# --------------------------------------------------------------------------- #
# Thiết bị
# --------------------------------------------------------------------------- #
def resolve_device(preference: str = "auto"):
    """'auto' -> CUDA > MPS > CPU. Cũng nhận 'cuda', 'mps', 'cpu', 'cuda:0'.
    Nếu yêu cầu thiết bị không khả dụng sẽ báo lỗi rõ ràng thay vì âm thầm chuyển sang CPU."""
    import torch

    pref = preference.lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Yêu cầu CUDA nhưng torch.cuda.is_available() == False "
                           "(kiểm tra driver NVIDIA và bản PyTorch có hỗ trợ CUDA).")
    if pref == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("Yêu cầu MPS nhưng không khả dụng trên máy này.")
    return torch.device(pref)


def describe_device(device) -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {"type": device.type}
    if device.type == "cuda":
        info["name"] = torch.cuda.get_device_name(device)
        info["cuda_version"] = torch.version.cuda
    return info


# --------------------------------------------------------------------------- #
# Xây dựng mô hình
# --------------------------------------------------------------------------- #
def build_model(
    model_name: str,
    num_classes: int = 4,
    pretrained: bool = True,
    trainable: str = "all",
):
    """Tạo mô hình với lớp phân loại cuối thay bằng `num_classes` lớp.

    pretrained: dùng trọng số ImageNet. Nếu không tải được (ví dụ offline lần đầu) sẽ ném lỗi
        thay vì âm thầm huấn luyện từ trọng số ngẫu nhiên.
    trainable: "all" huấn luyện toàn bộ; "head" chỉ huấn luyện lớp phân loại cuối (đóng băng backbone).
    """
    import torch.nn as nn
    from torchvision import models as tvm

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Mô hình không hỗ trợ: {model_name}. Hỗ trợ: {SUPPORTED_MODELS}")
    if trainable not in {"all", "head"}:
        raise ValueError("trainable phải là 'all' hoặc 'head'")

    try:
        if model_name == "resnet18":
            weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            model = tvm.resnet18(weights=weights)
        else:
            weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            model = tvm.efficientnet_b0(weights=weights)
    except Exception as exc:  # noqa: BLE001
        if pretrained:
            raise RuntimeError(
                f"Không tải được trọng số pretrained cho {model_name}: {exc}. "
                "Kiểm tra kết nối mạng/cache torch hub, hoặc đặt pretrained=False (và ghi rõ trong báo cáo)."
            ) from exc
        raise

    if model_name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_prefix = "fc."
    else:
        in_f = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_f, num_classes)  # giữ Dropout ở classifier[0]
        head_prefix = "classifier."

    if trainable == "head":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(head_prefix)

    model.cd4_pretrained = bool(pretrained)  # thuộc tính phụ để ghi vào metadata
    return model


def count_parameters(model) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


# --------------------------------------------------------------------------- #
# Checkpoint
# --------------------------------------------------------------------------- #
def check_state_dict_compatibility(model, state_dict: Dict[str, Any]) -> None:
    """Ném CheckpointCompatibilityError mô tả chi tiết nếu key/shape không khớp."""
    own = model.state_dict()
    missing = sorted(set(own) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(own))
    mismatched = [
        f"{k}: checkpoint {tuple(state_dict[k].shape)} != model {tuple(own[k].shape)}"
        for k in own if k in state_dict and tuple(state_dict[k].shape) != tuple(own[k].shape)
    ]
    if missing or unexpected or mismatched:
        raise CheckpointCompatibilityError(
            f"Checkpoint không tương thích. Thiếu {len(missing)} key (vd {missing[:3]}), "
            f"thừa {len(unexpected)} key (vd {unexpected[:3]}), sai shape {len(mismatched)} (vd {mismatched[:3]})."
        )


def save_checkpoint(path: str | Path, model, model_name: str, class_names, image_size: int,
                    metadata: Optional[Dict[str, Any]] = None) -> Path:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_name": model_name,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "image_size": image_size,
        "metadata": metadata or {},
        # lưu bản CPU để checkpoint load được trên máy không có GPU
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)
    return path


def _torch_load(path: Path, device):
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch cũ chưa có tham số weights_only
        return torch.load(path, map_location=device)


def load_checkpoint(path: str | Path, device="auto", model_name: Optional[str] = None,
                    num_classes: int = 4) -> Tuple[Any, Dict[str, Any]]:
    """Load checkpoint -> (model ở chế độ eval, thông tin checkpoint).

    Hỗ trợ định dạng CD4 mới ({'model_state_dict', 'model_name', ...}) và state_dict thuần (legacy);
    với legacy phải truyền `model_name`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint: {path}")
    dev = resolve_device(device) if isinstance(device, str) else device
    ckpt = _torch_load(path, dev)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        name = ckpt.get("model_name", model_name)
        state = ckpt["model_state_dict"]
        info = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    elif isinstance(ckpt, dict):
        name, state, info = model_name, ckpt, {"legacy_state_dict": True}
    else:
        raise CheckpointCompatibilityError(f"Định dạng checkpoint không nhận dạng được: {type(ckpt)}")
    if name is None:
        raise CheckpointCompatibilityError("Checkpoint không có model_name; hãy truyền tham số model_name.")
    if model_name is not None and name != model_name:
        raise CheckpointCompatibilityError(f"Checkpoint là '{name}' nhưng yêu cầu '{model_name}'.")

    nc = int(info.get("num_classes", num_classes))
    model = build_model(name, num_classes=nc, pretrained=False)
    check_state_dict_compatibility(model, state)
    model.load_state_dict(state, strict=True)
    model.to(dev).eval()
    info["model_name"] = name
    return model, info


# --------------------------------------------------------------------------- #
# Metadata (torch-free)
# --------------------------------------------------------------------------- #
def environment_info() -> Dict[str, Any]:
    """Phiên bản thư viện phục vụ tái lập (Reproducibility)."""
    info: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("torch", "torchvision", "sklearn", "numpy", "pandas", "PIL"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            info[mod] = None
    return info


def new_model_version() -> str:
    return datetime.now().strftime("v%Y%m%d-%H%M%S")


def update_model_metadata(path: str | Path, model_name: str, entry: Dict[str, Any]) -> None:
    """Ghi/gộp metadata của một mô hình vào model_metadata.json (không ghi đè mô hình khác)."""
    path = Path(path)
    data: Dict[str, Any] = {"models": {}}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("models", {})
    data["models"][model_name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_model_metadata(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không thấy {path}")
    return json.loads(path.read_text(encoding="utf-8"))
