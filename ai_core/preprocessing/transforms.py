"""Tiền xử lý ảnh. torchvision chỉ được import khi gọi hàm (lazy import)."""
from __future__ import annotations

from typing import Dict

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(image_size: int = 224, use_blur: bool = True):
    """Augmentation huấn luyện. Biến đổi nhẹ để không làm sai lệch dấu hiệu bệnh
    (màu đỏ/ban đỏ là đặc trưng quan trọng nên ColorJitter/hue được giữ ở mức thấp)."""
    from torchvision import transforms as T

    ops = [
        T.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.75, 1.3333)),  # đã bao gồm resize
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
    ]
    if use_blur:
        ops.append(T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.1))
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def build_eval_transform(image_size: int = 224):
    """Validation/Test/Inference: tất định, không augmentation."""
    from torchvision import transforms as T

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def preprocessing_config(image_size: int = 224) -> Dict[str, object]:
    """Cấu hình tiền xử lý để lưu vào metadata, để inference dùng đúng pipeline."""
    return {"image_size": image_size, "resize": [image_size, image_size], "color_mode": "RGB",
            "normalize_mean": list(IMAGENET_MEAN), "normalize_std": list(IMAGENET_STD)}
