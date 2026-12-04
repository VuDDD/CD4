"""Test cần PyTorch/torchvision; tự động bỏ qua nếu chưa cài."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from ai_core.models.model_factory import (  # noqa: E402
    CheckpointCompatibilityError, build_model, count_parameters, load_checkpoint, resolve_device, save_checkpoint,
)



@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_forward_shape_and_head(name):
    model = build_model(name, num_classes=4, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 224)).shape == (2, 4)


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_head_only_freezes_backbone(name):
    model = build_model(name, 4, pretrained=False, trainable="head")
    c = count_parameters(model)
    assert 0 < c["trainable"] < c["total"] * 0.1


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model("vgg16", pretrained=False)


@pytest.mark.parametrize("name", ["resnet18", "efficientnet_b0"])
def test_checkpoint_roundtrip(tmp_path, name):
    model = build_model(name, 4, pretrained=False).eval()
    path = save_checkpoint(tmp_path / "m.pth", model, name, ("acne", "eczema", "normal", "psoriasis"), 224,
                           {"model_version": "vtest"})
    loaded, info = load_checkpoint(path, device="cpu")
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert info["model_name"] == name and info["metadata"]["model_version"] == "vtest"


def test_incompatible_checkpoint_is_rejected(tmp_path):
    model = build_model("resnet18", 4, pretrained=False)
    path = save_checkpoint(tmp_path / "m.pth", model, "resnet18", ("a", "b", "c", "d"), 224)
    with pytest.raises(CheckpointCompatibilityError):
        load_checkpoint(path, device="cpu", model_name="efficientnet_b0")
    other = build_model("resnet18", 3, pretrained=False)  # sai số lớp
    bad = save_checkpoint(tmp_path / "bad.pth", other, "resnet18", ("a", "b", "c", "d"), 224)
    with pytest.raises(CheckpointCompatibilityError):
        load_checkpoint(bad, device="cpu")


def test_resolve_device_cpu_and_auto():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cuda", "mps", "cpu"}
