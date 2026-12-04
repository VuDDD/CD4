from ai_core.models.model_factory import checkpoint_filename, read_model_metadata, update_model_metadata


def test_metadata_merge_keeps_other_models(tmp_path):
    p = tmp_path / "model_metadata.json"
    update_model_metadata(p, "resnet18", {"model_version": "v1"})
    update_model_metadata(p, "efficientnet_b0", {"model_version": "v2"})
    update_model_metadata(p, "resnet18", {"model_version": "v3"})
    data = read_model_metadata(p)["models"]
    assert data["resnet18"]["model_version"] == "v3" and data["efficientnet_b0"]["model_version"] == "v2"


def test_checkpoint_filename():
    assert checkpoint_filename("resnet18") == "best_resnet18.pth"
