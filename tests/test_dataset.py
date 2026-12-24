"""Unit tests for `RoadDamageDataset`, transforms, and model output shapes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.dataset import RoadDamageDataset, build_transforms, compute_class_weights
from src.models import SmallCNN, build_model, count_parameters


@pytest.fixture()
def synthetic_split_csv(tmp_path: Path) -> Path:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for idx in range(6):
        img_path = img_dir / f"road_{idx}.jpg"
        arr = np.random.randint(0, 255, size=(200, 240, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_path, format="JPEG")
        rows.append({"image_path": str(img_path), "label": 1 if idx < 2 else 0})

    csv_path = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


@pytest.mark.parametrize("image_size", [128, 160])
def test_dataset_shapes_and_labels(synthetic_split_csv: Path, image_size: int) -> None:
    tf = build_transforms(image_size=image_size, is_train=True, aug_strength=0.6)
    ds = RoadDamageDataset(synthetic_split_csv, transform=tf)

    assert len(ds) == 6
    img_tensor, label = ds[0]
    assert isinstance(img_tensor, torch.Tensor)
    assert img_tensor.shape == (3, image_size, image_size)
    assert img_tensor.dtype == torch.float32
    assert label in (0, 1)


def test_eval_transform_is_deterministic(synthetic_split_csv: Path) -> None:
    eval_tf = build_transforms(image_size=128, is_train=False)
    ds = RoadDamageDataset(synthetic_split_csv, transform=eval_tf)
    t1, l1 = ds[0]
    t2, l2 = ds[0]
    assert l1 == l2
    assert torch.allclose(t1, t2)


def test_compute_class_weights_upweights_minority(synthetic_split_csv: Path) -> None:
    # 4 undamaged (0), 2 damaged (1) -> damaged weight should be 2x undamaged weight
    weights = compute_class_weights(synthetic_split_csv)
    assert weights.shape == (2,)
    assert weights[1].item() == pytest.approx(2.0 * weights[0].item())


@pytest.mark.parametrize("image_size", [128, 160])
def test_small_cnn_and_resnet18_return_two_class_logits(image_size: int) -> None:
    batch = torch.randn(4, 3, image_size, image_size)

    small_cnn = SmallCNN(channels=[32, 64, 128, 128], num_classes=2)
    out_small = small_cnn(batch)
    assert out_small.shape == (4, 2)

    resnet = build_model("resnet18", pretrained=False, freeze_early_layers=True)
    out_res = resnet(batch)
    assert out_res.shape == (4, 2)

    res_counts = count_parameters(resnet)
    assert res_counts["trainable_params"] < res_counts["total_params"]
