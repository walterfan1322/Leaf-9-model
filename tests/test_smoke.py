from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image

from utils.dataset import ImageDataset, build_transforms


def test_transforms_and_dataloader_smoke():
    # Create temporary images
    tmp_dir = Path("tests/tmp_images")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(4):
        p = tmp_dir / f"img_{i}.png"
        img = Image.new("RGB", (512, 512), color=(i * 40 % 255, 100, 150))
        img.save(p)
        paths.append(str(p))

    # Build dataset
    samples = [(paths[i], i % 2) for i in range(len(paths))]
    tf = build_transforms(img_size=448, is_train=True)
    ds = ImageDataset(samples, transform=tf)

    x, y, p0 = ds[0]
    assert isinstance(x, torch.Tensor)
    assert x.shape[1] == 448 and x.shape[2] == 448
    assert isinstance(y, int)
    assert isinstance(p0, str)

    # Cleanup
    for p in paths:
        os.remove(p)
    tmp_dir.rmdir()