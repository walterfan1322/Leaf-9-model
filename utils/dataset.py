from __future__ import annotations

import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15

    def validate(self) -> None:
        total = self.train + self.val + self.test
        if not math.isclose(total, 1.0, rel_tol=1e-6):
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")


@dataclass(frozen=True)
class DataDiscoveryConfig:
    data_root: Path
    use_healthy: bool = True
    accepted_exts: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    seed: int = 42


class ImageDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, int]], transform: Optional[transforms.Compose] = None) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, path


class TorchGaussianNoise:
    def __init__(self, std: float = 0.02, p: float = 0.5):
        self.std = float(std)
        self.p = float(p)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.std
            tensor = tensor + noise
        return tensor


def _is_image(path: Path, exts: Tuple[str, ...]) -> bool:
    return path.is_file() and path.suffix.lower() in exts


def _strip_common_prefix(label: str) -> str:
    return label.strip()


def discover_samples(cfg: DataDiscoveryConfig) -> Dict[str, List[str]]:
    data_root = Path(cfg.data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    class_to_paths: Dict[str, List[str]] = {}

    # 掃描 B.病害 類別
    disease_root = data_root / "B.病害"
    if disease_root.exists():
        for entry in sorted(disease_root.iterdir()):
            if entry.is_dir():
                label = _strip_common_prefix(entry.name)
                imgs: List[str] = [str(p) for p in sorted(entry.glob("**/*")) if _is_image(p, cfg.accepted_exts)]
                if imgs:
                    class_to_paths.setdefault(label, []).extend(imgs)

    # 掃描 C.蟲害 類別
    pest_root = data_root / "C.蟲害"
    if pest_root.exists():
        for entry in sorted(pest_root.iterdir()):
            if entry.is_dir():
                label = _strip_common_prefix(entry.name)
                imgs: List[str] = [str(p) for p in sorted(entry.glob("**/*")) if _is_image(p, cfg.accepted_exts)]
                if imgs:
                    class_to_paths.setdefault(label, []).extend(imgs)
    else:
        raise FileNotFoundError(f"Pest folder not found: {pest_root}")

    # Healthy 可選
    healthy_root = data_root / "A.健康植株"
    if cfg.use_healthy and healthy_root.exists():
        for variety in sorted(healthy_root.iterdir()):
            if variety.is_dir():
                imgs: List[str] = [str(p) for p in sorted(variety.glob("**/*")) if _is_image(p, cfg.accepted_exts)]
                if imgs:
                    class_to_paths.setdefault("Healthy", []).extend(imgs)

    if not class_to_paths:
        raise RuntimeError("No images discovered. Please check dataset structure and extensions.")

    return class_to_paths


def build_label_map(labels: Sequence[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    label_to_index = {l: i for i, l in enumerate(labels)}
    index_to_label = {i: l for l, i in label_to_index.items()}
    return label_to_index, index_to_label


def _group_id_for_path(path: str, data_root: Path) -> str:
    p = Path(path)
    pest_root = data_root / "C.蟲害"
    disease_root = data_root / "B.病害"
    healthy_root = data_root / "A.健康植株"

    rel = None
    try:
        rel = p.relative_to(pest_root)
    except Exception:
        try:
            rel = p.relative_to(disease_root)
        except Exception:
            try:
                rel = p.relative_to(healthy_root)
            except Exception:
                try:
                    rel = p.relative_to(data_root)
                except Exception:
                    rel = None

    parts = rel.parts if rel is not None else p.parts
    group_id = parts[0] if parts else "unknown_group"
    return group_id


def stratified_split(
    class_to_paths: Dict[str, List[str]],
    ratios: SplitRatios,
    seed: int = 42,
    kfold: int = 0,
    data_root: Optional[Path] = None,
    group_split: bool = False,
) -> Dict[str, List[Tuple[str, int]]] | Dict[str, object]:
    """Create stratified train/val/test splits or k-fold splits.

    If kfold > 1, a holdout test split is created using ratios.test, and the remaining
    data forms k-fold train/val splits.

    When group_split=True and data_root is provided, we perform group-aware splitting
    to avoid leaking highly similar images across splits. Group id is derived from
    directory structure (class/first-subdir or variety/first-subdir).
    """
    ratios.validate()

    labels = list(class_to_paths.keys())
    label_to_index, _ = build_label_map(labels)

    all_paths: List[str] = []
    all_labels: List[int] = []
    for l, paths in class_to_paths.items():
        idx = label_to_index[l]
        all_paths.extend(paths)
        all_labels.extend([idx] * len(paths))

    groups: Optional[List[str]] = None
    if group_split and data_root is not None:
        try:
            groups = [_group_id_for_path(p, Path(data_root)) for p in all_paths]
        except Exception:
            groups = None

    # Deterministic ordering
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(all_paths))
    all_paths = [all_paths[i] for i in order]
    all_labels = [all_labels[i] for i in order]
    if groups is not None:
        groups = [groups[i] for i in order]

    def _expand_indices(idxs: Iterable[int]) -> List[Tuple[str, int]]:
        return [(all_paths[i], all_labels[i]) for i in idxs]

    if kfold and kfold > 1:
        test_size = ratios.test
        if groups is not None:
            try:
                # Split groups into trainval/test at group level
                unique_groups = np.array(sorted(set(groups)))
                # Map group -> representative label (use first occurrence)
                group_to_label: Dict[str, int] = {}
                for g in unique_groups:
                    for i, gi in enumerate(groups):
                        if gi == g:
                            group_to_label[g] = all_labels[i]
                            break
                g_labels = np.array([group_to_label[g] for g in unique_groups])

                # Pre-check: ensure each class has at least 2 groups
                counts = np.bincount(g_labels)
                min_groups_per_class = int(counts.min()) if len(counts) > 0 else 0
                if min_groups_per_class < 2:
                    raise ValueError("Insufficient groups per class for stratified group split.")

                g_trainval, g_test = train_test_split(unique_groups, test_size=test_size, random_state=seed, stratify=g_labels)
                test_indices = [i for i, gi in enumerate(groups) if gi in set(g_test)]
                trainval_indices = [i for i, gi in enumerate(groups) if gi in set(g_trainval)]

                # Adjust n_splits if groups are fewer than requested kfold
                n_splits = min(kfold, min_groups_per_class)
                if n_splits < 2:
                    raise ValueError("Insufficient groups for kfold.")

                skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                folds: List[Dict[str, List[Tuple[str, int]]]] = []
                X = np.arange(len(trainval_indices))
                y = np.array([all_labels[i] for i in trainval_indices])
                grp = np.array([groups[i] for i in trainval_indices])
                for tr, va in skf.split(X, y, groups=grp):
                    train_idx = [trainval_indices[i] for i in tr]
                    val_idx = [trainval_indices[i] for i in va]
                    folds.append({"train": _expand_indices(train_idx), "val": _expand_indices(val_idx)})
                test_samples = _expand_indices(test_indices)
                return {"folds": folds, "test": test_samples, "labels": labels}
            except Exception:
                # Fallback to image-level kfold if group-level stratification fails
                pass

        # Image-level kfold fallback
        trainval_paths, test_paths, trainval_labels, test_labels = train_test_split(
            all_paths, all_labels, test_size=test_size, random_state=seed, stratify=all_labels
        )
        counts = np.bincount(np.array(trainval_labels))
        min_samples_per_class = int(counts.min()) if len(counts) > 0 else 0
        n_splits = min(kfold, min_samples_per_class)
        if n_splits < 2:
            # Not enough samples to perform k-fold; return standard splits instead
            val_size = ratios.val / (ratios.train + ratios.val)
            train_paths, val_paths, train_labels, val_labels = train_test_split(
                trainval_paths, trainval_labels, test_size=val_size, random_state=seed, stratify=trainval_labels
            )
            train_samples = list(zip(train_paths, train_labels))
            val_samples = list(zip(val_paths, val_labels))
            test_samples = list(zip(test_paths, test_labels))
            return {"train": train_samples, "val": val_samples, "test": test_samples, "labels": labels}

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds: List[Dict[str, List[Tuple[str, int]]]] = []
        y = np.array(trainval_labels)
        X = np.arange(len(trainval_paths))
        for train_idx, val_idx in skf.split(X, y):
            train_samples = [(trainval_paths[i], trainval_labels[i]) for i in train_idx]
            val_samples = [(trainval_paths[i], trainval_labels[i]) for i in val_idx]
            folds.append({"train": train_samples, "val": val_samples})
        test_samples = list(zip(test_paths, test_labels))
        return {"folds": folds, "test": test_samples, "labels": labels}

    # Standard 70/15/15 (or provided) without kfold
    test_size = ratios.test
    val_size = ratios.val / (ratios.train + ratios.val)

    if groups is not None:
        # Group-aware holdout and validation splits
        unique_groups = np.array(sorted(set(groups)))
        group_to_label: Dict[str, int] = {}
        for g in unique_groups:
            for i, gi in enumerate(groups):
                if gi == g:
                    group_to_label[g] = all_labels[i]
                    break
        g_labels = np.array([group_to_label[g] for g in unique_groups])
        try:
            g_trainval, g_test = train_test_split(unique_groups, test_size=test_size, random_state=seed, stratify=g_labels)
            # Now split trainval into train/val at group level
            # Recompute labels for trainval groups
            g_trainval_labels = np.array([group_to_label[g] for g in g_trainval])
            g_train, g_val = train_test_split(g_trainval, test_size=val_size, random_state=seed, stratify=g_trainval_labels)
            train_indices = [i for i, gi in enumerate(groups) if gi in set(g_train)]
            val_indices = [i for i, gi in enumerate(groups) if gi in set(g_val)]
            test_indices = [i for i, gi in enumerate(groups) if gi in set(g_test)]
            train_samples = _expand_indices(train_indices)
            val_samples = _expand_indices(val_indices)
            test_samples = _expand_indices(test_indices)
            return {"train": train_samples, "val": val_samples, "test": test_samples, "labels": labels}
        except Exception:
            # Fallback to image-level if stratification fails
            pass

    # Fallback to original image-level stratified split
    trainval_paths, test_paths, trainval_labels, test_labels = train_test_split(
        all_paths, all_labels, test_size=test_size, random_state=seed, stratify=all_labels
    )
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        trainval_paths, trainval_labels, test_size=val_size, random_state=seed, stratify=trainval_labels
    )
    train_samples = list(zip(train_paths, train_labels))
    val_samples = list(zip(val_paths, val_labels))
    test_samples = list(zip(test_paths, test_labels))
    return {"train": train_samples, "val": val_samples, "test": test_samples, "labels": labels}


def save_splits_and_labels(
    splits: Dict[str, object],
    label_map_path: Path,
    splits_path: Path,
) -> None:
    labels: List[str] = list(splits.get("labels", [])) if "labels" in splits else []
    if not labels:
        # Try to infer from splits train sample labels
        label_indices = set()
        for key in ("train", "val", "test"):
            if key in splits and isinstance(splits[key], list):
                label_indices.update([lbl for _, lbl in splits[key]])
        max_idx = max(label_indices) if label_indices else -1
        labels = [str(i) for i in range(max_idx + 1)]
    label_to_index, index_to_label = build_label_map(labels)

    # Write label_map
    label_map_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump({"label_to_index": label_to_index, "index_to_label": index_to_label}, f, ensure_ascii=False, indent=2)

    # Prepare splits for json serialization
    def to_serializable_samples(samples: List[Tuple[str, int]]) -> List[Dict[str, object]]:
        return [{"path": p, "label_index": int(lbl), "label_name": index_to_label[int(lbl)]} for p, lbl in samples]

    payload: Dict[str, object] = {"labels": labels}
    if "folds" in splits:
        payload["folds"] = [
            {"train": to_serializable_samples(fold["train"]), "val": to_serializable_samples(fold["val"])}
            for fold in splits["folds"]  # type: ignore[index]
        ]
    if "test" in splits:
        payload["test"] = to_serializable_samples(splits["test"])  # type: ignore[index]
    if "train" in splits:
        payload["train"] = to_serializable_samples(splits["train"])  # type: ignore[index]
    if "val" in splits:
        payload["val"] = to_serializable_samples(splits["val"])  # type: ignore[index]

    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_class_weights(train_samples: Sequence[Tuple[str, int]], num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, lbl in train_samples:
        counts[lbl] += 1
    # Avoid division by zero
    counts = np.maximum(counts, 1)
    total = counts.sum()
    weights = total / (num_classes * counts.astype(np.float32))
    return torch.tensor(weights, dtype=torch.float32)


def build_transforms(img_size: int, is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
            transforms.RandomRotation(degrees=15),
            transforms.GaussianBlur(kernel_size=3),
            transforms.ToTensor(),
            TorchGaussianNoise(std=0.02, p=0.5),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0.0),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def _auto_num_workers(num_workers: Optional[int]) -> int:
    if num_workers is None or num_workers <= 0:
        try:
            cpu = os.cpu_count() or 1
        except Exception:
            cpu = 1
        return max(1, min(8, cpu - 1))
    return num_workers


def create_dataloaders(
    splits: Dict[str, List[Tuple[str, int]]],
    labels: Sequence[str],
    img_size: int,
    batch_size: int,
    num_workers: Optional[int] = None,
) -> Dict[str, DataLoader]:
    num_workers = _auto_num_workers(num_workers)
    dl: Dict[str, DataLoader] = {}

    train_tf = build_transforms(img_size, is_train=True)
    eval_tf = build_transforms(img_size, is_train=False)

    if "train" in splits:
        train_ds = ImageDataset(splits["train"], transform=train_tf)
        dl["train"] = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=True,
        )
    if "val" in splits:
        val_ds = ImageDataset(splits["val"], transform=eval_tf)
        dl["val"] = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    if "test" in splits:
        test_ds = ImageDataset(splits["test"], transform=eval_tf)
        dl["test"] = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)

    return dl


def discover_split_and_prepare(
    data_root: str | Path,
    use_healthy: bool,
    accepted_exts: Sequence[str],
    seed: int,
    ratios: SplitRatios,
    kfold: int,
    img_size: int,
    batch_size: int,
    num_workers: Optional[int],
    save_dir: Path,
    splits_dir: Path,
    focus_label: Optional[str] = None,
) -> Tuple[Dict[str, DataLoader], Dict[str, object]]:
    """High-level helper: discover data, create splits, save metadata, and return loaders and metadata."""
    cfg = DataDiscoveryConfig(data_root=Path(data_root), use_healthy=use_healthy, accepted_exts=tuple(accepted_exts), seed=seed)
    class_to_paths = discover_samples(cfg)

    # One-vs-All: 將非目標類全部合併為 Other
    if focus_label is not None:
        if focus_label not in class_to_paths:
            raise ValueError(f"指定的 focus_label 不在資料集中：{focus_label}")
        target_paths = class_to_paths[focus_label]
        other_paths: List[str] = []
        for lbl, paths in class_to_paths.items():
            if lbl != focus_label:
                other_paths.extend(paths)
        class_to_paths = {"Other": other_paths, focus_label: target_paths}

    splits = stratified_split(class_to_paths, ratios=ratios, seed=seed, kfold=kfold, data_root=Path(data_root), group_split=True)

    labels: List[str] = list(splits.get("labels", [])) if isinstance(splits, dict) else list(class_to_paths.keys())
    label_map_path = Path(splits_dir) / "label_map.json"
    splits_path = Path(splits_dir) / "splits.json"
    save_splits_and_labels(splits, label_map_path=label_map_path, splits_path=splits_path)

    # Build dataloaders for non-kfold or for test; kfold training loaders will be built in train loop
    if "train" in splits:
        loaders = create_dataloaders(splits, labels, img_size=img_size, batch_size=batch_size, num_workers=num_workers)
    else:
        loaders = {}
        if "test" in splits:
            loaders.update(create_dataloaders({"test": splits["test"]}, labels, img_size=img_size, batch_size=batch_size, num_workers=num_workers))
    # Collect metadata to return
    meta = {"labels": labels, "label_map_path": str(label_map_path), "splits_path": str(splits_path)}
    return loaders, meta