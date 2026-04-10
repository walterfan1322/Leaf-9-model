from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.preprocessing import label_binarize
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from utils.dataset import (
    SplitRatios,
    compute_class_weights,
    discover_split_and_prepare,
    create_dataloaders,
)
from utils.metrics import compute_basic_metrics, compute_confusion_matrix, compute_per_class_report
from utils.visuals import plot_confusion_matrix, plot_learning_curves, plot_roc_pr
from utils.gradcam import compute_gradcam, overlay_heatmap_on_image, make_cam_grid
from models.backbones import build_classifier


@dataclass
class TrainConfig:
    data_root: str
    use_healthy: bool
    backbone: str
    img_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_epochs: int
    loss: str  # 'focal' or 'ce'
    label_smoothing: float
    mixup: float
    cutmix: float
    num_workers: Optional[int]
    save_dir: str
    figures_dir: str
    splits_dir: str
    kfold: int
    accepted_exts: List[str]
    amp: bool
    grad_clip_norm: float
    min_lr: float
    seed: int
    focus_label: Optional[str]
    # Early stopping
    early_stop_patience: int
    early_stop_min_delta: float
    accepted_exts: List[str]
    amp: bool
    grad_clip_norm: float
    min_lr: float
    seed: int
    focus_label: Optional[str]


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None, reduction: str = "mean") -> None:
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # input: [B, C], target: [B] (class indices)
        logp = F.log_softmax(input, dim=1)
        p = logp.exp()
        loss = F.nll_loss(((1 - p) ** self.gamma) * logp, target, weight=self.weight, reduction="none")
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args_and_config() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train Citrus Disease Image Classifier")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--use-healthy", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--backbone", type=str, default="efficientnet_v2_s", choices=["efficientnet_v2_s", "resnet50"])
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--loss", type=str, default="focal", choices=["focal", "ce"])
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.2)
    parser.add_argument("--cutmix", type=float, default=0.2)
    parser.add_argument("--num-workers", type=str, default="auto")
    parser.add_argument("--save-dir", type=str, default="outputs")
    parser.add_argument("--figures-dir", type=str, default="outputs/figures")
    parser.add_argument("--splits-dir", type=str, default="data")
    parser.add_argument("--kfold", type=int, default=0)
    parser.add_argument("--accepted-exts", type=str, nargs="*", default=[".jpg", ".jpeg", ".png", ".bmp", ".webp"])
    parser.add_argument("--amp", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--focus-label", type=str, default=None)
    # Early stopping args
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    args = parser.parse_args()

    # Load defaults from YAML if present, but let CLI override
    cfg_yaml = {}
    if args.config and Path(args.config).exists():
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_yaml = yaml.safe_load(f) or {}

    def get(key, default):
        return cfg_yaml.get(key, default)

    num_workers = None if args.num_workers == "auto" else int(args.num_workers)

    focus_label = args.focus_label or get("focus_label", None)

    base_save_dir = args.save_dir or get("save_dir", "outputs")
    base_figures_dir = args.figures_dir or get("figures_dir", "outputs/figures")
    base_splits_dir = args.splits_dir or get("splits_dir", "data")

    if focus_label:
        save_dir = os.path.join(base_save_dir, "ova", focus_label)
        figures_dir = os.path.join(base_figures_dir, "ova", focus_label)
        splits_dir = os.path.join(base_splits_dir, "ova", focus_label)
    else:
        save_dir = base_save_dir
        figures_dir = base_figures_dir
        splits_dir = base_splits_dir

    cfg = TrainConfig(
        data_root=args.data_root,
        use_healthy=args.use_healthy if args.use_healthy is not None else bool(get("use_healthy", True)),
        backbone=args.backbone or get("backbone", "efficientnet_v2_s"),
        img_size=args.img_size or int(get("img_size", 448)),
        batch_size=args.batch_size or int(get("batch_size", 32)),
        epochs=args.epochs or int(get("epochs", 50)),
        learning_rate=args.learning_rate or float(get("learning_rate", 3e-4)),
        weight_decay=args.weight_decay or float(get("weight_decay", 0.05)),
        warmup_epochs=args.warmup_epochs or int(get("warmup_epochs", 5)),
        loss=args.loss or get("loss", "focal"),
        label_smoothing=args.label_smoothing or float(get("label_smoothing", 0.1)),
        mixup=args.mixup or float(get("mixup", 0.0)),
        cutmix=args.cutmix or float(get("cutmix", 0.0)),
        num_workers=num_workers,
        save_dir=save_dir,
        figures_dir=figures_dir,
        splits_dir=splits_dir,
        kfold=args.kfold or int(get("kfold", 0)),
        accepted_exts=args.accepted_exts or get("accepted_exts", [".jpg", ".jpeg", ".png", ".bmp", ".webp"]),
        amp=args.amp if args.amp is not None else bool(get("amp", True)),
        grad_clip_norm=args.grad_clip_norm or float(get("grad_clip_norm", 1.0)),
        min_lr=args.min_lr or float(get("scheduler", {}).get("min_lr", 1e-6)),
        seed=args.seed or int(get("seed", 42)),
        focus_label=focus_label,
        early_stop_patience=args.early_stop_patience or int(get("early_stop_patience", 8)),
        early_stop_min_delta=args.early_stop_min_delta or float(get("early_stop_min_delta", 0.001)),
    )
    return cfg


def maybe_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float,
    cutmix_alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, str]:
    """Apply mixup or cutmix with given probabilities (alpha acts as probability and Beta parameter)."""
    if mixup_alpha > 0 and random.random() < mixup_alpha:
        lam = np.random.beta(mixup_alpha, mixup_alpha)
        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam, "mixup"
    if cutmix_alpha > 0 and random.random() < cutmix_alpha:
        lam = np.random.beta(cutmix_alpha, cutmix_alpha)
        batch_size, _, h, w = x.size()
        index = torch.randperm(batch_size, device=x.device)
        cx = int(w * random.random())
        cy = int(h * random.random())
        bw = int(w * math.sqrt(1 - lam))
        bh = int(h * math.sqrt(1 - lam))
        x1 = max(cx - bw // 2, 0)
        y1 = max(cy - bh // 2, 0)
        x2 = min(cx + bw // 2, w)
        y2 = min(cy + bh // 2, h)
        mixed_x = x.clone()
        mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
        lam = 1 - ((x2 - x1) * (y2 - y1) / (w * h))
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam, "cutmix"
    return x, y, y, 1.0, "none"


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    criterion: nn.Module,
    cfg: TrainConfig,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_seen = 0
    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        images, y_a, y_b, lam, mode = maybe_mixup_cutmix(images, labels, cfg.mixup, cfg.cutmix)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', enabled=cfg.amp):
            logits = model(images)
            if mode == "none":
                loss = criterion(logits, labels)
            else:
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
        if scaler is not None and cfg.amp:
            scaler.scale(loss).backward()
            if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip_norm and cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_seen += images.size(0)

    avg_loss = total_loss / max(1, total_seen)
    acc = total_correct / max(1, total_seen)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[int], List[int], List[List[float]]]:
    model.eval()
    all_true: List[int] = []
    all_pred: List[int] = []
    all_probs: List[List[float]] = []
    for images, labels, _paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=False):
            logits = model(images)
            probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())
    return all_true, all_pred, all_probs


def save_checkpoint(model: nn.Module, path: str, meta: Dict[str, object]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def main() -> None:
    cfg = parse_args_and_config()
    set_seeds(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ratios = SplitRatios(0.7, 0.15, 0.15)

    loaders, meta = discover_split_and_prepare(
        data_root=cfg.data_root,
        use_healthy=cfg.use_healthy,
        accepted_exts=cfg.accepted_exts,
        seed=cfg.seed,
        ratios=ratios,
        kfold=cfg.kfold,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        save_dir=Path(cfg.save_dir),
        splits_dir=Path(cfg.splits_dir),
        focus_label=cfg.focus_label,
    )

    labels_path = Path(meta["label_map_path"])  # type: ignore[index]
    with open(labels_path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    label_to_index = lm["label_to_index"]
    index_to_label = {int(k): v for k, v in lm["index_to_label"].items()}
    num_classes = len(label_to_index)

    model = build_classifier(cfg.backbone, num_classes=num_classes, pretrained=True)
    model.to(device)

    # Criterion
    class_weights = None
    if "train" in loaders:
        class_weights = compute_class_weights(loaders["train"].dataset.samples, num_classes)  # type: ignore[attr-defined]
        print(f"Class weights: {class_weights.tolist()}")
    if cfg.loss == "focal":
        criterion = FocalLoss(gamma=2.0, weight=class_weights.to(device) if class_weights is not None else None)
    else:
        criterion = nn.CrossEntropyLoss(
            weight=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=cfg.label_smoothing,
        )

    # --- K-Fold training path ---
    if "train" not in loaders and cfg.kfold and cfg.kfold > 1:
        # Load splits.json that contains folds and test split
        splits_path = Path(meta["splits_path"])  # type: ignore[index]
        with open(splits_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        folds = sp.get("folds", [])
        test_serial = sp.get("test", [])

        def _parse_samples(serial):
            return [(d["path"], int(d["label_index"])) for d in serial]

        labels_seq = [index_to_label[i] for i in range(num_classes)]
        # Build test loader (shared across folds)
        test_loader = loaders.get("test")
        if test_loader is None and test_serial:
            test_loader = create_dataloaders({"test": _parse_samples(test_serial)}, labels_seq, img_size=cfg.img_size, batch_size=cfg.batch_size, num_workers=cfg.num_workers)["test"]

        cv_metrics: List[Dict[str, object]] = []

        for fi, fold in enumerate(folds, start=1):
            fold_train = _parse_samples(fold["train"])  # type: ignore[index]
            fold_val = _parse_samples(fold["val"])      # type: ignore[index]

            # Prepare loaders for this fold
            fold_loaders = create_dataloaders({"train": fold_train, "val": fold_val}, labels_seq, img_size=cfg.img_size, batch_size=cfg.batch_size, num_workers=cfg.num_workers)

            # Fresh model per fold
            model = build_classifier(cfg.backbone, num_classes=num_classes, pretrained=True)
            model.to(device)

            # Criterion per fold with fold-specific class weights
            class_weights = compute_class_weights(fold_loaders["train"].dataset.samples, num_classes)  # type: ignore[attr-defined]
            if cfg.loss == "focal":
                criterion = FocalLoss(gamma=2.0, weight=class_weights.to(device) if class_weights is not None else None)
            else:
                criterion = nn.CrossEntropyLoss(
                    weight=class_weights.to(device) if class_weights is not None else None,
                    label_smoothing=cfg.label_smoothing,
                )

            optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=max(1, cfg.warmup_epochs))
            cosine = CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs - cfg.warmup_epochs), eta_min=cfg.min_lr)
            scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_epochs])
            scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp)

            history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_macro_f1": []}
            best_f1 = -1.0
            epochs_no_improve = 0

            # Per-fold output dirs
            fold_save_dir = os.path.join(cfg.save_dir, f"fold_{fi}")
            fold_figures_dir = os.path.join(cfg.figures_dir, f"fold_{fi}")
            Path(fold_save_dir).mkdir(parents=True, exist_ok=True)
            Path(fold_figures_dir).mkdir(parents=True, exist_ok=True)

            for epoch in range(cfg.epochs):
                train_loss, train_acc = train_one_epoch(model, fold_loaders["train"], device, optimizer, scaler, criterion, cfg)
                scheduler.step()

                y_true, y_pred, _probs = evaluate(model, fold_loaders["val"], device)
                metrics = compute_basic_metrics(y_true, y_pred)
                macro_f1 = metrics["macro_f1"]
                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)
                history["val_macro_f1"].append(macro_f1)

                print(f"[Fold {fi}] Epoch {epoch+1}/{cfg.epochs} - loss {train_loss:.4f} acc {train_acc:.4f} val_macro_f1 {macro_f1:.4f}")

                # Save best with min_delta
                if macro_f1 > best_f1 + cfg.early_stop_min_delta:
                    best_f1 = macro_f1
                    epochs_no_improve = 0
                    save_checkpoint(model, os.path.join(fold_save_dir, "best.ckpt"), meta={"epoch": epoch + 1, "macro_f1": macro_f1, "labels": list(label_to_index.keys())})
                else:
                    epochs_no_improve += 1

                save_checkpoint(model, os.path.join(fold_save_dir, "last.ckpt"), meta={"epoch": epoch + 1, "macro_f1": macro_f1, "labels": list(label_to_index.keys())})

                # Early stopping check
                if cfg.early_stop_patience > 0 and epochs_no_improve >= cfg.early_stop_patience:
                    print(f"[Fold {fi}] Early stopping after {epochs_no_improve} epochs without improvement. Best val_macro_f1={best_f1:.4f}")
                    break

            # Plot learning curves per fold
            plot_learning_curves(history, save_path=os.path.join(fold_figures_dir, "learning_curves.png"))

            # Final evaluation on shared test
            if test_loader is not None:
                y_true, y_pred, y_probs = evaluate(model, test_loader, device)
                metrics = compute_basic_metrics(y_true, y_pred)
                per_class = compute_per_class_report(y_true, y_pred, target_names=[index_to_label[i] for i in range(num_classes)])
                cm = compute_confusion_matrix(y_true, y_pred, normalize=True)
                print(f"[Fold {fi}] Test metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))

                # Save figures
                plot_confusion_matrix(cm, labels=[index_to_label[i] for i in range(num_classes)], save_path=os.path.join(fold_figures_dir, "confusion_matrix.png"))

                # ROC & PR + macro AUCs
                from sklearn.metrics import roc_auc_score, average_precision_score
                y_true_onehot = label_binarize(y_true, classes=list(range(num_classes)))
                y_prob_arr = np.array(y_probs)
                plot_roc_pr(y_true_onehot, y_prob_arr, labels=[index_to_label[i] for i in range(num_classes)], save_dir=fold_figures_dir)

                try:
                    metrics["roc_auc_macro"] = roc_auc_score(y_true_onehot, y_prob_arr, average="macro", multi_class="ovr")
                    metrics["pr_auc_macro"] = float(np.mean([average_precision_score(y_true_onehot[:, i], y_prob_arr[:, i]) for i in range(num_classes)]))
                except Exception:
                    metrics["roc_auc_macro"] = None
                    metrics["pr_auc_macro"] = None

                # Save test metrics JSON
                with open(os.path.join(fold_save_dir, "metrics.json"), "w", encoding="utf-8") as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2)
                with open(os.path.join(fold_save_dir, "per_class.json"), "w", encoding="utf-8") as f:
                    json.dump(per_class, f, ensure_ascii=False, indent=2)

                # Save test predictions CSV
                csv_path = os.path.join(fold_save_dir, "test_predictions.csv")
                test_ds = test_loader.dataset  # type: ignore[attr-defined]
                rows = []
                for i in range(len(y_true)):
                    probs = y_prob_arr[i]
                    top5_idx = np.argsort(probs)[::-1][:5]
                    rows.append({
                        "filename": Path(test_ds.samples[i][0]).name,  # type: ignore[attr-defined]
                        "true_label": index_to_label[y_true[i]],
                        "pred_label": index_to_label[y_pred[i]],
                        "top5": {index_to_label[j]: float(probs[j]) for j in top5_idx},
                    })
                import pandas as pd
                pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

                # Grad-CAM overlays (optional, same as single run)
                imgs_correct: List[torch.Tensor] = []
                imgs_incorrect: List[torch.Tensor] = []
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

                collected = 0
                model.eval()
                for images, labels, _paths in test_loader:
                    with torch.no_grad():
                        logits = model(images.to(device))
                        preds = logits.argmax(dim=1).cpu()
                    inv = images.clone()
                    inv = inv * std + mean
                    inv = inv.clamp(0, 1)
                    for k in range(inv.size(0)):
                        if preds[k].item() == labels[k].item() and len(imgs_correct) < 8:
                            imgs_correct.append(inv[k].unsqueeze(0))
                        elif preds[k].item() != labels[k].item() and len(imgs_incorrect) < 8:
                            imgs_incorrect.append(inv[k].unsqueeze(0))
                        collected += 1
                        if len(imgs_correct) >= 8 and len(imgs_incorrect) >= 8:
                            break
                    if len(imgs_correct) >= 8 and len(imgs_incorrect) >= 8:
                        break

                def _make_cam_grid_and_save(img_list: List[torch.Tensor], title: str) -> None:
                    if not img_list:
                        return
                    batch = torch.cat(img_list, dim=0)
                    with torch.no_grad():
                        logits = model(batch.to(device))
                        preds = logits.argmax(dim=1).cpu()
                    cams = compute_gradcam(model, batch.to(device), target_index=int(preds[0].item()))
                    overlay = overlay_heatmap_on_image(batch.cpu(), cams.detach().cpu(), alpha=0.5)
                    grid = make_cam_grid(overlay, nrow=4)
                    import torchvision.transforms.functional as TF
                    pil = TF.to_pil_image(grid)
                    out_path = os.path.join(fold_figures_dir, f"gradcam_{title}.png")
                    pil.save(out_path)
                    print(f"[Fold {fi}] Saved Grad-CAM grid: {out_path}")

                _make_cam_grid_and_save(imgs_correct, "correct")
                _make_cam_grid_and_save(imgs_incorrect, "incorrect")

                # Collect key metrics for CV summary
                cv_metrics.append({"fold": fi, **metrics})

        # Write CV summary at root save_dir
        if cv_metrics:
            # Aggregate basic metrics
            def _agg(key: str):
                vals = [m[key] for m in cv_metrics if m.get(key) is not None]
                return {"mean": float(np.mean(vals)) if vals else None, "std": float(np.std(vals)) if vals else None}
            summary = {
                "fold_count": len(cv_metrics),
                "accuracy": _agg("accuracy"),
                "macro_f1": _agg("macro_f1"),
                "roc_auc_macro": _agg("roc_auc_macro"),
                "pr_auc_macro": _agg("pr_auc_macro"),
                "per_fold": cv_metrics,
            }
            with open(os.path.join(cfg.save_dir, "metrics_cv_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print("Cross-validation summary:", json.dumps(summary, ensure_ascii=False, indent=2))

        return

    # Plots: learning curves
    os.makedirs(cfg.figures_dir, exist_ok=True)
    plot_learning_curves(history, save_path=os.path.join(cfg.figures_dir, "learning_curves.png"))

    # Final evaluation on test
    if "test" in loaders:
        y_true, y_pred, y_probs = evaluate(model, loaders["test"], device)
        metrics = compute_basic_metrics(y_true, y_pred)
        per_class = compute_per_class_report(y_true, y_pred, target_names=[index_to_label[i] for i in range(num_classes)])
        cm = compute_confusion_matrix(y_true, y_pred, normalize=True)
        print("Test metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))
        print("Per-class report:", json.dumps(per_class, ensure_ascii=False, indent=2))

        # Save figures
        os.makedirs(cfg.figures_dir, exist_ok=True)
        plot_confusion_matrix(cm, labels=[index_to_label[i] for i in range(num_classes)], save_path=os.path.join(cfg.figures_dir, "confusion_matrix.png"))

        # ROC & PR + macro AUCs
        from sklearn.metrics import roc_auc_score, average_precision_score
        y_true_onehot = label_binarize(y_true, classes=list(range(num_classes)))
        y_prob_arr = np.array(y_probs)
        plot_roc_pr(y_true_onehot, y_prob_arr, labels=[index_to_label[i] for i in range(num_classes)], save_dir=cfg.figures_dir)

        # Compute macro ROC-AUC and PR-AUC
        try:
            metrics["roc_auc_macro"] = roc_auc_score(y_true_onehot, y_prob_arr, average="macro", multi_class="ovr")
            metrics["pr_auc_macro"] = float(np.mean([average_precision_score(y_true_onehot[:, i], y_prob_arr[:, i]) for i in range(num_classes)]))
        except Exception:
            metrics["roc_auc_macro"] = None
            metrics["pr_auc_macro"] = None

        # Save test metrics JSON
        Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(cfg.save_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        with open(os.path.join(cfg.save_dir, "per_class.json"), "w", encoding="utf-8") as f:
            json.dump(per_class, f, ensure_ascii=False, indent=2)

        # Save test predictions CSV with top-5 probs
        csv_path = os.path.join(cfg.save_dir, "test_predictions.csv")
        Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        # Need paths for test; pull from dataset
        test_ds = loaders["test"].dataset  # type: ignore[index]
        rows = []
        for i in range(len(y_true)):
            probs = y_prob_arr[i]
            top5_idx = np.argsort(probs)[::-1][:5]
            rows.append({
                "filename": Path(test_ds.samples[i][0]).name,  # type: ignore[attr-defined]
                "true_label": index_to_label[y_true[i]],
                "pred_label": index_to_label[y_pred[i]],
                "top5": {index_to_label[j]: float(probs[j]) for j in top5_idx},
            })
        import pandas as pd
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"Saved test predictions to {csv_path}")

        # Grad-CAM overlays: sample up to 16 (8 correct, 8 incorrect if available)
        imgs_correct: List[torch.Tensor] = []
        imgs_incorrect: List[torch.Tensor] = []
        # For overlays, we need unnormalized images in [0,1]. We'll reconstruct from normalized by inverse of ImageNet stats.
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        # Iterate again on test loader to collect tensors corresponding to y_true/y_pred order
        collected = 0
        model.eval()
        for images, labels, _paths in loaders["test"]:  # type: ignore[index]
            with torch.no_grad():
                logits = model(images.to(device))
                preds = logits.argmax(dim=1).cpu()
            # inverse normalize
            inv = images.clone()
            inv = inv * std + mean
            inv = inv.clamp(0, 1)
            for k in range(inv.size(0)):
                if preds[k].item() == labels[k].item() and len(imgs_correct) < 8:
                    imgs_correct.append(inv[k].unsqueeze(0))
                elif preds[k].item() != labels[k].item() and len(imgs_incorrect) < 8:
                    imgs_incorrect.append(inv[k].unsqueeze(0))
                collected += 1
                if len(imgs_correct) >= 8 and len(imgs_incorrect) >= 8:
                    break
            if len(imgs_correct) >= 8 and len(imgs_incorrect) >= 8:
                break

        def make_cam_grid_and_save(img_list: List[torch.Tensor], title: str) -> None:
            if not img_list:
                return
            batch = torch.cat(img_list, dim=0)
            # Compute CAM for predicted class
            with torch.no_grad():
                logits = model(batch.to(device))
                preds = logits.argmax(dim=1).cpu()
            cams = compute_gradcam(model, batch.to(device), target_index=int(preds[0].item()))  # use first target per batch; approximation
            overlay = overlay_heatmap_on_image(batch.cpu(), cams.detach().cpu(), alpha=0.5)
            grid = make_cam_grid(overlay, nrow=4)
            import torchvision.transforms.functional as TF
            pil = TF.to_pil_image(grid)
            out_path = os.path.join(cfg.figures_dir, f"gradcam_{title}.png")
            pil.save(out_path)
            print(f"Saved Grad-CAM grid: {out_path}")

        make_cam_grid_and_save(imgs_correct, "correct")
        make_cam_grid_and_save(imgs_incorrect, "incorrect")


if __name__ == "__main__":
    main()