from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.backbones import build_classifier

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_model(ckpt_path: str, num_classes: int, backbone: str, device: torch.device) -> torch.nn.Module:
    model = build_classifier(backbone, num_classes=num_classes, pretrained=False)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_image(model: torch.nn.Module, img_path: str, tf: transforms.Compose, device: torch.device, tta: bool = False) -> Tuple[int, List[float]]:
    with Image.open(img_path) as img:
        img = img.convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    logits = model(x)
    probs = F.softmax(logits, dim=1)
    if tta:
        # Horizontal and vertical flip TTA
        flips = [transforms.functional.hflip, transforms.functional.vflip]
        for f in flips:
            x2 = tf(f(img)).unsqueeze(0).to(device)
            logits2 = model(x2)
            probs = probs + F.softmax(logits2, dim=1)
        probs = probs / (1 + len(flips))
    top1 = int(probs.argmax(dim=1).item())
    return top1, probs.squeeze(0).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference CLI for Citrus Disease Classifier")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--label-map", type=str, default="data/label_map.json")
    parser.add_argument("--backbone", type=str, default="efficientnet_v2_s", choices=["efficientnet_v2_s", "resnet50"])
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--dir", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--tta", type=lambda x: x.lower() == "true", default=False)
    parser.add_argument("--save", type=str, default="inference_examples/results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(args.label_map, "r", encoding="utf-8") as f:
        lm = json.load(f)
    index_to_label = {int(k): v for k, v in lm["index_to_label"].items()}
    num_classes = len(index_to_label)

    model = load_model(args.ckpt, num_classes=num_classes, backbone=args.backbone, device=device)
    tf = build_eval_transform(img_size=args.img_size)

    paths: List[str] = []
    if args.image:
        paths = [args.image]
    elif args.dir:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for p in sorted(Path(args.dir).glob("**/*")):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(str(p))
    else:
        raise ValueError("Provide --image or --dir")

    results: List[Dict[str, object]] = []
    for p in paths:
        top1, probs = predict_image(model, p, tf, device=device, tta=args.tta)
        top5_idx = np.argsort(probs)[::-1][:5]
        results.append({
            "path": p,
            "pred": index_to_label[top1],
            "top5": {index_to_label[int(i)]: float(probs[int(i)]) for i in top5_idx},
        })
        print(f"{p} -> {index_to_label[top1]}")

    out_path = Path(args.save)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved inference results to {out_path}")


if __name__ == "__main__":
    main()