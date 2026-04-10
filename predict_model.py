import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple, Dict

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

from models.backbones import build_classifier


def build_eval_transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_label_map(label_map_path: str) -> Dict[int, str]:
    with open(label_map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Handle multiple formats:
    # 1) list [label0, label1, ...]
    # 2) dict {"index_to_label": {"0": "Healthy", ...}}
    # 3) dict {"label_to_index": {"Healthy": 0, ...}}
    # 4) flat dict {"0": "Healthy", ...}
    if isinstance(data, list):
        return {i: name for i, name in enumerate(data)}
    if isinstance(data, dict):
        if "index_to_label" in data and isinstance(data["index_to_label"], dict):
            return {int(k): v for k, v in data["index_to_label"].items()}
        if "label_to_index" in data and isinstance(data["label_to_index"], dict):
            return {int(v): k for k, v in data["label_to_index"].items()}
        # fallback: assume keys are indices as strings
        try:
            return {int(k): v for k, v in data.items()}
        except Exception:
            raise ValueError("無法解析標籤檔格式，請提供 index_to_label 或 label_to_index 結構")
    raise ValueError("標籤檔需為 list 或 dict 格式")


def try_load_model(backbone: str, num_classes: int, ckpt_path: str, device: torch.device):
    model = build_classifier(backbone=backbone, num_classes=num_classes, pretrained=False)
    model.to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def auto_select_model(backbones: List[str], num_classes: int, ckpt_path: str, device: torch.device) -> Tuple[str, torch.nn.Module]:
    last_error = None
    for b in backbones:
        try:
            model = try_load_model(b, num_classes, ckpt_path, device)
            return b, model
        except Exception as e:
            last_error = e
    raise RuntimeError(f"無法自動載入模型，請手動指定 --backbone。最後錯誤: {last_error}")


def softmax_prob(logits: torch.Tensor) -> torch.Tensor:
    return F.softmax(logits, dim=-1)


def predict_image(model: torch.nn.Module, image_path: Path, tf: T.Compose, device: torch.device, tta: bool = False) -> Tuple[int, List[float]]:
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    if not tta:
        with torch.inference_mode():
            logits = model(x)
            probs = softmax_prob(logits).squeeze(0).cpu().tolist()
        top1 = int(torch.tensor(probs).argmax().item())
        return top1, probs

    # Simple TTA: original + horizontal flip
    with torch.inference_mode():
        logits1 = model(x)
        x_flip = torch.flip(x, dims=[3])
        logits2 = model(x_flip)
        probs = (softmax_prob(logits1) + softmax_prob(logits2)) / 2.0
        probs = probs.squeeze(0).cpu().tolist()
    top1 = int(torch.tensor(probs).argmax().item())
    return top1, probs


def collect_images(input_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            files.append(p)
    return sorted(files)


def extract_class_name_from_path(img_path: Path, root_dir: Path) -> str:
    try:
        rel = img_path.relative_to(root_dir)
        parts = rel.parts
        # root_dir 下的第一層資料夾即為類別
        if len(parts) >= 2:
            return parts[0]
        else:
            # 若 root_dir 本身就是單一類別資料夾
            return root_dir.name
    except Exception:
        # 後備方案：取父資料夾名稱
        return img_path.parent.name


def main():
    parser = argparse.ArgumentParser(description="彈性選擇模型骨幹的推論腳本")
    parser.add_argument("--ckpt", type=str, default=str(Path("outputs") / "best_disease.ckpt"), help="權重檔路徑，預設 outputs/best.ckpt")
    parser.add_argument("--label-map", type=str, default=str(Path("data") / "label_map.json"), help="標籤映射檔路徑，預設 data/label_map.json")
    parser.add_argument("--backbone", type=str, default="auto", choices=["auto", "efficientnet_v2_s", "resnet50"], help="模型骨幹 (auto 會自動嘗試)")
    parser.add_argument("--image", type=str, default=None, help="單張圖片路徑")
    parser.add_argument("--dir", type=str, default=str(Path("100-作物病蟲害模組開發徵求計畫-柑橘病蟲害影像資料集\C.蟲害")), help="圖片資料夾路徑 (遞迴)\n與 --image 擇一；預設 B.病害")
    parser.add_argument("--img-size", type=int, default=448, help="推論影像大小")
    parser.add_argument("--tta", type=lambda x: str(x).lower() == "true", default=True, help="是否啟用簡易 TTA (true/false)，預設 true")
    parser.add_argument("--save", type=str, default=str(Path("inference_examples") / "results.json"), help="輸出 JSON 檔路徑，預設 inference_examples/results.json")
    parser.add_argument("--device", type=str, default="cuda", choices=["auto", "cpu", "cuda"], help="推論裝置，預設 cuda（不可用則回退 CPU）")

    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，改用 CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # Validate inputs
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        # fallback to last.ckpt
        alt = Path("outputs") / "last.ckpt"
        if alt.exists():
            print(f"找不到 {ckpt_path}，改用 {alt}")
            ckpt_path = alt
        else:
            print(f"找不到模型權重: {ckpt_path}")
            sys.exit(1)

    label_map_path = Path(args.label_map)
    if not label_map_path.exists():
        print(f"找不到標籤檔: {label_map_path}")
        sys.exit(1)

    # Load labels
    label_map = load_label_map(str(label_map_path))
    num_classes = len(label_map)

    # Build model
    if args.backbone == "auto":
        tried_order = ["efficientnet_v2_s", "resnet50"]
        backbone, model = auto_select_model(tried_order, num_classes, str(ckpt_path), device)
        print(f"自動選到骨幹: {backbone}")
    else:
        backbone = args.backbone
        model = try_load_model(backbone, num_classes, str(ckpt_path), device)
        print(f"使用骨幹: {backbone}")

    tf = build_eval_transform(args.img_size)

    # Prepare inputs
    images: List[Path] = []
    if args.image and args.dir:
        print("請僅指定 --image 或 --dir 其中之一")
        sys.exit(1)
    if args.image:
        p = Path(args.image)
        if not p.exists():
            print(f"找不到圖片: {p}")
            sys.exit(1)
        images = [p]
    elif args.dir:
        d = Path(args.dir)
        if not d.exists():
            print(f"找不到資料夾: {d}")
            sys.exit(1)
        images = collect_images(d)
        if not images:
            print(f"資料夾內無可用圖片: {d}")
            sys.exit(1)
    else:
        print("請指定 --image 或 --dir 其中之一")
        sys.exit(1)

    # 準確率計算準備：建立標籤反查與統計變數
    name_to_index = {v: k for k, v in label_map.items()}
    gt_total = 0
    correct_total = 0
    unknown_gt = 0

    # Run inference
    results = []
    for img_path in images:
        top1_idx, probs = predict_image(model, img_path, tf, device, tta=args.tta)
        top1_label = label_map.get(top1_idx, str(top1_idx))

        # 推導真實標籤（僅在資料夾推論時嘗試）
        gt_label_name = None
        gt_label_idx = None
        if args.dir:
            try:
                dir_root = Path(args.dir)
                gt_label_name = extract_class_name_from_path(img_path, dir_root)
                gt_label_idx = name_to_index.get(gt_label_name)
                if gt_label_idx is None:
                    unknown_gt += 1
                else:
                    gt_total += 1
                    if top1_idx == gt_label_idx:
                        correct_total += 1
            except Exception:
                unknown_gt += 1

        results.append({
            "path": str(img_path),
            "pred_idx": int(top1_idx),
            "pred_label": top1_label,
            "gt_label": gt_label_name,
            "probs": probs,
            "top5": sorted([(i, p) for i, p in enumerate(probs)], key=lambda x: x[1], reverse=True)[:5],
        })
        print(f"{img_path} -> {top1_label}")

    # 計算與輸出準確率
    accuracy = None
    if gt_total > 0:
        accuracy = correct_total / gt_total
        print(f"總準確率：{accuracy:.4f}（正確 {correct_total} / 有標籤 {gt_total}，未匹配 {unknown_gt}）")
    else:
        print("無法計算準確率：未偵測到可匹配的真實標籤。")

    # Save JSON
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump({
            "ckpt": str(ckpt_path),
            "backbone": backbone,
            "img_size": args.img_size,
            "tta": args.tta,
            "device": str(device),
            "label_map": label_map,
            "results": results,
            "metrics": {
                "accuracy": accuracy,
                "correct": correct_total,
                "gt_count": gt_total,
                "unknown_gt": unknown_gt,
            },
        }, f, ensure_ascii=False, indent=2)
    print(f"已儲存推論結果：{save_path}")


if __name__ == "__main__":
    main()