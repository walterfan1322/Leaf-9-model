from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from models.backbones import build_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--label-map", type=str, default="data/label_map.json")
    parser.add_argument("--onnx", type=str, default="outputs/disease_classifier.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--backbone", type=str, default="efficientnet_v2_s", choices=["efficientnet_v2_s", "resnet50"])
    parser.add_argument("--img-size", type=int, default=448)
    args = parser.parse_args()

    device = torch.device("cpu")

    with open(args.label_map, "r", encoding="utf-8") as f:
        lm = json.load(f)
    index_to_label = {int(k): v for k, v in lm["index_to_label"].items()}
    num_classes = len(index_to_label)

    model = build_classifier(args.backbone, num_classes=num_classes, pretrained=False)
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    dummy = torch.randn(1, 3, args.img_size, args.img_size, device=device)
    onnx_path = Path(args.onnx)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"Exported ONNX to {onnx_path}")


if __name__ == "__main__":
    main()