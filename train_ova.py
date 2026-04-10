from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List


def discover_target_labels(data_root: Path, include_healthy: bool) -> List[str]:
    labels: List[str] = []
    # Diseases
    disease_root = data_root / "B.病害"
    if disease_root.exists():
        labels.extend([d.name for d in sorted(disease_root.iterdir()) if d.is_dir()])
    # Pests
    pest_root = data_root / "C.蟲害"
    if pest_root.exists():
        labels.extend([d.name for d in sorted(pest_root.iterdir()) if d.is_dir()])
    else:
        raise FileNotFoundError(f"Pest folder not found: {pest_root}")
    # Healthy (optional)
    if include_healthy:
        healthy_root = data_root / "A.健康植株"
        if healthy_root.exists():
            labels.insert(0, "Healthy")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch train One-vs-All models for citrus dataset")
    # Default to dataset folder next to this script
    parser.add_argument(
        "--data-root",
        type=str,
        default=str(Path(__file__).parent / "100-作物病蟲害模組開發徵求計畫-柑橘病蟲害影像資料集"),
        help="Dataset root. Defaults to the bundled citrus dataset folder.",
    )
    parser.add_argument("--use-healthy", type=lambda x: x.lower() == "true", default=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--backbone", type=str, default="efficientnet_v2_s")
    parser.add_argument("--img-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=str, default="0")
    parser.add_argument("--amp", type=lambda x: x.lower() == "true", default=True)
    # Early stopping passthrough
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    # Reproducibility
    parser.add_argument("--seed", type=int, default=42)
    # Cross-validation
    parser.add_argument("--kfold", type=int, default=5)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    # Friendly error if default path is missing
    if not data_root.exists():
        print(f"[ERROR] Data root not found: {data_root}")
        print("Please provide a valid dataset path with --data-root.")
        sys.exit(1)

    labels = discover_target_labels(data_root, include_healthy=args.use_healthy)
    print(f"Targets: {labels}")

    for i, label in enumerate(labels, start=1):
        print(f"[{i}/{len(labels)}] Training OvA for: {label}")
        cmd = [
            sys.executable, str(Path(__file__).parent / "train.py"),
            "--data-root", str(data_root),
            "--use-healthy", str(args.use_healthy).lower(),
            "--epochs", str(args.epochs),
            "--backbone", args.backbone,
            "--img-size", str(args.img_size),
            "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers),
            "--amp", str(args.amp).lower(),
            "--seed", str(args.seed),
            "--focus-label", label,
            # Early stopping forwarded
            "--early-stop-patience", str(args.early_stop_patience),
            "--early-stop-min-delta", str(args.early_stop_min_delta),
            # K-fold forwarded
            "--kfold", str(args.kfold),
        ]
        print("Command:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        print(f"Done: {label}. Outputs at 'outputs/ova/{label}' and figures at 'outputs/figures/ova/{label}'.\n")


if __name__ == "__main__":
    main()