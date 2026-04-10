from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from utils.dataset import DataDiscoveryConfig, discover_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset statistics for Citrus Disease Image Classifier")
    parser.add_argument("--data-root", type=str, required=True, help="Root folder of dataset")
    parser.add_argument("--subset", type=str, default="disease", choices=["disease", "healthy", "all"], help="Which subset to analyze")
    parser.add_argument("--accepted-exts", type=str, nargs="*", default=[".jpg", ".jpeg", ".png", ".bmp", ".webp"], help="Accepted image extensions")
    parser.add_argument("--save-json", type=str, default="data/dataset_stats.json", help="Where to save the stats JSON")
    args = parser.parse_args()

    use_healthy = args.subset in ("healthy", "all")
    cfg = DataDiscoveryConfig(data_root=Path(args.data_root), use_healthy=use_healthy, accepted_exts=tuple(args.accepted_exts))
    class_to_paths = discover_samples(cfg)

    if args.subset == "healthy":
        # Only keep Healthy if present
        class_to_paths = {k: v for k, v in class_to_paths.items() if k == "Healthy"}
    elif args.subset == "disease":
        class_to_paths = {k: v for k, v in class_to_paths.items() if k != "Healthy"}

    totals: Dict[str, int] = {k: len(v) for k, v in class_to_paths.items()}
    grand_total = sum(totals.values())

    print("Class counts:")
    for label, count in totals.items():
        pct = 100.0 * count / grand_total if grand_total > 0 else 0.0
        print(f"- {label}: {count} ({pct:.2f}%)")
    print(f"Total images: {grand_total}")

    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"counts": totals, "total": grand_total}, f, ensure_ascii=False, indent=2)
    print(f"Saved stats to: {out_path}")


if __name__ == "__main__":
    main()