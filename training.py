from __future__ import annotations

"""
簡易訓練入口：允許直接執行 `python training.py`

默認參數（可用環境變數覆寫）：
- DATA_ROOT  ：資料集根目錄（默認為專案下的 `100-作物病蟲害模組開發徵求計畫-柑橘病蟲害影像資料集`）
- BATCH_SIZE ：默認 16（Windows + EfficientNetV2-S + 448 解析度較穩）
- IMG_SIZE   ：默認 448
- BACKBONE   ：默認 efficientnet_v2_s（可改為 resnet50）
- USE_HEALTHY：默認 true（包含健康植株）
- NUM_WORKERS：默認 0（Windows 建議）
- EPOCHS     ：默認 40
- AMP        ：默認 true（自動混合精度）

如需修改，最簡單的方式：
- 臨時覆寫（PowerShell）：$env:BATCH_SIZE='32'; python training.py
- 永久修改：編輯本檔案最上方默認值或設定您的系統環境變數
"""

import os
import sys
from pathlib import Path

import train as train_module


def _str2bool(s: str) -> bool:
    s = s.strip().lower()
    if s in {"1", "true", "t", "yes", "y"}:
        return True
    if s in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean string: {s}")


def main() -> None:
    root = Path(__file__).resolve().parent
    default_data_root = root / "100-作物病蟲害模組開發徵求計畫-柑橘病蟲害影像資料集"

    # 讀取環境變數覆寫或使用默認值
    data_root = Path(os.getenv("DATA_ROOT", str(default_data_root)))
    batch_size = int(os.getenv("BATCH_SIZE", "32"))
    img_size = int(os.getenv("IMG_SIZE", "448"))
    backbone = os.getenv("BACKBONE", "efficientnet_v2_s")
    use_healthy = _str2bool(os.getenv("USE_HEALTHY", "true"))
    num_workers = int(os.getenv("NUM_WORKERS", "0"))
    epochs = int(os.getenv("EPOCHS", "40"))
    amp = _str2bool(os.getenv("AMP", "true"))

    if not data_root.exists():
        print(f"[ERROR] 預設資料路徑不存在: {data_root}")
        print("請設定環境變數 DATA_ROOT 或修改 training.py 的 default_data_root。")
        sys.exit(1)

    # 構造傳給 train.py 的參數
    argv = [
        "train.py",
        "--data-root", str(data_root),
        "--num-workers", str(num_workers),
        "--epochs", str(epochs),
        "--amp", "true" if amp else "false",
        "--batch-size", str(batch_size),
        "--img-size", str(img_size),
        "--backbone", backbone,
        "--use-healthy", "true" if use_healthy else "false",
    ]

    # 提示當前設定
    print("[training.py] 使用參數：")
    print(f"  data_root   = {data_root}")
    print(f"  num_workers = {num_workers}")
    print(f"  epochs      = {epochs}")
    print(f"  amp         = {amp}")
    print(f"  batch_size  = {batch_size}")
    print(f"  img_size    = {img_size}")
    print(f"  backbone    = {backbone}")
    print(f"  use_healthy = {use_healthy}")

    # 注入參數並呼叫原本的主程式
    sys.argv = argv
    train_module.main()


if __name__ == "__main__":
    main()