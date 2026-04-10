# Citrus Disease Image Classifier (Python 3.11 + PyTorch 2.x)

A production-ready multi-class classifier for citrus diseases with auto-discovery of dataset structure, strong augmentations, robust metrics and visualizations, ONNX export, and a minimal FastAPI app.

EN | [繁體中文在下方]

## Features
- Auto-discover classes from `B.病害/<class>/` (prefix `病害-` removed)
- Optional Healthy class merged from `A.健康植株/*/*`
- Torchvision backbones: EfficientNetV2-S (default) or ResNet50
- Strong augmentations, class weights, Focal/Weighted CrossEntropy
- AdamW + Warmup + Cosine scheduler, AMP, gradient clipping
- Metrics: accuracy, macro/micro P/R/F1, per-class report
- Figures: confusion matrix, ROC & PR (OvR), learning curves, Grad-CAM grid
- Export `test_predictions.csv` (top-5 probs) and `label_map.json`
- Inference CLI with single image or folder, optional TTA
- Export ONNX and serve with FastAPI

## Quickstart
1) Install
```bash
conda env create -f environment.yml
conda activate citrus-disease-classifier
# Or: pip install -r requirements.txt
```

2) Train
```bash
python train.py --data-root "<DATA_ROOT>" --use-healthy true \
  --backbone efficientnet_v2_s --epochs 50 --batch-size 32 \
  --img-size 448 --loss focal --mixup 0.2 --cutmix 0.2
```

3) Dataset stats
```bash
python dataset_stats.py --data-root "<DATA_ROOT>" --subset disease
```

4) Inference
```bash
python infer.py --ckpt outputs/best.ckpt --image samples/test.jpg
python infer.py --ckpt outputs/best.ckpt --dir samples/ --tta true
```

5) Export ONNX
```bash
python export_onnx.py --ckpt outputs/best.ckpt --onnx outputs/disease_classifier.onnx --opset 17
```

6) FastAPI
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
# curl example:
curl -X POST "http://localhost:8000/predict" \
  -F "file=@samples/test.jpg" \
  -F "top_k=5"
```

7) One-vs-All Training (binary classifier per class)
```bash
python train_ova.py --kfold 5 --epochs 40 --num-workers 0
python summarize_ova.py   # generates ova_summary.csv
```

## Data Structure
- Root: `<DATA_ROOT>`
- Healthy (optional): `A.健康植株/*/*` → label "Healthy"
- Diseases: under `B.病害/`
  - `B.病害/病害-潰瘍病/*` → "潰瘍病"
  - `B.病害/病害-煤煙病/*` → "煤煙病"
  - `B.病害/病害-油斑病/*` → "油斑病"
  - `B.病害/病害-黑點病/*` → "黑點病"
- Pests: under `C.蟲害/`
  - `C.蟲害/<pest_class>/*`
- Accepted: `.jpg .jpeg .png .bmp .webp`

## Outputs
- `outputs/best.ckpt`, `outputs/last.ckpt`
- `outputs/figures/`: confusion, ROC, PR, learning curves, Grad-CAM grid
- `data/label_map.json`, `data/splits.json`
- `outputs/test_predictions.csv`

## Config
Edit `configs/default.yaml` or pass CLI flags.

---

# 柑橘病害影像分類器（Python 3.11 + PyTorch 2.x）

具備資料夾自動偵測、強化增強、完整指標與可視化、ONNX匯出，以及 FastAPI 推論服務。

## 主要功能
- 自動偵測 `B.病害/<class>/`（移除前綴 `病害-`）
- Healthy 類別（選用）由 `A.健康植株/*/*` 合併為一類
- 支援 EfficientNetV2-S（預設）或 ResNet50
- Augment、類別權重、Focal/加權交叉熵
- AdamW + Warmup + Cosine、AMP、梯度裁剪
- 指標：Accuracy、Macro/Micro Precision/Recall/F1、逐類報告
- 圖表：混淆矩陣、ROC/PR（一對其餘）、學習曲線、Grad-CAM
- 匯出 `test_predictions.csv`（含 Top-5 機率）與 `label_map.json`
- 推論 CLI（單張或資料夾）、TTA（選用）
- 匯出 ONNX 並以 FastAPI 服務

## 指令範例
- 請參考上方 EN 節的 Quickstart。將 `<DATA_ROOT>` 改為您的資料夾路徑即可。

## 專案結構
```
Leaf-9-model/
├── train.py                # 主訓練腳本
├── train_ova.py            # One-vs-All 批次訓練
├── infer.py                # 推論 CLI
├── predict_model.py        # 彈性推論（自動偵測 backbone）
├── export_onnx.py          # ONNX 匯出
├── dataset_stats.py        # 資料集統計
├── summarize_ova.py        # OvA 結果彙總
├── training.py             # 簡化訓練入口
├── app.py                  # FastAPI 推論服務
├── configs/default.yaml    # 預設超參數
├── models/backbones.py     # EfficientNetV2-S / ResNet50
├── utils/
│   ├── dataset.py          # 資料載入與分割
│   ├── metrics.py          # 指標計算
│   ├── visuals.py          # 視覺化繪圖
│   └── gradcam.py          # Grad-CAM
├── tests/test_smoke.py     # Smoke 測試
├── requirements.txt
└── environment.yml
```

## 授權
Academic/Research use. Please cite if useful.