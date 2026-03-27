# Prompted Segmentation for Drywall QA

This project implements a text-conditioned segmentation pipeline for drywall QA:
- `segment crack`
- `segment taping area` / seam / joint-tape variants

## 1) Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you want GPU training in this repo, the codebase also supports Python 3.12 CUDA via:
`py -3.12 -m venv .venv312` and then installing requirements into `.venv312`.

## 2) Expected raw dataset layout

Place exported datasets in:

- `data/raw/drywall_join_detect/`
- `data/raw/cracks/`

Each dataset root should contain:

- `images/`
- `masks/`

Mask filenames should match image stems (extension can differ).

## 3) Prepare unified splits

```bash
python -m src.data.prepare_dataset ^
  --config configs/default.yaml ^
  --dataset1-root data/raw/drywall_join_detect ^
  --dataset2-root data/raw/cracks
```

This writes:
- `data/processed/splits.csv`
- normalized masks under `data/processed/masks/`

## 4) Train

```bash
python -m src.train.train --config configs/default.yaml
```

Best model checkpoint:
- `outputs/checkpoints/best.pt`

## 5) Evaluate (mIoU + Dice)

```bash
python -m src.eval.evaluate ^
  --config configs/default.yaml ^
  --checkpoint outputs/checkpoints/best.pt ^
  --split test
```

## 6) Inference and required PNG mask export

```bash
python -m src.infer.predict ^
  --config configs/default.yaml ^
  --checkpoint outputs/checkpoints/best.pt ^
  --image path\to\image.jpg ^
  --prompt "segment crack" ^
  --output-dir outputs/predictions
```

Output mask properties:
- single-channel PNG
- same spatial size as source image
- pixel values in `{0,255}`
- filename format: `imageid__segment_crack.png`

## 7) Report
1. Generate qualitative visuals:
```bash
python -m src.eval.visualize_examples ^
  --config configs/default.yaml ^
  --checkpoint outputs/checkpoints/best.pt ^
  --split test
```

2. Generate a ready-to-convert markdown report:
```bash
python -m src.report.generate_report_md --report-dir reports --split test
```

The generated file is: `reports/report.md`.

Use `reports/REPORT_TEMPLATE.md` if you want to restructure the final PDF.

## 8) Reproducibility notes

- Set random seed in `configs/default.yaml`.
- Record GPU, CUDA, PyTorch version in your report.
- Keep train/val/test split fixed for comparable metrics.
