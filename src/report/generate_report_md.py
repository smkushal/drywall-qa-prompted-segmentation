import argparse
import json
from pathlib import Path

import pandas as pd


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    assets_dir = report_dir / "assets"

    metrics_path = assets_dir / "metrics.json"
    train_summary_path = assets_dir / "train_summary.json"

    metrics = _read_json(metrics_path) if metrics_path.exists() else {}
    train_summary = _read_json(train_summary_path) if train_summary_path.exists() else {}

    visuals_dir = assets_dir / f"visuals_{args.split}"
    visual_files = sorted(visuals_dir.glob("*.png")) if visuals_dir.exists() else []

    md_lines: list[str] = []
    md_lines.append("# Prompted Segmentation for Drywall QA")
    md_lines.append("")
    md_lines.append("## Methodology")
    md_lines.append("- Text-conditioned segmentation model (image encoder + CLIP text conditioning fused into decoder).")
    md_lines.append("- Prompt conditioning trained with BCEWithLogitsLoss; metrics computed with Dice and mIoU.")
    md_lines.append("")

    md_lines.append("## Data Preparation")
    md_lines.append("- Unified both Roboflow datasets into a single split CSV: `data/processed/splits.csv`.")
    md_lines.append("- Masks are binarized to `{0,255}` and exported as single-channel PNGs for evaluation.")

    split_csv_path = Path("data/processed/splits.csv")
    if split_csv_path.exists():
        df = pd.read_csv(split_csv_path)
        split_counts = df.groupby(["split", "class_name"]).size().reset_index(name="count")
        md_lines.append("")
        md_lines.append("### Split counts")
        md_lines.append("| Split | Class | Count |")
        md_lines.append("|---|---|---:|")
        for _, row in split_counts.iterrows():
            md_lines.append(f"| `{row['split']}` | `{row['class_name']}` | {int(row['count'])} |")
        md_lines.append("")
    else:
        md_lines.append("")
    md_lines.append("")

    md_lines.append("## Results")
    if metrics:
        md_lines.append(f"- Split: `{metrics.get('split', args.split)}`")
        md_lines.append(f"- Threshold: `{metrics.get('threshold', 0.5)}`")
        md_lines.append(f"- Avg inference time/image (sec): `{metrics.get('avg_inference_time_per_image_sec', 'NA')}`")
        md_lines.append(f"- Checkpoint size: `{metrics.get('checkpoint_size_bytes', 'NA')}` bytes")
        md_lines.append("")

        md_lines.append("| Prompt/Class | Dice | mIoU |")
        md_lines.append("|---|---:|---:|")
        per_class = metrics.get("per_class", {})
        for class_name, vals in per_class.items():
            dice = vals.get("dice", "NA")
            iou = vals.get("iou", "NA")
            md_lines.append(f"| `{class_name}` | {dice:.6f} | {iou:.6f} |")
        md_lines.append("")

        overall = metrics.get("overall", {})
        md_lines.append(f"- Overall Dice: `{overall.get('dice', 'NA')}`")
        md_lines.append(f"- Overall mIoU: `{overall.get('iou', 'NA')}`")
        md_lines.append("")
    else:
        md_lines.append("_No metrics.json found yet. Run evaluation first._")
        md_lines.append("")

    md_lines.append("## Train Summary")
    if train_summary:
        md_lines.append(f"- Seed: `{train_summary.get('seed')}`")
        md_lines.append(f"- Device: `{train_summary.get('device')}`")
        md_lines.append(f"- Epochs: `{train_summary.get('epochs')}`")
        md_lines.append(f"- Image size: `{train_summary.get('image_size')}`")
        md_lines.append(f"- Batch size: `{train_summary.get('batch_size')}`")
        md_lines.append(f"- Best val Dice: `{train_summary.get('best_val_dice', 'NA')}`")
        md_lines.append(f"- Train time (sec): `{train_summary.get('train_time_sec', 'NA')}`")
        md_lines.append("")

    md_lines.append("## Visual Examples (orig | GT | pred)")
    if visual_files:
        for p in visual_files[:6]:
            md_lines.append(f"- `{p.name}`: {p}")
    else:
        md_lines.append("_No visuals generated yet._")

    md_lines.append("")
    md_lines.append("## Failure Notes")
    md_lines.append("- Add qualitative failure cases here (missed thin cracks, confusion near seams, partial coverage, etc.).")

    out_path = report_dir / "report.md"
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print("Wrote report:", str(out_path))


if __name__ == "__main__":
    main()

