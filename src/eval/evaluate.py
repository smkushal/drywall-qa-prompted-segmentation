import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.metrics import dice_score, iou_score
from src.common.utils import load_config, pick_device
from src.data.dataset import PromptedSegmentationDataset
from src.models.text_conditioned_unet import TextConditionedUNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()

    ds = PromptedSegmentationDataset(
        csv_path=cfg["paths"]["split_csv"],
        split=args.split,
        image_size=cfg["training"]["image_size"],
    )
    dl = DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
    )

    model = TextConditionedUNet(encoder_name=cfg["training"]["encoder_name"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    prompt_map = {
        "crack": "segment crack",
        "taping_area": "segment taping area",
    }

    records = []
    inf_times = []
    with torch.no_grad():
        for batch in tqdm(dl):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            classes = list(batch["class_name"])
            prompts = [prompt_map[c] for c in classes]

            t0 = time.perf_counter()
            logits = model(images, prompts)
            dt = time.perf_counter() - t0
            inf_times.extend([dt / max(images.shape[0], 1)] * images.shape[0])

            preds = (torch.sigmoid(logits) > cfg["evaluation"]["threshold"]).float()
            for i in range(images.shape[0]):
                d = dice_score(preds[i : i + 1], masks[i : i + 1]).item()
                j = iou_score(preds[i : i + 1], masks[i : i + 1]).item()
                records.append({"class_name": classes[i], "dice": d, "iou": j})

    df = pd.DataFrame(records)
    print("\nPer-class metrics")
    print(df.groupby("class_name")[["dice", "iou"]].mean())
    print("\nOverall metrics")
    print(df[["dice", "iou"]].mean())
    avg_inf = sum(inf_times) / max(len(inf_times), 1)
    print(f"\nAvg inference time/image (sec): {avg_inf:.5f}")

    # Save metrics for report generation.
    metrics_path = Path(cfg["paths"]["report_assets_dir"]) / "metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_size_bytes = Path(args.checkpoint).stat().st_size
    payload = {
        "split": args.split,
        "threshold": cfg["evaluation"]["threshold"],
        "avg_inference_time_per_image_sec": avg_inf,
        "checkpoint_size_bytes": ckpt_size_bytes,
        "per_class": df.groupby("class_name")[["dice", "iou"]].mean().to_dict(orient="index"),
        "overall": df[["dice", "iou"]].mean().to_dict(),
        "num_samples": int(len(df)),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("Saved metrics to:", str(metrics_path))


if __name__ == "__main__":
    main()
