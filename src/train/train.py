import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.metrics import dice_score, iou_score
from src.common.utils import ensure_dir, load_config, pick_device, set_seed
from src.data.dataset import PromptedSegmentationDataset
from src.models.text_conditioned_unet import TextConditionedUNet


def run_epoch(model, loader, optimizer, criterion, device, train_mode: bool):
    model.train(train_mode)
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0

    for batch in tqdm(loader, leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        prompts = list(batch["prompt"])

        with torch.set_grad_enabled(train_mode):
            logits = model(images, prompts)
            loss = criterion(logits, masks)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            if train_mode:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_dice += dice_score(preds, masks).item()
        total_iou += iou_score(preds, masks).item()

    n = max(len(loader), 1)
    return total_loss / n, total_dice / n, total_iou / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = pick_device()

    train_ds = PromptedSegmentationDataset(
        csv_path=cfg["paths"]["split_csv"],
        split="train",
        image_size=cfg["training"]["image_size"],
        augment_prompt=True,
    )
    val_ds = PromptedSegmentationDataset(
        csv_path=cfg["paths"]["split_csv"],
        split="val",
        image_size=cfg["training"]["image_size"],
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
    )

    model = TextConditionedUNet(encoder_name=cfg["training"]["encoder_name"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    criterion = nn.BCEWithLogitsLoss()

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    ensure_dir(str(ckpt_dir))
    best_dice = -1.0
    total_start = time.time()

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        tr_loss, tr_dice, tr_iou = run_epoch(model, train_loader, optimizer, criterion, device, True)
        va_loss, va_dice, va_iou = run_epoch(model, val_loader, optimizer, criterion, device, False)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss={tr_loss:.4f} dice={tr_dice:.4f} iou={tr_iou:.4f} | "
            f"val loss={va_loss:.4f} dice={va_dice:.4f} iou={va_iou:.4f}"
        )

        if va_dice > best_dice:
            best_dice = va_dice
            best_path = ckpt_dir / "best.pt"
            torch.save({"model_state": model.state_dict(), "config": cfg}, best_path)
            print("Saved best checkpoint:", best_path)

    elapsed = time.time() - total_start
    print(f"Total train time (sec): {elapsed:.2f}")

    # Save a small training summary for report generation.
    summary_path = Path(cfg["paths"]["report_assets_dir"]) / "train_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": cfg["seed"],
        "device": str(device),
        "epochs": cfg["training"]["epochs"],
        "image_size": cfg["training"]["image_size"],
        "batch_size": cfg["training"]["batch_size"],
        "best_val_dice": best_dice,
        "train_time_sec": elapsed,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        import json

        json.dump(summary, f, indent=2)
    print("Saved training summary to:", str(summary_path))


if __name__ == "__main__":
    main()
