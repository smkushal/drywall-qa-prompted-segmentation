import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.utils import load_config, pick_device
from src.data.dataset import PromptedSegmentationDataset
from src.models.text_conditioned_unet import TextConditionedUNet


def to_uint8_rgb(img_t: torch.Tensor) -> np.ndarray:
    # img_t: (3,H,W) float in [0,1]
    arr = (img_t.permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--per-class", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()

    prompt_map = {
        "crack": "segment crack",
        "taping_area": "segment taping area",
    }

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

    out_dir = Path(cfg["paths"]["report_assets_dir"]) / f"visuals_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    needed = {k: args.per_class for k in prompt_map.keys()}
    done = {k: 0 for k in prompt_map.keys()}

    with torch.no_grad():
        for batch in tqdm(dl):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            classes = list(batch["class_name"])
            prompts = [prompt_map[c] for c in classes]

            logits = model(images, prompts)
            probs = torch.sigmoid(logits)[:, 0]
            preds = (probs > cfg["evaluation"]["threshold"]).float()

            b = images.shape[0]
            for i in range(b):
                class_name = classes[i]
                if done[class_name] >= needed[class_name]:
                    continue

                orig_rgb = to_uint8_rgb(batch["image"][i])
                gt = (masks[i, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255
                pred = preds[i].cpu().numpy().astype(np.uint8) * 255

                gt_rgb = cv2.cvtColor(gt, cv2.COLOR_GRAY2RGB)
                pred_rgb = cv2.cvtColor(pred, cv2.COLOR_GRAY2RGB)

                concat_rgb = np.concatenate([orig_rgb, gt_rgb, pred_rgb], axis=1)
                # OpenCV expects BGR for writing.
                concat_bgr = cv2.cvtColor(concat_rgb, cv2.COLOR_RGB2BGR)

                out_path = out_dir / f"{class_name}_example_{done[class_name] + 1}.png"
                cv2.imwrite(str(out_path), concat_bgr)
                done[class_name] += 1

            if all(done[k] >= needed[k] for k in needed):
                break

    print("Saved visuals to:", str(out_dir))


if __name__ == "__main__":
    main()

