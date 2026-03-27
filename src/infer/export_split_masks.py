import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.common.utils import ensure_dir, load_config, pick_device, save_binary_mask, slugify_prompt
from src.models.text_conditioned_unet import TextConditionedUNet


def preprocess_image(image_path: str, image_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    orig_h, orig_w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0  # (3,H,W)
    return tensor, (orig_h, orig_w)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--output-dir", type=str, default="outputs/predictions")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()
    ensure_dir(args.output_dir)

    prompt_list = [
        "segment crack",
        "segment taping area",
    ]

    df = pd.read_csv(cfg["paths"]["split_csv"])
    df = df[df["split"] == args.split].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(f"No rows found for split='{args.split}' in {cfg['paths']['split_csv']}")

    model = TextConditionedUNet(encoder_name=cfg["training"]["encoder_name"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    threshold = float(cfg["evaluation"]["threshold"])

    with torch.no_grad():
        for row in df.itertuples(index=False):
            image_path = str(row.image_path)
            image_id = Path(image_path).stem

            img_t, (orig_h, orig_w) = preprocess_image(image_path, cfg["training"]["image_size"])
            img_t = img_t.to(device).unsqueeze(0)  # (1,3,H,W)
            img_batch = img_t.repeat(len(prompt_list), 1, 1, 1)  # (P,3,H,W)

            logits = model(img_batch, prompt_list)  # (P,1,H,W)
            prob = torch.sigmoid(logits)[:, 0]  # (P,H,W)

            for p_idx, prompt in enumerate(prompt_list):
                pred_small = (prob[p_idx] > threshold).to(torch.uint8).cpu().numpy()  # (h,w) in {0,1}
                pred_full = cv2.resize(pred_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                out_name = f"{image_id}__{slugify_prompt(prompt)}.png"
                out_path = str(Path(args.output_dir) / out_name)
                save_binary_mask(pred_full, out_path)

    print(f"Wrote predictions for split='{args.split}' to: {args.output_dir}")
    print("Num images:", len(df), "Num masks:", len(df) * len(prompt_list))


if __name__ == "__main__":
    main()

