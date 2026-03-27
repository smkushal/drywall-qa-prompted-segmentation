import argparse
from pathlib import Path

import cv2
import torch

from src.common.utils import ensure_dir, load_config, pick_device, save_binary_mask, slugify_prompt
from src.models.text_conditioned_unet import TextConditionedUNet


def preprocess_image(image_path: str, image_size: int):
    img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    h, w = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return tensor, (h, w)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/predictions")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()
    ensure_dir(args.output_dir)

    model = TextConditionedUNet(encoder_name=cfg["training"]["encoder_name"]).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    img_t, (h, w) = preprocess_image(args.image, cfg["training"]["image_size"])
    img_t = img_t.to(device)

    with torch.no_grad():
        logits = model(img_t, [args.prompt])
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
    pred_small = (prob > cfg["evaluation"]["threshold"]).astype("uint8")
    pred_full = cv2.resize(pred_small, (w, h), interpolation=cv2.INTER_NEAREST)

    image_id = Path(args.image).stem
    out_name = f"{image_id}__{slugify_prompt(args.prompt)}.png"
    out_path = str(Path(args.output_dir) / out_name)
    save_binary_mask(pred_full, out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
