import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def slugify_prompt(prompt: str) -> str:
    return prompt.lower().strip().replace(" ", "_").replace("/", "_")


def save_binary_mask(mask: np.ndarray, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    from PIL import Image

    Image.fromarray(mask_u8, mode="L").save(output_path)
