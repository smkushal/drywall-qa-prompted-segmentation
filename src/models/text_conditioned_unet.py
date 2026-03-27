import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from transformers import CLIPTextModel, CLIPTokenizer


class TextConditionedUNet(nn.Module):
    def __init__(self, encoder_name: str = "resnet34", text_model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(text_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(text_model_name)
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        text_hidden = self.text_encoder.config.hidden_size
        self.text_to_scalar = nn.Sequential(
            nn.Linear(text_hidden, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=4,
            classes=1,
        )

    def encode_prompts(self, prompts: list[str], device: torch.device) -> torch.Tensor:
        tok = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=32,
        )
        tok = {k: v.to(device) for k, v in tok.items()}
        with torch.no_grad():
            out = self.text_encoder(**tok)
        pooled = out.last_hidden_state.mean(dim=1)
        scalar = self.text_to_scalar(pooled)
        return scalar

    def forward(self, image: torch.Tensor, prompts: list[str]) -> torch.Tensor:
        device = image.device
        b, _, h, w = image.shape
        scalar = self.encode_prompts(prompts, device)
        text_map = scalar.view(b, 1, 1, 1).expand(-1, -1, h, w)
        x = torch.cat([image, text_map], dim=1)
        logits = self.unet(x)
        return logits
