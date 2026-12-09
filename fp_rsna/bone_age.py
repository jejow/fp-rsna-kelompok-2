from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


IMAGE_SIZE = 224
CHANNEL_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
CHANNEL_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def preprocess(image):
    if image.mode.startswith("I;16") or image.mode in {"I", "F"}:
        values = np.asarray(image, dtype=np.float32)
        low, high = np.percentile(values, [0.5, 99.5])
        if high > low:
            pixels = ((values - low) * (255.0 / (high - low))).clip(0, 255)
        else:
            pixels = np.zeros_like(values)
        image = Image.fromarray(pixels.astype(np.uint8))
    else:
        image = image.convert("L")

    resized = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    adjusted = ImageOps.autocontrast(resized, cutoff=0.5)
    gray = torch.from_numpy(np.array(adjusted, dtype=np.uint8, copy=True)).float().div_(255)
    return (gray.unsqueeze(0) - CHANNEL_MEAN) / CHANNEL_STD


class BoneAgeCNN(nn.Module):
    def __init__(self, use_sex, pretrained=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.encoder = backbone.features[:-1]
        self.encoder.requires_grad_(False)
        self.projection = backbone.features[-1]
        self.sex_embedding = nn.Embedding(2, 8) if use_sex else None
        inputs = 576 * 3 * 3 + (8 if use_sex else 0)
        self.regressor = nn.Sequential(
            nn.Linear(inputs, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def encode(self, images):
        activations = self.encoder(images)
        return F.adaptive_avg_pool2d(activations, (3, 3))

    def regress(self, features, male=None):
        values = self.projection(features).flatten(1)
        if self.sex_embedding is not None:
            if male is None:
                raise ValueError("Pilih metadata jenis kelamin untuk model ini.")
            values = torch.cat((values, self.sex_embedding(male.long())), dim=1)
        return self.regressor(values).squeeze(1)

    def forward(self, images, male=None):
        return self.regress(self.encode(images), male)


def denormalize(normalized, age_mean, age_std):
    return (normalized.float() * age_std + age_mean).clamp_min(0)


def load_estimator(checkpoint_path):
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    if payload["image_size"] != IMAGE_SIZE:
        raise ValueError("Resolusi pada checkpoint tidak sesuai dengan model.")
    model = BoneAgeCNN(use_sex=payload["use_sex"])
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


@torch.inference_mode()
def predict_image(model, payload, image, male=None):
    image_batch = preprocess(image).unsqueeze(0)
    sex_batch = None if male is None else torch.tensor([int(male)], dtype=torch.long)
    normalized = model(image_batch, sex_batch)
    return float(denormalize(normalized, payload["age_mean"], payload["age_std"]).item())
