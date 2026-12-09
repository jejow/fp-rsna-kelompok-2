"""Frozen encoders and pixel transforms for the 224-pixel FP experiment."""
from functools import partial
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    ConvNeXt_Tiny_Weights, MobileNet_V3_Small_Weights, convnext_tiny,
    mobilenet_v3_small, vit_l_16,
)


SKELEX_REV = "368cae7b05cf649e6dbcddae9a7f00ea4b14bb8e"
SKELEX_HASH = "81cd6e9cf8da0c56d149a2e1a3668fdc6def2742b055f2696f97507332d69ef8"
WEIGHTS = {
    "mobile": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
    "convnext": "ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
    "skelex": f"skhoha/SKELEX@{SKELEX_REV}",
}
FEATURE_SHAPES = {"mobile": (96, 3, 3), "convnext": (768, 3, 3), "skelex": (1024, 3, 3)}


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_gray(gray, resolution=224):
    """Input N×224×224 uint8, after the fixed cohort preprocessing."""
    if gray.ndim != 3 or gray.shape[-2:] != (224, 224) or gray.dtype != torch.uint8:
        raise ValueError("Expected uint8 radiographs with shape (N, 224, 224)")
    values = gray[:, None].float().div_(255)
    if resolution != 224:
        values = F.interpolate(values, (resolution, resolution), mode="bilinear",
                               align_corners=False, antialias=True)
        values = F.interpolate(values, (224, 224), mode="bilinear",
                               align_corners=False, antialias=True)
    mean = values.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = values.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((values - mean) / std).contiguous(memory_format=torch.channels_last)


def skelex_weights():
    """Load the authors' general MSK checkpoint, verified against its LFS hash."""
    import requests
    path = Path(torch.hub.get_dir()) / "checkpoints" / f"skelex-{SKELEX_REV[:8]}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and file_hash(path) == SKELEX_HASH:
        return path
    url = f"https://huggingface.co/skhoha/SKELEX/resolve/{SKELEX_REV}/model.safetensors"
    temp = path.with_suffix(".part")
    for attempt in range(3):
        try:
            with requests.get(url, params={"download": "true", "attempt": attempt},
                              stream=True, timeout=(25, 120)) as response:
                response.raise_for_status()
                with temp.open("wb") as out:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        out.write(chunk)
            if file_hash(temp) != SKELEX_HASH:
                raise ValueError("SKELEX checksum mismatch")
            temp.replace(path)
            return path
        except (OSError, ValueError, requests.RequestException):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))


def load_mae_encoder(model, tensors):
    """Port HF ViT-MAE encoder Q/K/V to TorchVision's fused QKV, without its decoder."""
    dst = {
        "class_token": tensors["vit.embeddings.cls_token"],
        "encoder.pos_embedding": tensors["vit.embeddings.position_embeddings"],
    }
    for suffix in ("weight", "bias"):
        dst[f"conv_proj.{suffix}"] = tensors[f"vit.embeddings.patch_embeddings.projection.{suffix}"]
        dst[f"encoder.ln.{suffix}"] = tensors[f"vit.layernorm.{suffix}"]
    for i in range(len(model.encoder.layers)):
        src = f"vit.encoder.layer.{i}."
        dest = f"encoder.layers.encoder_layer_{i}."
        for suffix in ("weight", "bias"):
            for hf, tv in (("layernorm_before", "ln_1"), ("layernorm_after", "ln_2"),
                           ("attention.output.dense", "self_attention.out_proj"),
                           ("intermediate.dense", "mlp.0"), ("output.dense", "mlp.3")):
                dst[dest + tv + "." + suffix] = tensors[src + hf + "." + suffix]
            dst[dest + "self_attention.in_proj_" + suffix] = torch.cat([
                tensors[src + f"attention.attention.{key}.{suffix}"]
                for key in ("query", "key", "value")
            ])
    model.heads = nn.Identity()
    model.load_state_dict(dst, strict=True, assign=True)
    return model


class SkelexGrid(nn.Module):
    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, images):
        patches = self.vit.conv_proj(images).flatten(2).transpose(1, 2)
        cls = self.vit.class_token.expand(len(images), -1, -1)
        patches = self.vit.encoder(torch.cat((cls, patches), dim=1))[:, 1:]
        return patches.transpose(1, 2).reshape(len(images), 1024, 14, 14)


def encoder_for(name):
    if name == "mobile":
        module = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features[:-1]
    elif name == "convnext":
        module = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features
    elif name == "skelex":
        from safetensors.torch import load_file
        tensors = load_file(str(skelex_weights()), device="cpu")
        with torch.device("meta"):
            skeleton = vit_l_16(weights=None, norm_layer=partial(nn.LayerNorm, eps=1e-12))
        module = SkelexGrid(load_mae_encoder(skeleton, tensors))
    else:
        raise ValueError(name)
    return nn.Sequential(module, nn.AdaptiveAvgPool2d(3)).requires_grad_(False).eval()
