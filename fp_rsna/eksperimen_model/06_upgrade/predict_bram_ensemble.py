"""Reproduce the selected three-model ensemble from its archived checkpoints."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from predict_campaign import CampaignEstimator, guarded_input, radiograph_pixels
from bram_preprocessing import PIPELINE, standardize
from train_bram import BATCH, SIZE, BoneAgeConvNeXt, image_tensor
from train_campaign import metric_predictions, prepare_native, trainer
from train_regional_bram import corrected, correction_head, patch_features, whole_features


HERE = Path(__file__).resolve().parent
ENCODER_NAME = "preprocess_augment-fold1.pt"
HEAD_NAME = "regional_heads.pt"
MANIFEST = HERE.parents[2] / "docs" / "Release_Model_Terbaik.json"


class BramRegressor:
    def __init__(self, encoder_path, head_path, device="cpu"):
        self.device = torch.device(device)
        payload = torch.load(head_path, map_location="cpu", weights_only=True)
        if payload["version"] != 1 or payload["size"] != SIZE or payload["preprocessing"]["pipeline"] != PIPELINE:
            raise ValueError("Pipeline Bram pada checkpoint tidak cocok.")
        self.branch = payload["selected_branch"]
        if self.branch not in ("preprocess_augment", "global", "regional"):
            raise ValueError("Cabang inferensi Bram tidak dikenal.")
        self.mask = payload["preprocessing"]["mask_model"]
        self.atlas_sigma = payload["atlas_sigma"]
        self.weight = payload["bram_weight"]
        if not math.isfinite(self.weight) or not 0 < self.weight <= 1:
            raise ValueError("Bobot ensemble Bram tidak valid.")
        artifact = trainer.artifact(encoder_path)
        declared = payload["checkpoint"]
        if any(artifact[key] != declared[key] for key in ("bytes", "sha256")):
            raise ValueError("Checkpoint encoder Bram tidak cocok dengan kepala regresi.")
        self.model = BoneAgeConvNeXt(pretrained=False)
        self.model.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
        self.model.eval().to(self.device, memory_format=torch.channels_last)
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)
        if self.branch != "preprocess_augment":
            fitted = payload["heads"][self.branch]
            self.center, self.scale = (fitted[key].to(self.device) for key in ("center", "scale"))
            self.head = correction_head(self.center.numel()).to(self.device)
            self.head.load_state_dict(fitted["weights"])
            self.head.eval()

    @torch.inference_mode()
    def predict(self, guarded, sex):
        result = []
        for start in range(0, len(guarded), BATCH):
            block = slice(start, start + BATCH)
            standardized = np.stack([standardize(pixels, self.mask)[0] for pixels in guarded[block]])
            images = image_tensor(standardized, self.device)
            images = ((images - self.mean) / self.std).contiguous(memory_format=torch.channels_last)
            sexes = torch.as_tensor(sex[block], dtype=torch.long, device=self.device)
            features, base = whole_features(self.model, images, sexes)
            if self.branch == "regional":
                local = patch_features(self.model, standardized, self.mean, self.std)
                features = torch.cat((features, local), dim=1)
            if self.branch != "preprocess_augment":
                features = ((features - self.center) / self.scale).clamp(-8, 8)
                base = corrected(self.head, features, base)
            result.append(base.cpu().numpy())
        values = np.concatenate(result)
        if not np.isfinite(values).all():
            raise FloatingPointError("Prediksi Bram menghasilkan nilai non-finite.")
        return values

    def blend(self, campaign_predictions, bram_predictions):
        return ((1 - self.weight) * np.asarray(campaign_predictions, dtype=np.float64)
                + self.weight * np.asarray(bram_predictions, dtype=np.float64))


class BramCampaignEstimator:
    @classmethod
    def from_release(cls, directory, *, campaign=None, use_atlas=True):
        files = {
            "kandidat.zip": campaign or directory / "kandidat.zip",
            ENCODER_NAME: directory / ENCODER_NAME,
            HEAD_NAME: directory / HEAD_NAME,
        }
        expected = json.loads(MANIFEST.read_text(encoding="utf-8"))["checkpoints"]
        for name, path in files.items():
            actual = trainer.artifact(path)
            if any(actual[key] != expected[name][key] for key in ("bytes", "sha256")):
                raise ValueError(f"Ukuran atau SHA-256 {name} berbeda dari aset rilis.")
        return cls(files["kandidat.zip"], files[ENCODER_NAME], files[HEAD_NAME], use_atlas=use_atlas)

    def __init__(self, archive, encoder_path, head_path, device="cpu", *, use_atlas=True):
        self.bram = BramRegressor(encoder_path, head_path, device)
        self.campaign = CampaignEstimator(archive, device, atlas_sigma=self.bram.atlas_sigma)
        self.use_atlas = use_atlas
        if self.use_atlas and self.campaign.priors is None:
            raise ValueError("Arsip ensemble harus memuat prior atlas.")

    def predict(self, image, male):
        if male not in (0, 1):
            raise ValueError("Pilih jenis kelamin untuk menghitung estimasi.")
        pixels = radiograph_pixels(image)
        crop, audit = prepare_native.hand_view(pixels)
        sex = np.asarray([male], dtype=np.int64)
        campaign_view = guarded_input(pixels, crop, audit)
        bram_view = guarded_input(pixels, crop, audit, min_offset=None)
        continuous = self.bram.blend(self.campaign.predict_continuous(crop[None], campaign_view[None], sex),
                                    self.bram.predict(bram_view[None], sex))
        if self.use_atlas:
            continuous = metric_predictions(continuous, sex, self.campaign.priors, sigma=self.bram.atlas_sigma)
        return float(continuous[0])
