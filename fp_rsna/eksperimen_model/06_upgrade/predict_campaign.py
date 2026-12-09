"""Inference from a completed RSNA fine-tuning campaign archive."""
import io
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch

from train_campaign import metric_predictions, prepare_native, use_full_view
from benchmark_inputs import full_view
from evaluate_final import Predictor


HERE = Path(__file__).resolve().parent


def default_campaign_archive():
    candidates = [HERE / "hasil_training" / "kandidat.zip"]
    if registry := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(registry) / "FP-K2-Training/proyek-colab/rsna-upgrade/runs"
                          / "rsna-finetune-campaign/artifacts/fp_rsna/eksperimen_model"
                          / "06_upgrade/hasil_training/kandidat.zip")
    return next((path for path in candidates if path.is_file()), candidates[0])


def radiograph_pixels(image):
    pixels = np.asarray(image)
    if pixels.ndim != 2 or image.mode == "P":
        pixels = np.asarray(image.convert("L"))
    if pixels.dtype not in (np.uint8, np.uint16):
        pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    if pixels.size == 0 or not np.isfinite(pixels).all() or pixels.min() == pixels.max():
        raise ValueError("Citra harus berisi rontgen dengan intensitas yang bervariasi.")
    return pixels


def guarded_input(pixels, crop, audit, *, min_offset=.125):
    width, height, x, y, x2, y2, _, inverted = audit
    if use_full_view(width, height, x, y, x2, y2, min_offset=min_offset):
        return full_view(pixels, bool(inverted))
    return crop


class CampaignEstimator:
    def __init__(self, path, device="cpu", *, atlas_sigma=8.):
        if not math.isfinite(atlas_sigma) or atlas_sigma <= 0:
            raise ValueError("Sigma atlas harus positif dan terbatas.")
        self.atlas_sigma = atlas_sigma
        self.members = []
        self.priors = None
        with ZipFile(path) as archive:
            summary = json.loads(archive.read("kampanye.json"))
            selected = summary["best"]
            arms, epochs = selected["arms"], selected["epochs"]
            if not summary["finished"] or not arms or len(set(arms)) != len(arms) or len(arms) != len(epochs):
                raise ValueError("Arsip kampanye perlu memuat hasil evaluasi lengkap.")
            for key, epoch in zip(arms, epochs, strict=True):
                if not re.fullmatch(r"[a-z0-9_-]+", key):
                    raise ValueError("Nama kandidat tidak valid.")
                with io.BytesIO(archive.read(key + ".pt")) as stream:
                    checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
                member = Predictor.from_checkpoint(checkpoint, torch.device(device))
                if member.cfg.key != key or member.epoch != epoch:
                    raise ValueError(f"Checkpoint tidak cocok dengan hasil kandidat {key}.")
                self.members.append((member, bool(checkpoint["guarded"])))
            if selected["atlas"]:
                priors = np.asarray(json.loads(archive.read("atlas_prior.json")), dtype=np.float64)
                if (priors.shape != (2, 241) or not np.isfinite(priors).all()
                        or np.any(priors < 0) or np.any(priors.sum(axis=1) <= 0)):
                    raise ValueError("Prior atlas dalam arsip tidak valid.")
                self.priors = priors

    def predict_continuous(self, crops, guarded_views, sex):
        parts = [member.predict(guarded_views if guarded else crops, sex)
                 for member, guarded in self.members]
        return np.mean(parts, axis=0, dtype=np.float64)

    def predict(self, image, male):
        if male not in (0, 1):
            raise ValueError("Pilih jenis kelamin untuk menghitung estimasi.")
        pixels = radiograph_pixels(image)
        crop, audit = prepare_native.hand_view(pixels)
        guarded = guarded_input(pixels, crop, audit)
        sex = np.asarray([male], dtype=np.int64)
        continuous = self.predict_continuous(crop[None], guarded[None], sex)
        prediction = (continuous if self.priors is None else
                      metric_predictions(continuous, sex, self.priors, sigma=self.atlas_sigma))
        return float(prediction[0])
