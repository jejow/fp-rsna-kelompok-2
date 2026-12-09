"""Controlled ConvNeXt-V2 regression and feature-ranking ablation for RSNA."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import train_campaign as campaign
from plan_fp4 import Trial

trainer = campaign.trainer
BASE_LOSS = trainer.objective
MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"


class Network(nn.Module):
    def __init__(self, config, pretrained):
        super().__init__()
        import timm

        try:
            self.encoder = timm.create_model(MODEL, pretrained=pretrained, num_classes=0, global_pool="")
        except (OSError, RuntimeError) as error:
            raise campaign.CandidateUnavailable(f"Could not initialize {MODEL}") from error
        channels = self.encoder.num_features
        self.sex = nn.Embedding(2, 8)
        self.head = nn.Sequential(nn.Linear(channels * 9 + 8, 128), nn.LayerNorm(128),
                                  nn.SiLU(), nn.Dropout(.2), nn.Linear(128, 1))
        self.projector = nn.Linear(channels * 9, 128) if config.method == "rnc" else None

    def forward(self, images, sex):
        features = self.encoder.forward_features(images)
        grid = F.adaptive_avg_pool2d(features, 3).flatten(1)
        prediction = self.head(torch.cat((grid, self.sex(sex)), dim=1)).flatten()
        embedding = self.projector(grid) if self.projector is not None else None
        return prediction, embedding


def rank_loss(embedding, ages, temperature=.2):
    """Single-view batch adaptation of Rank-N-Contrast with all off-diagonal pairs."""
    if len(ages) < 3:
        return embedding.float().sum() * 0.
    with torch.autocast(embedding.device.type, enabled=False):
        z = F.normalize(embedding.float(), dim=1)
        logits = -torch.cdist(z, z) / temperature
        gap = (ages[:, None] - ages).abs()
        off_diag = ~torch.eye(len(ages), dtype=torch.bool, device=ages.device)
        eligible = (gap[:, None, :] >= gap[:, :, None]) & off_diag[:, None, :]
        denominator = logits[:, None, :].masked_fill(~eligible, -torch.inf).logsumexp(dim=2)
        return (denominator - logits)[off_diag].mean()


def objective(pred, aux, target, ages, centers, method):
    regression = BASE_LOSS(pred, None, target, ages, centers, "regression")
    if method == "rnc":
        return regression + .03 * rank_loss(aux, ages)
    return regression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-link", required=True, type=Path)
    args = parser.parse_args()
    campaign.ARCHIVE_LINK = args.archive_link
    campaign.ARMS = (
        campaign.Arm(Trial("v2-regression",model="convnextv2_tiny",size=448,
                           init="ImageNet",batch=16),True,6),
        campaign.Arm(Trial("v2-rnc",model="convnextv2_tiny",size=448,
                           init="ImageNet",method="rnc",batch=16),True,6),
    )
    campaign.CAMPAIGN = "rsna-v2-ranking-20261208"
    campaign.PROFILE = "04"
    campaign.OUTPUT = "hasil_v2_ranking"
    trainer.Network = Network
    trainer.objective = objective
    campaign.run()


if __name__ == "__main__":
    main()
