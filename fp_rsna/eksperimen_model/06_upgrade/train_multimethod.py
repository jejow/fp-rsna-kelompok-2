"""Run complementary bone-age models on the same locked RSNA split."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

import torch
import requests
from torch import nn
from torch.nn import functional as F
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4, vit_l_16
from functools import partial

import train_campaign as campaign
from plan_fp4 import Trial

sys.path.insert(0, str(campaign.HERE.parent))
from encoders import SkelexGrid, load_mae_encoder, skelex_weights

trainer = campaign.trainer
NativeNetwork = trainer.Network
NativeData = trainer.Data
native_loss = trainer.objective
ORDINAL = "ordinal-balanced"


def candidates():
    return (
        campaign.Arm(Trial("b4-regression",model="efficientnet_b4",size=448,init="ImageNet",batch=14),True,6),
        campaign.Arm(Trial("convnext-ordinal",model="convnext_tiny",size=448,init="ImageNet",
                           method=ORDINAL,batch=14),True,6),
        campaign.Arm(Trial("b4-distribution",model="efficientnet_b4",size=448,init="ImageNet",
                           method="distribution",batch=14),True,6),
        campaign.Arm(Trial("skelex-last2",model="skelex",size=224,init="SKELEX",batch=16),True,5),
    )


def uncapped_candidates():
    return (
        campaign.Arm(Trial("t02-bilinear448",init="Best-RSNA",method="bilinear",batch=20),True,4),
        campaign.Arm(Trial("b4-regression512",model="efficientnet_b4",size=512,init="ImageNet",batch=12),True,6),
        campaign.Arm(Trial("convnext-ordinal512",model="convnext_tiny",size=512,init="ImageNet",
                           method=ORDINAL,batch=12),True,6),
    )


class Network(NativeNetwork):
    def __init__(self, config, pretrained):
        method = "distribution" if config.method == ORDINAL else config.method
        if config.model == "efficientnet_b4":
            super().__init__(replace(config,model="efficientnet_b0",method=method),False)
            weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
            self.encoder = efficientnet_b4(weights=weights).features
            self.head[0] = nn.Linear(1792*9+8,128)
        elif config.model == "skelex":
            super().__init__(replace(config,model="efficientnet_b0",method=method),False)
            self.encoder = self.load_skelex(pretrained)
            self.head[0] = nn.Linear(1024*9+8,128)
        else:
            super().__init__(replace(config,method=method),pretrained)

    @staticmethod
    def load_skelex(pretrained):
        norm = partial(nn.LayerNorm,eps=1e-12)
        if pretrained:
            from safetensors.torch import load_file
            try:
                checkpoint=skelex_weights()
            except (requests.RequestException,OSError,ValueError) as error:
                raise campaign.CandidateUnavailable("SKELEX checkpoint unavailable") from error
            with torch.device("meta"):
                backbone = vit_l_16(weights=None,norm_layer=norm)
            load_mae_encoder(backbone,load_file(str(checkpoint),device="cpu"))
        else:
            backbone = vit_l_16(weights=None,norm_layer=norm)
            backbone.heads = nn.Identity()
        backbone.requires_grad_(False)
        for block in list(backbone.encoder.layers.children())[-2:]:
            block.requires_grad_(True)
        backbone.encoder.ln.requires_grad_(True)
        return SkelexGrid(backbone)


def age_weights(ages):
    bins=(ages/12).long().clamp(0,20)
    counts=torch.bincount(bins,minlength=21).float().clamp_min(1)
    weights=(counts.sum()/counts).pow(.25)
    return (weights/weights[bins].mean()).clamp(.7,2.0)


class Data(NativeData):
    def __init__(self):
        super().__init__()
        global group_weights
        group_weights=age_weights(self.age[self.train])


def objective(scores, auxiliary, targets, ages, centers, method):
    if method != ORDINAL:
        return native_loss(scores,auxiliary,targets,ages,centers,method)
    weights = group_weights[(ages/12).long().clamp(0,20)]
    regression = F.smooth_l1_loss(scores.float(),targets,beta=.24,reduction="none")
    probs = auxiliary.float().softmax(dim=-1)
    cumulative = probs.cumsum(dim=-1)[:,:-1]
    label = (-.5*((ages[:,None]-centers[None,:])/6.)**2).softmax(dim=-1)
    with torch.autocast(scores.device.type,enabled=False):
        ordinal = F.binary_cross_entropy(cumulative.clamp(1e-6,1-1e-6),
                                        label.cumsum(dim=-1)[:,:-1].clamp(0,1),reduction="none").mean(dim=1)
    return ((regression+.3*ordinal)*weights).sum()/weights.sum()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=("complementary","high-resolution"),default="complementary")
    parser.add_argument("--archive-link",type=Path)
    arguments=parser.parse_args()
    suite=arguments.suite
    campaign.ARCHIVE_LINK=arguments.archive_link
    if suite=="high-resolution":
        campaign.ARMS=uncapped_candidates()
        campaign.CAMPAIGN="rsna-uncapped-20261208"
        campaign.PROFILE="03"
        campaign.OUTPUT="hasil_tanpa_batas"
    else:
        campaign.ARMS=candidates()
        campaign.CAMPAIGN="rsna-complementary-20261208"
        campaign.PROFILE="02"
        campaign.OUTPUT="hasil_multimethod"
    trainer.Network=Network
    trainer.Data=Data
    trainer.objective=objective
    campaign.run()


if __name__=="__main__":
    main()
