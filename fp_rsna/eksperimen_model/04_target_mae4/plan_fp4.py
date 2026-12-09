"""Predeclared candidates for the locked internal RSNA validation."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Trial:
    key: str
    model: str = "resnet50"
    size: int = 448
    init: str = "FP"
    method: str = "regression"
    clahe: bool = False
    batch: int = 32
    seed: int = 42

    def data(self):
        return asdict(self)


TRIALS = (
    Trial("R01", size=320), Trial("R02"),
    Trial("R03", clahe=True), Trial("R04b", method="distribution"),
    Trial("R05b", method="spatial"), Trial("R06", method="ranking"),
    Trial("R07", model="efficientnet_b0"),
    Trial("R08", model="efficientnet_b0", size=512, method="distribution", batch=24),
    Trial("R09", model="efficientnet_b3", init="ImageNet", batch=24),
)
FOLLOWUP = (
    Trial("R10", size=512, init="Best-RSNA", batch=24),
    Trial("R11", size=512, init="Best-RSNA", method="global_local", batch=24),
    Trial("R12", model="convnext_tiny", size=384, init="ImageNet", batch=24),
    Trial("R13", size=512, init="Best-RSNA", method="uncertainty", batch=24),
    Trial("R14", size=512, init="Best-RSNA", method="bilinear", batch=24),
    Trial("R15", size=512, init="Best-RSNA", method="hand_mask", batch=24),
)
SCREEN, PROMOTE, FINAL = 4, 14, 36
EXTEND = 18
TARGET = 4.0
RUN_ID = "fp-k2-mae4"
PROFILE = "Colab"
PATIENCE = 6
MIN_DELTA = .02
FOLLOWUP_DELTA = .05


def plateau(history, *, metric="mae"):
    """Count completed validations since the last cumulative improvement of at least MIN_DELTA months."""
    best = math.inf
    stale = 0
    for row in history:
        value = row[metric]
        if not math.isfinite(value):
            raise ValueError("Invalid validation MAE")
        if best - value >= MIN_DELTA:
            best = value
            stale = 0
        else:
            stale += 1
    return stale >= PATIENCE
