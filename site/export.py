"""Export the checksum-verified FP release and original preprocessing for GitHub Pages."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

SITE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--source", type=Path, default=SITE.parent)
parser.add_argument("--sample", type=Path)
args = parser.parse_args()
source = args.source.resolve() / "fp_rsna/eksperimen_model"
upgrade = source / "06_upgrade"
sys.path.insert(0, str(upgrade))
from predict_bram_ensemble import BramCampaignEstimator, default_release_assets
from train_bram import AGE_MEAN, AGE_SCALE
from train_regional_bram import corrected


class InputModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        if size == 512:
            self.resize = None
        else:
            basis = torch.eye(512).reshape(512, 1, 1, 512)
            kernel = F.interpolate(basis, (1, size), mode="bilinear", align_corners=False, antialias=True)
            self.register_buffer("resize", kernel.reshape(512, size).contiguous())

    def input(self, gray):
        x = gray / 255
        if self.resize is not None:
            x = (self.resize.T @ x) @ self.resize
        return (x - self.mean) / self.std


class Campaign(InputModel):
    def __init__(self, member):
        super().__init__(member.cfg.size)
        self.network = member.net
        self.mu, self.sd = member.mu, member.sd

    def forward(self, gray, sex):
        x = self.input(gray)
        left, _ = self.network(x, sex)
        right, _ = self.network(x.flip([-1]), sex)
        return ((left * self.sd + self.mu + right * self.sd + self.mu) * .5).clamp_min(0)


class Bram(InputModel):
    def __init__(self, member):
        super().__init__(448)
        if member.branch != "global":
            raise ValueError("Rilis harus memakai kepala global.")
        self.network, self.head = member.model, member.head
        self.register_buffer("center", member.center)
        self.register_buffer("scale", member.scale)

    def forward(self, gray, sex):
        visual = self.network.pool(self.network.features(self.input(gray)))
        base = self.network.readout(torch.cat((visual, self.network.sex(sex)), dim=1)).flatten()
        base = (base * AGE_SCALE + AGE_MEAN).clamp(0, 240)
        features = torch.cat((visual, sex.float().unsqueeze(1)), dim=1)
        return corrected(self.head, ((features - self.center) / self.scale).clamp(-8, 8), base)


def functions(path, *names):
    """Select existing inference-only functions. They depend only on OpenCV and NumPy."""
    text = path.read_text(encoding="utf-8")
    found = {node.name: ast.get_source_segment(text, node) for node in ast.parse(text).body
             if isinstance(node, ast.FunctionDef)}
    return [found[name] for name in names]


original_pool = F.adaptive_avg_pool2d


def export_pool(x, output_size):
    if output_size != 3:
        return original_pool(x, output_size)
    h, w = map(int, x.shape[-2:])
    rows = []
    for y in range(3):
        cells = [x[..., y*h//3:((y+1)*h+2)//3, i*w//3:((i+1)*w+2)//3]
                 .mean(dim=(-2,-1), keepdim=True) for i in range(3)]
        rows.append(torch.cat(cells, dim=-1))
    return torch.cat(rows, dim=-2)


out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
models = out / "models"
models.mkdir(exist_ok=True)
torch.set_num_threads(2)
estimator = BramCampaignEstimator.from_release(*default_release_assets(), "cpu")
prepare = source / "04_target_mae4"
preprocessing = ["import cv2\nimport numpy as np\nimport math\nimport io\nfrom PIL import Image",
    "SIDE = 96\n_Y, _X = np.mgrid[-1:1:complex(SIDE), -1:1:complex(SIDE)].astype(np.float32)",
    *functions(prepare / "hand_mask.py", "features", "infer_small", "suppress_background"),
    *functions(prepare / "prepare_native.py", "hand_view"),
    *functions(upgrade / "benchmark_inputs.py", "full_view"),
    *functions(upgrade / "train_campaign.py", "use_full_view"),
    *functions(upgrade / "predict_campaign.py", "radiograph_pixels", "guarded_input"),
    (SITE / "preprocess.py").read_text(encoding="utf-8"),
]
preprocessing += [
    "BRAM_SIDE = 512",
    *(re.sub(r"(?<!\.)\bSIDE\b", "BRAM_SIDE", body) for body in
      functions(upgrade / "bram_preprocessing.py", "threshold_mask", "align_and_equalize", "standardize")),
]
(out / "preprocess.py").write_text("\n\n".join(preprocessing), encoding="utf-8")

sample = args.sample or args.source / "fp_rsna/hasil/examples/contoh_2.png"
shutil.copyfile(sample, out / "contoh.png")
sample_metadata = json.loads((sample.parent / "examples.json").read_text(encoding="utf-8"))
example = next(row for row in sample_metadata if row["file"] == sample.name)
def mask_parameters(mask):
    return {key:mask[key] for key in ("coef","bias")} if mask is not None else None


configuration = {"bram_mask": mask_parameters(estimator.bram.mask), "campaign": [
    {"guarded": guarded, "mask": mask_parameters(member.mask_model), "clahe": member.contrast is not None}
    for member,guarded in estimator.campaign.members
], "sample": {"sex": int(example["male"]), "reference": example["reference_months"]}, "models": []}
namespace = {}
exec((out / "preprocess.py").read_text(encoding="utf-8"), namespace)
gray = namespace["prepare"](sample.read_bytes(), configuration)
sex = torch.tensor([configuration["sample"]["sex"]], dtype=torch.long)
expected = []
predictors = [Campaign(member) for member, _ in estimator.campaign.members] + [Bram(estimator.bram)]
for index, (name, module, view) in enumerate(zip(
    ["ResNet50", "ConvNeXt-Tiny", "Bram"], predictors, gray[:3], strict=True
)):
    module.eval()
    tensor = torch.from_numpy(view.copy()).reshape(1, 1, 512, 512).float()
    artifact = models / f"{index}.onnx"
    with torch.inference_mode():
        with patch.object(F, "adaptive_avg_pool2d", export_pool):
            torch.onnx.export(module, (tensor, sex), str(artifact), input_names=["image", "sex"],
                              output_names=["age"], opset_version=17, dynamo=False)
        reference = float(module(tensor, sex).item())
    onnx.checker.check_model(str(artifact))
    session = ort.InferenceSession(str(artifact), providers=["CPUExecutionProvider"])
    actual = float(session.run(None, {"image":tensor.numpy(), "sex":sex.numpy()})[0].item())
    assert abs(actual-reference)<.02, (name, actual, reference)
    expected.append(actual)
    parts = []
    with artifact.open("rb") as stream:
        while chunk := stream.read(48*1024*1024):
            part = f"models/{index}-{len(parts)}.bin"
            (out / part).write_bytes(chunk)
            parts.append({"url":part,"bytes":len(chunk),"sha256":hashlib.sha256(chunk).hexdigest()})
    artifact.unlink()
    configuration["models"].append({"name":name,"parts":parts})
    print(name, "ONNX", actual, "native wrapper", reference, flush=True)
    del session

with Image.open(sample) as image:
    real = estimator.predict(image, int(sex.item()))
assert abs(real - np.mean(expected)) < .05, (real,expected)
configuration["sample"]["expected"] = real
(out / "config.json").write_text(json.dumps(configuration, allow_nan=False), encoding="utf-8")
for file in ("index.html","app.js","worker.js","style.css"):
    shutil.copyfile(SITE / file, out / file)
(out / ".nojekyll").touch()
print("Release sample prediction verified", real, flush=True)
