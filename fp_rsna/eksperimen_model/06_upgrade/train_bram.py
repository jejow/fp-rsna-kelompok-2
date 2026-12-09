"""Run a Bram-style ConvNeXt ablation and five-fold ensemble on the FP RSNA split."""
import argparse
import hashlib
from itertools import count
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from train_visual_analogs import BASELINE_SHA, load_inputs, summarize
from train_campaign import report, trainer
from bram_preprocessing import prepare_standardized
import bram_checkpoint
from plan_fp4 import MIN_DELTA, PATIENCE, plateau

HERE = Path(__file__).resolve().parent
RECIPES = ("preprocess_augment", "control", "preprocess")
N_FOLDS = 5
SEED = 42
SIZE = 448
BATCH = 16
LR = 1e-4
WEIGHT_DECAY = 1e-3
AGE_MEAN = 120.
AGE_SCALE = 60.
TARGET = 4.


class BoneAgeConvNeXt(nn.Module):
    def __init__(self, *, pretrained):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = convnext_tiny(weights=weights)
        self.features = backbone.features
        self.pool = nn.Sequential(backbone.avgpool, backbone.classifier[0], nn.Flatten(1))
        self.sex = nn.Embedding(2, 8)
        self.readout = nn.Sequential(nn.Dropout(.1), nn.Linear(776, 1))

    def forward(self, images, sex):
        visual = self.pool(self.features(images))
        return self.readout(torch.cat((visual, self.sex(sex)), dim=1)).flatten()


def make_folds(frame):
    rng = np.random.default_rng(SEED)
    train = frame.loc[frame.partition.eq("train")]
    folds = [[] for _ in range(N_FOLDS)]
    offset = 0
    for _, group in train.groupby([train.bone_age_months // 12, "male"], sort=True):
        for pos, row in enumerate(rng.permutation(group.index)):
            folds[(offset + pos) % N_FOLDS].append(int(row))
        offset = (offset + len(group)) % N_FOLDS
    return tuple(np.asarray(sorted(fold), dtype=np.int64) for fold in folds)


def augment(images):
    """Apply Deeplasia-style geometric and gamma changes to the cropped hands."""
    n = len(images)
    params = torch.rand((n, 10), device=images.device)
    angle = (params[:, 0] - .5) * (60 * math.pi / 180)
    shear = torch.tan((params[:, 1] - .5) * (20 * math.pi / 180))
    scale = .8 + .4 * params[:, 2]
    flip = torch.where(params[:, 3] < .5, -1., 1.)
    c, s = angle.cos() * scale, angle.sin() * scale
    dx, dy = (params[:, 4] - .5) * .4, (params[:, 5] - .5) * .4
    matrix = torch.stack((flip * c, shear * c - s, dx, flip * s, shear * s + c, dy), dim=1)
    grid = F.affine_grid(matrix.reshape(n, 2, 3), images.shape, align_corners=False)
    transformed = F.grid_sample(images, grid, align_corners=False)
    gamma = (.7 + .6 * params[:, 6]).reshape(n, 1, 1, 1)
    exposure = (.75 + .5 * params[:, 7]).reshape(n, 1, 1, 1)
    contrast = (.75 + .5 * params[:, 8]).reshape(n, 1, 1, 1)
    variation = ((transformed.pow(gamma) - .5) * contrast + .5) * exposure
    variation = variation.clamp(0, 1) * (transformed > 0)
    sharpen = params[:, 9].reshape(n, 1, 1, 1) < .2
    high_frequency = variation - F.avg_pool2d(variation, 3, stride=1, padding=1)
    return torch.where(sharpen, (variation + .5 * high_frequency).clamp(0, 1), variation)


def image_tensor(pixels, device):
    images = torch.from_numpy(pixels).to(device).unsqueeze(1).float().div_(255)
    return F.interpolate(images, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)


class Images:
    def __init__(self, frame, control, standardized, device):
        self.control = control
        self.standardized = standardized
        self.device = device
        self.sex = torch.tensor(frame.male.to_numpy(), device=device, dtype=torch.long)
        self.age = frame.bone_age_months.to_numpy(dtype=np.float64)
        self.targets = torch.tensor((self.age - AGE_MEAN) / AGE_SCALE, device=device, dtype=torch.float32)
        self.mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)

    def batch(self, ids, recipe, *, training=False):
        source = self.control if recipe == "control" else self.standardized
        images = image_tensor(source[ids], self.device)
        if training and recipe == "preprocess_augment":
            images = augment(images)
        return ((images - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


def scores(model, images, sex, amp):
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=amp):
        prediction = model(images, sex)
    if amp and not torch.isfinite(prediction).all():
        prediction = model(images.float(), sex)
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("ConvNeXt produced non-finite ages in FP32")
    return prediction.float()


@torch.inference_mode()
def predict(model, data, recipe, ids):
    model.eval()
    values = []
    for start in range(0, len(ids), BATCH):
        block = ids[start:start + BATCH]
        scores_ = scores(model, data.batch(block, recipe), data.sex[block], data.device.type == "cuda")
        values.append((scores_ * AGE_SCALE + AGE_MEAN).clamp(0, 240).cpu().numpy())
    return np.concatenate(values)


def fit_fold(data, recipe, folds, fold, work, epoch_offset):
    key = f"{recipe}-fold{fold + 1}"
    checkpoint = work / f"{key}.pt"
    journal = work / f"{key}.json"
    if checkpoint.is_file() and journal.is_file():
        result = trainer.read(journal)
        if result["checkpoint"] == trainer.artifact(checkpoint):
            return result, checkpoint

    fit = np.concatenate([ids for i, ids in enumerate(folds) if i != fold])
    dev = folds[fold]
    data_meta = trainer.read(work / "data_ready.json")
    preprocessing = trainer.read(work / "bram_preprocessing.json")
    signature = dict(version=1, recipe=recipe, fold=fold + 1, seed=SEED + fold,
                     train_sha=data_meta["train_sha"], val_sha=data_meta["val_sha"],
                     pixel_pipeline=data_meta["pipeline"], batch=BATCH, size=SIZE,
                     preprocessor=preprocessing["pipeline"], mask_model=preprocessing["mask_model"],
                     fit_sha=hashlib.sha256(fit.astype("<i8", copy=False).tobytes()).hexdigest(),
                     dev_sha=hashlib.sha256(dev.astype("<i8", copy=False).tobytes()).hexdigest(),
                     lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE, min_delta=MIN_DELTA)
    saved = bram_checkpoint.load_active(work, key, signature)
    rng = np.random.default_rng(SEED + fold)
    torch.manual_seed(SEED + fold)
    amp = data.device.type == "cuda"
    model = BoneAgeConvNeXt(pretrained=saved is None).to(data.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=.5, patience=2, threshold=MIN_DELTA,
        threshold_mode="abs", min_lr=5e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    batches = math.ceil(len(fit) / BATCH)
    history = []
    best_mae = math.inf
    best_epoch = 0
    print(f"Training {key}, fitting {len(fit)}, validating {len(dev)}", flush=True)
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history, best_mae, best_epoch = saved["history"], saved["best_mae"], saved["best_epoch"]
        trainer.save_model(checkpoint, saved["best_weights"])
        rng.bit_generator.state = saved["numpy_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if amp:
            torch.cuda.set_rng_state(saved["cuda_rng"], data.device)
        del saved
        for row in history:
            print(f"{key} epoch {row['epoch']} development MAE {row['mae']:.5f}", flush=True)
        print(f"Continuing {key} after epoch {len(history)}", flush=True)
    for epoch in count(len(history) + 1):
        model.train()
        order = rng.permutation(fit)
        for batch in range(batches):
            ids = order[batch * BATCH:(batch + 1) * BATCH]
            images = data.batch(ids, recipe, training=True)
            optimizer.zero_grad(set_to_none=True)
            pred = scores(model, images, data.sex[ids], amp)
            loss = F.l1_loss(pred, data.targets[ids])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not amp)
            scaler.step(optimizer)
            scaler.update()
            if batch == 0 or (batch + 1) % 32 == 0 or batch + 1 == batches:
                report(phase="training", epoch=epoch_offset + epoch, batch=batch + 1, batches=batches)

        report(phase="validating", epoch=epoch_offset + epoch, batch=batches, batches=batches)
        predictions = predict(model, data, recipe, dev)
        score = float(np.abs(predictions - data.age[dev]).mean())
        history.append(dict(epoch=epoch, mae=score, lr=optimizer.param_groups[0]["lr"]))
        print(f"{key} epoch {epoch} development MAE {score:.5f}", flush=True)
        scheduler.step(score)
        if score < best_mae:
            best_mae, best_epoch = score, epoch
            state = {name: value.detach().to(device="cpu", dtype=torch.float16)
                     for name, value in model.state_dict().items()}
            trainer.save_model(checkpoint, state)
        if plateau(history):
            break
        if epoch % bram_checkpoint.INTERVAL == 0:
            bram_checkpoint.save_active(work, key, epoch, dict(
                signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), history=history,
                best_mae=best_mae, best_epoch=best_epoch,
                best_weights=torch.load(checkpoint, map_location="cpu", weights_only=True),
                numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(data.device) if amp else None,
            ))
    result = dict(recipe=recipe, fold=fold + 1, seed=SEED + fold, train_n=len(fit), dev_n=len(dev),
                  best_mae=best_mae, best_epoch=best_epoch, history=history,
                  checkpoint=trainer.artifact(checkpoint))
    trainer.save_json(journal, result)
    return result, checkpoint


def restore_folds(source, data_root, frame, work):
    """Restore compatible completed folds and return the preprocessing they used."""
    index = trainer.read(source / "snapshot.json")
    current = trainer.read(data_root / "data_ready.json")
    original = trainer.read(source / "data_ready.json")
    keys = ("source", "archive_bytes", "train_sha", "val_sha", "train", "internal", "pipeline")
    if any(original[key] != current[key] for key in keys):
        raise ValueError("Resume data does not match the locked RSNA split")
    folds = make_folds(frame)
    total = sum(map(len, folds))
    completed = []
    for key, size in index["folds"].items():
        recipe, separator, number = key.rpartition("-fold")
        if not separator or recipe not in RECIPES or number not in map(str, range(1, N_FOLDS + 1)):
            raise ValueError(f"Invalid fold name in resume package: {key}")
        fold = int(number) - 1
        journal = trainer.read(source / f"{key}.json")
        weights = source / f"{key}.pt"
        expected = (recipe, fold + 1, SEED + fold, total - len(folds[fold]), len(folds[fold]))
        actual = tuple(journal[field] for field in ("recipe", "fold", "seed", "train_n", "dev_n"))
        if not journal["history"] or actual != expected:
            raise ValueError(f"Incompatible training split or settings for {key}")
        desc = trainer.artifact(weights)
        if size != desc["bytes"] or journal["checkpoint"] != desc:
            raise ValueError(f"Invalid checkpoint digest for {key}")
        completed.append((key, journal, weights))
    if not completed and bram_checkpoint.read_marker(source) is None:
        raise ValueError("Resume package contains no recoverable folds")
    for key, journal, weights in completed:
        target = work / weights.name
        temporary = target.with_suffix(".part")
        shutil.copyfile(weights, temporary)
        temporary.replace(target)
        trainer.save_json(work / f"{key}.json", journal)
        print(f"Restored {key}, fitting {journal['train_n']}, validating {journal['dev_n']}", flush=True)
        for row in journal["history"]:
            print(f"{key} epoch {row['epoch']} development MAE {row['mae']:.5f}", flush=True)
    bram_checkpoint.copy_active(source, work)
    return trainer.read(source / "bram_preprocessing.json")


def publish_completed_folds(work, completed):
    artifacts = []
    sizes = {}
    for name in ("data_ready.json", "bram_preprocessing.json"):
        artifacts.append({"path": name, **trainer.artifact(work / name)})
    for item in completed:
        key = f"{item['recipe']}-fold{item['fold']}"
        checkpoint = item["checkpoint"]
        sizes[key] = checkpoint["bytes"]
        artifacts.extend(({"path": checkpoint["file"], **checkpoint},
                          {"path": f"{key}.json", **trainer.artifact(work / f"{key}.json")}))
    trainer.save_json(work / "snapshot.json", {"folds": sizes, "artifacts": artifacts})


def compare(frame, data, baseline, metadata, work, output):
    folds = make_folds(frame)
    holdout = np.flatnonzero(frame.partition.eq("internal"))
    valid = frame.iloc[holdout][["case_id", "bone_age_months", "male"]].reset_index(drop=True)
    reference = baseline.set_index("case_id", verify_integrity=True).loc[valid.case_id]
    actual = data.age[holdout]
    if (len(baseline) != len(valid) or not np.array_equal(reference.actual, actual)
            or not np.array_equal(reference.male, valid.male)):
        raise ValueError("T02 baseline no longer matches the locked cases")
    valid["t02_atlas"] = reference.t02_atlas.to_numpy()
    baseline_error = np.abs(valid.t02_atlas.to_numpy() - actual)

    epoch = 0
    stages, paths = {}, {}
    completed = []
    for recipe in RECIPES:
        info, path = fit_fold(data, recipe, folds, 0, work, epoch)
        stages[recipe], paths[recipe] = info, path
        completed.append(info)
        publish_completed_folds(work, completed)
        epoch += len(info["history"])
    selected = min(stages, key=lambda recipe: stages[recipe]["best_mae"])
    print(f"Development-selected ensemble recipe: {selected}", flush=True)
    members = [stages[selected]]
    member_paths = [paths[selected]]
    for fold in range(1, N_FOLDS):
        info, path = fit_fold(data, selected, folds, fold, work, epoch)
        members.append(info)
        member_paths.append(path)
        completed.append(info)
        publish_completed_folds(work, completed)
        epoch += len(info["history"])

    report(phase="validating", epoch=epoch + 1)
    model = BoneAgeConvNeXt(pretrained=False).to(data.device, memory_format=torch.channels_last)
    states = []
    gathered = []
    for recipe, path in paths.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        values = predict(model, data, recipe, holdout)
        valid[recipe] = values
        if recipe == selected:
            states.append(state)
            gathered.append(values)
    for i, path in enumerate(member_paths[1:], 2):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        predictions = predict(model, data, selected, holdout)
        valid[f"ensemble_fold{i}"] = predictions
        states.append(state)
        gathered.append(predictions)
    valid["ensemble"] = np.stack(gathered).astype(np.float64).mean(axis=0)
    variants = (*RECIPES, "ensemble", "t02_atlas")
    metrics = {key: summarize(valid[key].to_numpy(dtype=np.float64), actual, baseline_error) for key in variants}
    result = dict(
        gpu=torch.cuda.get_device_name(data.device) if data.device.type == "cuda" else "CPU",
        model="ConvNeXt-Tiny ImageNet-1K V1", size=SIZE, batch=BATCH, seed=SEED, loss="L1",
        lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE, min_delta_months=MIN_DELTA,
        fold_sizes=[len(fold) for fold in folds], preprocessing=metadata,
        ablation=stages, ensemble_recipe=selected, ensemble_members=members,
        metrics=metrics, locked_validation_n=len(holdout),
        target_strict=TARGET, target_met=metrics["ensemble"]["mae"] < TARGET,
    )
    output.mkdir(parents=True, exist_ok=True)
    valid.to_csv(output / "prediksi.csv.gz", index=False)
    trainer.save_model(output / "model_ensemble.pt",
                       dict(model="convnext_tiny", recipe=selected, size=SIZE,
                            age_mean=AGE_MEAN, age_scale=AGE_SCALE,
                            preprocessing=metadata, members=states))
    trainer.save_json(output / "metrik.json", result)
    mae = {key: value["mae"] for key, value in metrics.items()}
    report(epoch=epoch + 1, value=mae["ensemble"], metrics=mae)
    print("BRAM_ABLATION_COMPLETE", json.dumps(mae), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-link", type=Path)
    parser.add_argument("--resume-dir", type=Path, help="Verified completed folds with their RSNA preprocessing metadata.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/rsna-bram-fp"))
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE / "hasil_bram")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU diperlukan")
    torch.set_num_threads(4)
    baseline_path = HERE / "hasil/pilot/pembanding_t02.csv.gz"
    if trainer.artifact(baseline_path)["sha256"] != BASELINE_SHA:
        raise ValueError("Invalid historical baseline digest")
    root = args.work_dir
    work = args.checkpoint_dir or root / "checkpoints"
    work.mkdir(parents=True, exist_ok=True)
    data_root = root / "data"
    frame, control, guarded = load_inputs(data_root, args.archive_link)
    previous = restore_folds(args.resume_dir, data_root, frame, work) if args.resume_dir is not None else None
    prepared, metadata = prepare_standardized(data_root, frame, control, previous=previous)
    metadata["guarded_count"] = guarded
    trainer.save_json(work / "data_ready.json", trainer.read(data_root / "data_ready.json"))
    trainer.save_json(work / "bram_preprocessing.json", metadata)
    if not (work / "snapshot.json").is_file():
        publish_completed_folds(work, [])
    data = Images(frame, control, prepared, torch.device("cuda"))
    compare(frame, data, pd.read_csv(baseline_path), metadata, work, args.output_dir)


if __name__ == "__main__":
    main()
