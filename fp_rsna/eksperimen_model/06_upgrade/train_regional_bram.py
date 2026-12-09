"""Compare whole-hand and enlarged regional views on the locked FP split."""
import argparse
import hashlib
from itertools import count
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn

from train_campaign import metric_predictions, report, trainer
from atlas_prior import age_prior, delta_ci
from bram_preprocessing import prepare_standardized
from plan_fp4 import MIN_DELTA, PATIENCE, plateau
from train_bram import AGE_MEAN, AGE_SCALE, BATCH, SIZE, SEED, BoneAgeConvNeXt, Images, make_folds, predict, restore_folds
from train_visual_analogs import load_inputs, summarize


HERE = Path(__file__).resolve().parent
REFERENCE_SHA = "4452b686121cdf2106523e20dac00f54c25503df3c68b0f852396ef3bdf5ec73"
ATLAS_SIGMA = 4.
BRAM_WEIGHT = 1 / 3
HEAD_BATCH = 256
HEAD_LR = 3e-4
HEAD_DECAY = 1e-3
MAX_CORRECTION = 18.


def regional_views(image):
    x, y, width, height = cv2.boundingRect(image)
    if width < 16 or height < 32:
        square = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        return square, square
    # Overlapping bands cover the approximate finger and carpal regions.
    # Preserve aspect ratio and use the same foreground contrast as the whole hand.
    result = []
    for start, stop in ((0., .60), (.45, 1.)):
        crop = image[y + int(start * height):y + int(stop * height), x:x + width]
        h, w = crop.shape
        scale = SIZE * .92 / max(h, w)
        new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
        view = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        pad_h, pad_w = SIZE - new_h, SIZE - new_w
        result.append(cv2.copyMakeBorder(view, pad_h // 2, (pad_h + 1) // 2,
                                         pad_w // 2, (pad_w + 1) // 2, cv2.BORDER_CONSTANT))
    return tuple(result)


def describe_batch(model, images, amp):
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=amp):
        return model.pool(model.features(images)).float()


def finite_features(model, images):
    amp = images.device.type == "cuda"
    features = describe_batch(model, images, amp)
    if amp and not torch.isfinite(features).all():
        features = describe_batch(model, images, False)
    if not torch.isfinite(features).all():
        raise FloatingPointError("Feature extraction produced non-finite values.")
    return features


def whole_features(model, images, sex):
    features = finite_features(model, images)
    # Replay the original head with the same autocast precision as train_bram.predict.
    with torch.autocast(images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        base = model.readout(torch.cat((features, model.sex(sex)), dim=1)).flatten()
    base = (base.float() * AGE_SCALE + AGE_MEAN).clamp(0, 240)
    if not torch.isfinite(base).all():
        raise FloatingPointError("The frozen whole-hand readout produced non-finite values.")
    return torch.cat((features, sex.float().unsqueeze(1)), dim=1), base


def patch_features(model, pixels, mean, std):
    bands = np.stack([regional_views(image) for image in pixels])
    regions = []
    for view in bands.transpose(1, 0, 2, 3):
        image = torch.from_numpy(view).to(mean.device).unsqueeze(1).float().div_(255)
        image = ((image - mean) / std).contiguous(memory_format=torch.channels_last)
        regions.append(finite_features(model, image))
    return torch.cat(regions, dim=1)


@torch.inference_mode()
def encode(model, data, frame):
    model.eval()
    whole, local, predictions = [], [], []
    for start in range(0, len(frame), BATCH):
        ids = np.arange(start, min(start + BATCH, len(frame)))
        features, base = whole_features(model, data.batch(ids, "preprocess_augment"), data.sex[ids])
        regions = patch_features(model, data.standardized[ids], data.mean, data.std)
        whole.append(features.cpu().numpy())
        local.append(regions.cpu().numpy())
        predictions.append(base.cpu().numpy())
        done = int(ids[-1]) + 1
        if done % 1024 == 0 or done == len(frame):
            report(phase="dataset", batch=done, batches=len(frame))
            print(f"Hand and regional features {done}/{len(frame)}", flush=True)
    return np.concatenate(whole), np.concatenate(local), np.concatenate(predictions)


def corrected(head, inputs, base):
    return (base + MAX_CORRECTION * head(inputs).flatten().tanh()).clamp(0, 240)


def correction_head(width):
    return nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(),
                         nn.Dropout(.15), nn.Linear(128, 1))


def fit_correction(features, base, ages, fit, dev, device, name):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    center = features[fit].mean(0)
    scale = features[fit].std(0).clip(.03)
    inputs = torch.as_tensor(np.clip((features - center) / scale, -8, 8), device=device)
    base = torch.as_tensor(base, dtype=torch.float32, device=device)
    target = torch.as_tensor(ages, dtype=torch.float32, device=device)
    head = correction_head(features.shape[1]).to(device)
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    optimizer = torch.optim.AdamW(head.parameters(), lr=HEAD_LR, weight_decay=HEAD_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2, min_lr=2e-6)
    best_score = float((base[dev] - target[dev]).abs().mean())
    best_epoch = 0
    state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    history = [{"epoch": 0, "mae": best_score}]
    for epoch in count(1):
        head.train()
        order = rng.permutation(fit)
        report(phase="training", epoch=epoch, batch=0, batches=(len(order) + HEAD_BATCH - 1) // HEAD_BATCH)
        for start in range(0, len(order), HEAD_BATCH):
            rows = order[start:start + HEAD_BATCH]
            optimizer.zero_grad(set_to_none=True)
            (corrected(head, inputs[rows], base[rows]) - target[rows]).abs().mean().backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            score = float((corrected(head, inputs[dev], base[dev]) - target[dev]).abs().mean())
        history.append({"epoch": epoch, "mae": score})
        print(f"{name} epoch {epoch} development MAE {score:.5f}", flush=True)
        if score < best_score:
            best_score, best_epoch = score, epoch
            state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
        if plateau(history):
            break
        scheduler.step(score)
    head.load_state_dict(state)
    with torch.inference_mode():
        prediction = corrected(head, inputs, base).cpu().numpy()
    payload = dict(weights=state, center=torch.from_numpy(center), scale=torch.from_numpy(scale), epoch=best_epoch)
    return prediction, payload, {"mae": best_score, "best_epoch": best_epoch, "history": history}


def read_reference(path, frame):
    if trainer.artifact(path)["sha256"] != REFERENCE_SHA:
        raise ValueError("The incumbent predictions must match the archived comparison.")
    ref = pd.read_csv(path)
    valid = frame.loc[frame.partition.eq("internal")].reset_index(drop=True)
    if not ref.case_id.equals(valid.case_id) or not np.array_equal(ref.actual, valid.bone_age_months):
        raise ValueError("The incumbent predictions use a different split.")
    return ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-link", type=Path)
    parser.add_argument("--bram-snapshot", type=Path, required=True)
    parser.add_argument("--ensemble-predictions", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for feature extraction.")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    started = time.monotonic()
    work = Path("/content/rsna-regional-fp")
    folds_dir = work / "checkpoints"
    folds_dir.mkdir(parents=True, exist_ok=True)
    frame, control, guarded = load_inputs(work / "data", args.archive_link)
    ref = read_reference(args.ensemble_predictions, frame)
    previous = restore_folds(args.bram_snapshot, work / "data", frame, folds_dir)
    standardized, metadata = prepare_standardized(work / "data", frame, control, previous=previous)
    data = Images(frame, control, standardized, device)
    dev, *other_folds = make_folds(frame)
    fit = np.concatenate(other_folds)
    holdout = np.flatnonzero(frame.partition.eq("internal"))
    fitted = frame.iloc[np.sort(np.concatenate((fit, dev)))]
    priors = np.asarray(age_prior(fitted.bone_age_months, fitted.male))
    sexes = frame.iloc[holdout].male.to_numpy(dtype=np.int64)
    actual = data.age[holdout]
    original = metric_predictions(ref.raw.to_numpy(), sexes, priors)
    if not np.array_equal(original, ref.prediction):
        raise ValueError("The original atlas did not reproduce the archived predictions.")
    calibrated = metric_predictions(ref.raw.to_numpy(), sexes, priors, sigma=ATLAS_SIGMA)

    ablation = {}
    model = BoneAgeConvNeXt(pretrained=False).to(device, memory_format=torch.channels_last)
    dev_reference = {}
    report(phase="validating", batch=0, batches=2)
    for recipe in ("control", "preprocess_augment"):
        path = folds_dir / f"{recipe}-fold1.pt"
        journal = trainer.read(path.with_suffix(".json"))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        rows = np.concatenate((dev, holdout))
        estimate = predict(model, data, recipe, rows)
        dev_mae = float(np.abs(estimate[:len(dev)] - data.age[dev]).mean())
        if abs(dev_mae - journal["best_mae"]) > .10:
            raise ValueError(f"Checkpoint {recipe} did not reproduce its development MAE.")
        dev_reference[recipe] = dict(epoch=journal["best_epoch"], archived_mae=journal["best_mae"], replay_mae=dev_mae)
        ablation[recipe] = estimate[len(dev):]
    prepared = time.monotonic()
    whole, local, base = encode(model, data, frame)
    encoded = time.monotonic()
    drift = float(np.abs(base[holdout] - ablation["preprocess_augment"]).mean())
    if drift > .05:
        raise ValueError(f"The extracted whole-hand features changed the original readout by {drift:.4f} months.")

    models = {"global": whole, "regional": np.column_stack((whole, local))}
    candidate = {"preprocess_augment": base}
    heads = {}
    development = {}
    for name, features in models.items():
        candidate[name], heads[name], development[name] = fit_correction(features, base, data.age, fit, dev, device, name)
    selection = min(candidate, key=lambda key: np.abs(candidate[key][dev] - data.age[dev]).mean())
    joint_raw = (1 - BRAM_WEIGHT) * ref.raw.to_numpy() + BRAM_WEIGHT * candidate[selection][holdout]
    results = {"original_atlas": original, "calibrated_atlas": calibrated, "original_raw": ref.raw.to_numpy(),
               **ablation, "global_head": candidate["global"][holdout], "regional_head": candidate["regional"][holdout],
               "three_models_raw": joint_raw,
               "three_models_atlas": metric_predictions(joint_raw, sexes, priors, sigma=ATLAS_SIGMA)}
    errors = np.abs(calibrated - actual)
    metrics = {}
    for name, values in results.items():
        values = values.astype(np.float64)
        summary = summarize(values, actual, errors)
        summary["delta_vs_calibrated"] = summary.pop("delta_vs_t02_atlas")
        summary["delta_vs_original"], *summary["original_ci95"] = delta_ci(np.abs(values - actual), np.abs(original - actual))
        metrics[name] = summary
    selected = min(("calibrated_atlas", "three_models_atlas"), key=lambda key: metrics[key]["mae"])
    table = pd.DataFrame(dict(case_id=ref.case_id, actual=actual, male=sexes, **results))
    output = HERE / "hasil_regional_bram"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "prediksi.csv.gz", index=False)
    trainer.save_model(output / "regional_heads.pt", dict(version=1, heads=heads, selected_branch=selection,
                                                           size=SIZE, bram_weight=BRAM_WEIGHT, atlas_sigma=ATLAS_SIGMA,
                                                           checkpoint=trainer.artifact(folds_dir / "preprocess_augment-fold1.pt"),
                                                           preprocessing=metadata))
    trainer.save_json(output / "metrik.json", dict(
        n=len(holdout), fit_n=len(fit), development_n=len(dev), gpu=torch.cuda.get_device_name(), guard_count=guarded,
        checkpoint_replay=dev_reference, feature_replay_drift=drift, development=development,
        selected_branch=selection, selected_result=selected, bram_weight=BRAM_WEIGHT, atlas_sigma=ATLAS_SIGMA,
        stopping=dict(patience=PATIENCE, min_delta=MIN_DELTA, max_epochs=None),
        seed=SEED, lr=HEAD_LR, weight_decay=HEAD_DECAY, batch=HEAD_BATCH, metrics=metrics,
        seconds=dict(preparation=prepared-started, feature_extraction=encoded-prepared, heads=time.monotonic()-encoded)))
    mae = {name: summary["mae"] for name, summary in metrics.items()}
    reported_epoch = max(info["history"][-1]["epoch"] for info in development.values())
    report(epoch=reported_epoch, value=mae[selected], metrics=mae)
    print("REGIONAL_BRAM_COMPLETE", json.dumps(mae), flush=True)


if __name__ == "__main__":
    main()
