import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from bone_age import BoneAgeCNN, IMAGE_SIZE, denormalize, preprocess


SEED = 42
EPOCHS = 18
PATIENCE = 4
INPUT_ROOT = Path(os.environ.get("RSNA_INPUT_ROOT", "/kaggle/input"))
OUTPUT_ROOT = Path(os.environ.get("RSNA_OUTPUT_ROOT", "/kaggle/working/rsna_final"))
IMAGE_SOURCE = "wootthikraisoising/boneage-224"
TRAIN_LABEL_SOURCE = "kmader/rsna-bone-age"
HOLDOUT_SOURCE = "arafat7r5/rsna-bone-age-dataset-02"
VARIANTS = {"image_only": False, "image_and_sex": True}


def dataset_path(dataset, relative_path):
    owner, slug = dataset.split("/")
    mounts = (INPUT_ROOT / "datasets" / owner / slug, INPUT_ROOT / owner / slug, INPUT_ROOT / slug)
    for mount in mounts:
        candidate = mount / relative_path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Pasang input {dataset} untuk membaca {relative_path}.")


def read_cases(csv_path, image_directory, expected_size):
    labels = pd.read_csv(csv_path).rename(columns={"Image ID": "id", "Bone Age (months)": "boneage"})
    labels = labels.loc[:, ["id", "boneage", "male"]].copy()
    labels["id"] = pd.to_numeric(labels["id"].astype(str).str.strip().str.removesuffix(".png"), errors="raise")
    if (labels["id"] % 1 != 0).any():
        raise ValueError("ID citra harus berupa bilangan bulat.")
    labels["id"] = labels["id"].astype(np.int64)
    labels["boneage"] = pd.to_numeric(labels["boneage"], errors="raise")
    labels["male"] = labels["male"].astype(str).str.strip().str.lower().map({
        "true": 1, "false": 0, "male": 1, "female": 0, "m": 1, "f": 0, "1": 1, "0": 0,
    })
    if len(labels) != expected_size or labels["id"].duplicated().any():
        raise ValueError(f"Harus ada {expected_size} ID unik pada {csv_path.name}.")
    if not np.isfinite(labels["boneage"]).all() or labels["male"].isna().any():
        raise ValueError(f"Usia tulang atau metadata jenis kelamin tidak lengkap pada {csv_path.name}.")
    labels["male"] = labels["male"].astype(np.int64)

    paths = list(image_directory.rglob("*.png"))
    images = {int(path.stem): path for path in paths}
    if len(paths) != expected_size or set(images) != set(labels["id"]):
        raise ValueError(f"ID label dan citra berbeda pada {csv_path.name}.")
    labels["path"] = labels["id"].map(images)
    return labels.sort_values("id", ignore_index=True)


def read_splits():
    development = read_cases(
        dataset_path(TRAIN_LABEL_SOURCE, "boneage-training-dataset.csv"),
        dataset_path(IMAGE_SOURCE, "Resizes_224/train"),
        expected_size=12611,
    )
    holdout = read_cases(
        dataset_path(HOLDOUT_SOURCE, "Bone Age Validation Set/Validation Dataset.csv"),
        dataset_path(HOLDOUT_SOURCE, "Bone Age Validation Set/boneage-validation-dataset"),
        expected_size=1425,
    )
    if not set(development["id"]).isdisjoint(holdout["id"]):
        raise ValueError("Ada ID yang tumpang tindih antara data pengembangan dan evaluasi.")
    ages = pd.qcut(development["boneage"], q=10, labels=False, duplicates="drop")
    train, validation = train_test_split(
        development, test_size=0.20, stratify=ages, random_state=SEED
    )
    return train.reset_index(drop=True), validation.sort_values("id", ignore_index=True), holdout


class HandImages(Dataset):
    def __init__(self, cases):
        self.paths = tuple(cases["path"])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return preprocess(image)


@torch.no_grad()
def encode_cases(model, cases, split, device):
    model.eval()
    loader = DataLoader(
        HandImages(cases), batch_size=48, shuffle=False,
        num_workers=2 if os.name != "nt" else 0, pin_memory=device.type == "cuda",
    )
    chunks = []
    seen = 0
    started = perf_counter()
    for batch_index, images in enumerate(loader, start=1):
        chunks.append(model.encode(images.to(device, non_blocking=device.type == "cuda")).cpu())
        seen += len(images)
        if batch_index % 50 == 0 or seen == len(cases):
            print(f"Fitur {split} | {seen}/{len(cases)} | {perf_counter() - started:.1f} detik", flush=True)
    return torch.cat(chunks, dim=0)


def case_tensors(cases):
    ages = torch.tensor(cases["boneage"].to_numpy(), dtype=torch.float32)
    male = torch.tensor(cases["male"].to_numpy(), dtype=torch.long)
    return ages, male


def age_weights(ages):
    bins = (ages.numpy() // 24).astype(np.int64)
    frequencies = np.bincount(bins)[bins]
    weights = np.sqrt(np.median(frequencies) / frequencies).clip(0.6, 3.0)
    return torch.tensor(weights, dtype=torch.float32)


@torch.inference_mode()
def predict_features(model, features, male, age_mean, age_std, device):
    model.eval()
    predictions = []
    for start in range(0, len(features), 256):
        batch = features[start:start + 256].to(device)
        sex = male[start:start + 256].to(device)
        predictions.append(denormalize(model.regress(batch, sex), age_mean, age_std).cpu())
    return torch.cat(predictions).numpy().astype(np.float64)


def metrics(actual, predicted):
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(actual, dtype=np.float64)
    if not np.isfinite(errors).all():
        raise RuntimeError("Prediksi mengandung nilai non-finit.")
    absolute = np.abs(errors)
    return {
        "n": len(errors),
        "mae_months": float(absolute.mean()),
        "rmse_months": float(np.sqrt(np.square(errors).mean())),
        "bias_months": float(errors.mean()),
        "within_12_months_pct": float(100 * (absolute <= 12).mean()),
    }


def fit_variant(name, model, train_features, train, validation_features, validation, scaling, device):
    torch.manual_seed(SEED)
    age_mean, age_std = scaling
    train_ages, train_male = case_tensors(train)
    _, validation_male = case_tensors(validation)
    loader = DataLoader(
        TensorDataset(train_features, train_ages, train_male, age_weights(train_ages)),
        batch_size=192, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    head_parameters = list(model.regressor.parameters())
    if model.sex_embedding is not None:
        head_parameters += list(model.sex_embedding.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.projection.parameters(), "lr": 4e-4},
        {"params": head_parameters, "lr": 1e-3},
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    loss_fn = nn.SmoothL1Loss(beta=0.5, reduction="none")
    best_score, best_epoch, best_state = math.inf, 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        started = perf_counter()
        model.train()
        model.encoder.eval()
        for features, ages, sex, weights in loader:
            targets = (ages.to(device) - age_mean) / age_std
            weights = weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model.regress(features.to(device), sex.to(device))
            loss = (loss_fn(prediction, targets) * weights).sum() / weights.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        predictions = predict_features(model, validation_features, validation_male, age_mean, age_std, device)
        score = metrics(validation["boneage"], predictions)["mae_months"]
        scheduler.step(score)
        duration = perf_counter() - started
        history.append({"variant": name, "epoch": epoch, "validation_mae_months": score, "seconds": duration})
        print(f"{name} | epoch {epoch:02d} | MAE validasi {score:.4f} bulan | {duration:.1f} detik", flush=True)
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    best_predictions = predict_features(
        model, validation_features, validation_male, age_mean, age_std, device
    )
    return best_epoch, best_state, best_predictions, history


def prediction_table(cases, predicted):
    table = cases[["id", "boneage", "male"]].rename(columns={"boneage": "reference_months"}).copy()
    table["prediction_months"] = predicted
    table["error_months"] = table["prediction_months"] - table["reference_months"]
    table["absolute_error_months"] = table["error_months"].abs()
    return table


def mae_interval(errors):
    rng = np.random.default_rng(SEED + 1)
    samples = rng.choice(np.asarray(errors, dtype=np.float64), size=(2000, len(errors)), replace=True)
    return [float(value) for value in np.quantile(samples.mean(axis=1), [0.025, 0.975])]


def write_examples(cases, predictions, output):
    examples = output / "examples"
    examples.mkdir(exist_ok=True)
    ranked = cases.sort_values(["boneage", "id"])
    indices = np.rint((len(ranked) - 1) * np.array([0.10, 0.50, 0.90])).astype(int)
    values = predictions.set_index("id")
    records = []
    for example, row in enumerate(ranked.iloc[indices].itertuples(index=False), start=1):
        name = f"contoh_{example}.png"
        shutil.copyfile(row.path, examples / name)
        prediction = values.loc[row.id]
        records.append({
            "file": name, "id": int(row.id), "male": int(row.male),
            "reference_months": float(row.boneage),
            "prediction_months": float(prediction["prediction_months"]),
        })
    (examples / "examples.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def main():
    started = perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(SEED)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    train, validation, holdout = read_splits()
    age_mean = float(train["boneage"].mean())
    age_std = float(train["boneage"].std(ddof=0))
    median = float(train["boneage"].median())
    scaling = (age_mean, age_std)
    print(f"{device} | PyTorch {torch.__version__} | {len(train)} latih | {len(validation)} validasi internal | {len(holdout)} evaluasi RSNA", flush=True)

    encoder = BoneAgeCNN(use_sex=False, pretrained=True).to(device)
    train_features = encode_cases(encoder, train, "latih", device)
    validation_features = encode_cases(encoder, validation, "validasi internal", device)
    del encoder

    candidates = {}
    weights = {}
    histories = []
    for name, use_sex in VARIANTS.items():
        torch.manual_seed(SEED)
        model = BoneAgeCNN(use_sex=use_sex, pretrained=True).to(device)
        epoch, state, predictions, history = fit_variant(
            name, model, train_features, train, validation_features, validation, scaling, device
        )
        candidates[name] = {
            "best_epoch": epoch,
            "epochs_run": len(history),
            "validation": metrics(validation["boneage"], predictions),
        }
        weights[name] = state
        histories.extend(history)
        prediction_table(validation, predictions).to_csv(OUTPUT_ROOT / f"validation_{name}.csv", index=False)
        del model

    winner = min(candidates, key=lambda name: candidates[name]["validation"]["mae_months"])
    use_sex = VARIANTS[winner]
    print(f"Model dipilih dari MAE validasi internal | {winner} | epoch {candidates[winner]['best_epoch']}", flush=True)
    final_model = BoneAgeCNN(use_sex=use_sex).to(device)
    final_model.load_state_dict(weights[winner])
    del weights, train_features, validation_features
    holdout_features = encode_cases(final_model, holdout, "evaluasi RSNA", device)
    _, holdout_male = case_tensors(holdout)
    estimates = predict_features(final_model, holdout_features, holdout_male, age_mean, age_std, device)
    table = prediction_table(holdout, estimates)
    holdout_metrics = metrics(table["reference_months"], table["prediction_months"])
    holdout_metrics["mae_ci95_months"] = mae_interval(table["absolute_error_months"])
    table.to_csv(OUTPUT_ROOT / "holdout_predictions.csv", index=False)
    pd.DataFrame(histories).to_csv(OUTPUT_ROOT / "training_history.csv", index=False)

    subgroup_rows = []
    groups = {
        "usia": pd.cut(table["reference_months"], [-1, 60, 120, 180, math.inf],
                       labels=["≤60 bulan", "61–120 bulan", "121–180 bulan", ">180 bulan"]),
        "jenis_kelamin": table["male"].map({0: "Perempuan", 1: "Laki-laki"}),
    }
    for category, grouped in groups.items():
        for label, subset in table.groupby(grouped, observed=True, sort=True):
            subgroup_rows.append({
                "category": category, "group": label,
                **metrics(subset["reference_months"], subset["prediction_months"]),
            })
    pd.DataFrame(subgroup_rows).to_csv(OUTPUT_ROOT / "holdout_subgroups.csv", index=False)

    torch.save({
        "model_state_dict": {key: value.cpu() for key, value in final_model.state_dict().items()},
        "image_size": IMAGE_SIZE,
        "use_sex": use_sex,
        "age_mean": age_mean,
        "age_std": age_std,
        "selected_variant": winner,
        "selected_epoch": candidates[winner]["best_epoch"],
    }, OUTPUT_ROOT / "model_final.pt")
    write_examples(holdout, table, OUTPUT_ROOT)

    result = {
        "architecture": "MobileNetV3-Small",
        "pretrained_weights": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "runtime_device": str(device),
        "pytorch_version": str(torch.__version__),
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "epochs_limit": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "n_train": len(train),
        "n_internal_validation": len(validation),
        "n_rsna_holdout": len(holdout),
        "median_prediction_months": median,
        "median_validation_mae_months": float((validation["boneage"] - median).abs().mean()),
        "median_holdout_mae_months": float((holdout["boneage"] - median).abs().mean()),
        "candidates": candidates,
        "selected_variant": winner,
        "rsna_holdout": holdout_metrics,
        "sources": {"training_images": IMAGE_SOURCE, "training_labels": TRAIN_LABEL_SOURCE,
                    "official_validation_mirror": HOLDOUT_SOURCE},
        "elapsed_seconds": round(perf_counter() - started, 2),
    }
    (OUTPUT_ROOT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
