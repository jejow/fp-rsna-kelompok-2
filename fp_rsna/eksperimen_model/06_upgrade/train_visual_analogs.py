"""Compare direct regression, visual neighbors, and relative-age regression on RSNA."""
import argparse
import hashlib
from itertools import count
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from train_campaign import GuardedPixels, make_patches, prepare_native, report, trainer
from atlas_prior import delta_ci

HERE = Path(__file__).resolve().parent
REPO = "timm/vit_small_patch14_dinov2.lvd142m"
REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
WEIGHTS_SHA = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
BASELINE_SHA = "d3f5c4a32e1a93567122c94eae7b0866e8394d722b59f1948222d6aab86f7ff2"
SEED = 42
SIZES = (7, 15, 31)
INPUT_SIZE = 448
ENCODER_BATCH = 16
DEVELOPMENT_FRACTION = .15
LEARNING_RATE = .0005
PATIENCE = 6
MIN_DELTA = .02
TARGET = 4.


def load_inputs(root, archive_link):
    split_path = HERE / "splits_rsna.zip"
    report(phase="dataset")
    root.mkdir(parents=True, exist_ok=True)
    prepare_native.ROOT = root
    if not (root / "data_ready.json").is_file():
        if archive_link is not None:
            os.environ["FP4_ARCHIVE_URL"] = archive_link.read_text(encoding="utf-8").strip()
            archive_link.unlink()
        os.environ["FP4_SPLITS"] = str(split_path)
        prepare_native.run()
    frame = pd.read_csv(root / "index.csv")
    locked = []
    with zipfile.ZipFile(split_path) as bundle:
        specs = (
            ("train_a_rsna.csv", "train", prepare_native.TRAIN_SHA, 10088),
            ("validation_internal_rsna.csv", "internal", prepare_native.VAL_SHA, 2523),
        )
        for name, partition, sha, size in specs:
            if hashlib.sha256(bundle.read(name)).hexdigest() != sha:
                raise ValueError(f"Wrong split digest: {name}")
            with bundle.open(name) as stream:
                table = pd.read_csv(stream)
            if len(table) != size:
                raise ValueError(f"Wrong split size: {name}")
            locked.append(table.assign(partition=partition))
    expected = pd.concat(locked, ignore_index=True)
    columns = ["case_id", "image_id", "bone_age_months", "male", "partition"]
    if not frame[columns].equals(expected[columns]) or not frame.image_id.is_unique:
        raise ValueError("Prepared RSNA cases differ from the locked split")
    pixels = np.load(root / "pixels.npy", mmap_mode="r")
    if pixels.shape != (len(frame), 512, 512) or pixels.dtype != np.uint8:
        raise ValueError("Unexpected image array")
    positions, patches, replacement = make_patches(root, frame, min_offset=None)
    print("Full-frame fallback", len(positions), flush=True)
    return frame, GuardedPixels(pixels, patches, replacement), len(positions)


def load_encoder(device):
    import timm
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(REPO, "model.safetensors", revision=REVISION)
    if trainer.artifact(Path(path))["sha256"] != WEIGHTS_SHA:
        raise ValueError("Wrong DINOv2 checkpoint digest")
    model = timm.create_model(REPO.split("/")[-1], pretrained=False,
                              num_classes=0, dynamic_img_size=True)
    model.load_state_dict(load_file(path), strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode(pixels, size, model, device):
    mean = torch.tensor(model.pretrained_cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(model.pretrained_cfg["std"], device=device).view(1, 3, 1, 1)
    cls, regions, corners = [], [], []
    batches = math.ceil(size / ENCODER_BATCH)
    patch = model.patch_embed.patch_size[0]
    grid = INPUT_SIZE // patch
    for batch, start in enumerate(range(0, size, ENCODER_BATCH), 1):
        ids = np.arange(start, min(start + ENCODER_BATCH, size))
        gray = torch.from_numpy(pixels[ids]).to(device).float().unsqueeze(1) / 255
        gray = F.interpolate(gray, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear",
                             align_corners=False, antialias=True)
        inputs = (gray - mean) / std
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            tokens = model.forward_features(inputs).float()
        if not torch.isfinite(tokens).all():
            tokens = model.forward_features(inputs).float()
            if not torch.isfinite(tokens).all():
                raise ValueError(f"Non-finite DINOv2 features in batch {batch}")
        cls.append(F.normalize(tokens[:, 0], dim=1).half().cpu())
        local = tokens[:, model.num_prefix_tokens:].reshape(len(ids), grid, grid, -1)
        foreground = F.avg_pool2d((gray > .1).float(), patch).permute(0, 2, 3, 1)
        pooled = []
        for stripe, weights in zip(local.chunk(3, dim=1), foreground.chunk(3, dim=1)):
            pooled.append(F.normalize((stripe * weights).sum(dim=(1, 2)), dim=1))
        regions.append(F.normalize(torch.cat(pooled, dim=1), dim=1).half().cpu())
        edge = 2 * patch
        patches = (gray[:, :, :edge, :edge], gray[:, :, :edge, -edge:],
                   gray[:, :, -edge:, :edge], gray[:, :, -edge:, -edge:])
        corners.append(torch.cat([stat for p in patches for stat in
                                  (p.mean(dim=(2, 3)), p.std(dim=(2, 3)))], dim=1).cpu())
        if batch % 32 == 0 or batch == batches:
            print(f"DINOv2 features {min(start + ENCODER_BATCH, size)}/{size}", flush=True)
            report(phase="dataset", batch=batch, batches=batches)
    return tuple(torch.cat(vector).to(device) for vector in (cls, regions, corners))


def development_split(frame, device):
    rng = np.random.default_rng(SEED)
    train = frame[frame.partition.eq("train")]
    groups = train.groupby([train.bone_age_months // 12, "male"], sort=True)
    development = []
    for _, group in groups:
        if len(group) >= 2:
            size = max(1, round(len(group) * DEVELOPMENT_FRACTION))
            development.extend(rng.permutation(group.index)[:size])
    validation = np.sort(development)
    fit = np.setdiff1d(train.index, validation)
    return tuple(torch.as_tensor(rows, device=device, dtype=torch.long)
                 for rows in (fit, validation, train.index.to_numpy(),
                              frame.index[frame.partition.eq("internal")].to_numpy()))


@torch.inference_mode()
def retrieve(global_features, local_features, sex, query, gallery, local_weight=0.):
    top = max(SIZES)
    neighbors = []
    gallery_global = global_features[gallery].T
    gallery_local = local_features[gallery].T if local_weight else None
    for rows in query.split(256):
        scores = global_features[rows] @ gallery_global
        if local_weight:
            scores = (1 - local_weight) * scores + local_weight * (local_features[rows] @ gallery_local)
        eligible = (sex[rows, None] == sex[gallery]) & (rows[:, None] != gallery)
        best = scores.masked_fill(~eligible, -torch.inf).topk(top, dim=1)
        if not torch.isfinite(best.values).all():
            raise ValueError("Not enough distinct same-sex references")
        neighbors.append(gallery[best.indices])
    return torch.cat(neighbors)


def make_head(features, relative):
    size = features.shape[1]
    return nn.Sequential(nn.Linear((2 if relative else 1) * size + 1, 192),
                         nn.GELU(), nn.Linear(192, 64), nn.GELU(),
                         nn.Linear(64, 1)).to(features.device)


def relative_months(head, query, reference, sex):
    midpoint = (query + reference) * .5
    difference = query - reference
    forward = head(torch.cat((difference, midpoint, sex), dim=1))
    reverse = head(torch.cat((-difference, midpoint, sex), dim=1))
    return (forward - reverse).squeeze(1) * 12


@torch.inference_mode()
def predict(head, features, age, sex, rows, references=None):
    if references is None:
        return (head(torch.cat((features[rows], sex[rows, None].float()), dim=1))
                .flatten() * 60 + 120).clamp(0, 240)
    output = []
    for queries, refs in zip(rows.split(128), references.split(128)):
        owners = queries.repeat_interleave(refs.shape[1])
        refs = refs.flatten()
        offset = relative_months(head, features[owners], features[refs], sex[owners, None].float())
        output.append((age[refs] + offset).reshape(len(queries), -1).clamp(0, 240))
    return torch.cat(output)


def choose_k(estimates, actual):
    scores = {k: float((estimates[:, :k].median(dim=1).values - actual).abs().mean()) for k in SIZES}
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError("Non-finite development MAE")
    best = min(scores, key=scores.get)
    return best, scores[best], scores


def fit_head(features, age, sex, rows, references=None, *, dev=None, dev_refs=None,
             epochs=None, offset=0):
    relative = references is not None
    if dev is None and (epochs is None or epochs < 1):
        raise ValueError("Refit requires the epoch selected on development data")
    if relative and dev is not None and dev_refs is None:
        raise ValueError("Relative validation requires a training reference gallery")
    kind = "relative" if relative else "direct"
    torch.manual_seed(SEED)
    head = make_head(features, relative)
    optim = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=.01)
    history = []
    best = None
    threshold = math.inf
    stale = 0
    batch_size = 128 if relative else 256
    batches = math.ceil(len(rows) / batch_size)
    print(f"{kind} {'development' if dev is not None else 'refit'}", flush=True)
    for epoch in count(1):
        head.train()
        order = torch.randperm(len(rows), device=features.device)
        for batch, positions in enumerate(order.split(batch_size), 1):
            queries = rows[positions]
            if relative:
                ranks = torch.stack([torch.randint(low, high, (len(queries),), device=features.device)
                                     for low, high in zip((0, *SIZES), SIZES)], dim=1)
                chosen = references[positions].gather(1, ranks).flatten()
                owners = queries.repeat_interleave(len(SIZES))
                prediction = relative_months(head, features[owners], features[chosen],
                                             sex[owners, None].float()) / 24
                target = (age[owners] - age[chosen]) / 24
            else:
                prediction = head(torch.cat((features[queries], sex[queries, None].float()), dim=1)).flatten()
                target = (age[queries] - 120) / 60
            loss = F.l1_loss(prediction, target)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss for {kind}")
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            if batch == 1 or batch % 20 == 0 or batch == batches:
                report(phase="training", epoch=offset + epoch, batch=batch, batches=batches)
        head.eval()
        if dev is None:
            if epoch == epochs:
                return head, epoch, history, None
            continue
        prediction = predict(head, features, age, sex, dev, dev_refs)
        if relative:
            k, score, scores = choose_k(prediction, age[dev])
        else:
            k, scores = None, None
            score = float((prediction - age[dev]).abs().mean())
        if not math.isfinite(score):
            raise ValueError(f"Non-finite development MAE for {kind}")
        record = dict(epoch=epoch, mae=score, k=k, mae_by_k=scores)
        history.append(record)
        print(f"{kind} dev {epoch} MAE {score:.5f} k={k}", flush=True)
        if best is None or score < best["mae"]:
            best = record
        if score < threshold - MIN_DELTA:
            threshold, stale = score, 0
        else:
            stale += 1
        if stale >= PATIENCE:
            return head, epoch, history, best


def summarize(prediction, actual, baseline):
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite locked validation predictions")
    error = np.abs(prediction - actual)
    delta, low, high = delta_ci(error, baseline)
    groups = []
    for lo, hi in ((0, 36), (36, 72), (72, 108), (108, 144), (144, 180), (180, 241), (72, 144)):
        subset = (lo <= actual) & (actual < hi)
        if subset.any():
            groups.append(dict(from_month=lo, below_month=hi, n=int(subset.sum()),
                               mae=float(error[subset].mean())))
    return dict(mae=float(error.mean()), delta_vs_t02_atlas=delta,
                paired_bootstrap_95=[low, high], errors_over_24=int((error > 24).sum()),
                age_groups=groups)


def compare(frame, descriptors, baseline, output, guarded_count, gpu):
    global_half, local_half, corners = descriptors
    global_features, local_features = global_half.float(), local_half.float()
    features = global_features * math.sqrt(global_features.shape[1])
    device = features.device
    age = torch.as_tensor(frame.bone_age_months.to_numpy(), device=device, dtype=torch.float32)
    sex = torch.as_tensor(frame.male.to_numpy(), device=device, dtype=torch.long)
    fit, dev, train, valid = development_split(frame, device)
    dev_neighbors = {}
    knn_scores = {}
    for weight in (0., .35):
        refs = retrieve(global_features, local_features, sex, dev, fit, weight)
        dev_neighbors[weight] = refs
        knn_scores[weight] = choose_k(age[refs], age[dev])
    weight = min(knn_scores, key=lambda w: knn_scores[w][1])
    knn_k, knn_mae, _ = knn_scores[weight]
    corner_features = F.normalize((corners - corners[fit].mean(0)) /
                                  corners[fit].std(0).clamp_min(1e-4), dim=1)
    corner_refs = retrieve(corner_features, None, sex, dev, fit)
    corner_mae = choose_k(age[corner_refs], age[dev])[1]

    _, direct_epochs, direct_history, direct_best = fit_head(features, age, sex, fit, dev=dev)
    fit_refs = retrieve(global_features, local_features, sex, fit, fit, weight)
    _, pair_epochs, pair_history, pair_best = fit_head(
        features, age, sex, fit, fit_refs, dev=dev, dev_refs=dev_neighbors[weight], offset=direct_epochs)
    dev_mae = {"direct": direct_best["mae"], "visual_knn": knn_mae, "relative": pair_best["mae"]}
    selected = min(dev_mae, key=dev_mae.get)
    offset = direct_epochs + pair_epochs
    direct, steps, _, _ = fit_head(features, age, sex, train, epochs=direct_best["epoch"], offset=offset)
    offset += steps
    train_refs = retrieve(global_features, local_features, sex, train, train, weight)
    relative, steps, _, _ = fit_head(features, age, sex, train, train_refs,
                                    epochs=pair_best["epoch"], offset=offset)
    report(phase="validating", epoch=offset + steps + 1)

    refs = retrieve(global_features, local_features, sex, valid, train, weight)
    pair_k = pair_best["k"]
    values = {
        "direct": predict(direct, features, age, sex, valid),
        "visual_knn": age[refs[:, :knn_k]].median(1).values,
        "relative": predict(relative, features, age, sex, valid, refs[:, :pair_k]).median(1).values,
    }
    table = frame.iloc[valid.cpu().numpy()][["case_id", "bone_age_months", "male"]].reset_index(drop=True)
    actual = table.bone_age_months.to_numpy(dtype=np.float64)
    reference = baseline.set_index("case_id", verify_integrity=True).loc[table.case_id]
    if (len(baseline) != len(table) or not np.array_equal(reference.actual, actual)
            or not np.array_equal(reference.male, table.male)):
        raise ValueError("Historical baseline and locked validation labels differ")
    table["t02_raw"] = reference.t02_raw.to_numpy()
    table["t02_atlas"] = reference.t02_atlas.to_numpy()
    table["nearest_train_case"] = frame.case_id.to_numpy()[refs[:, 0].cpu().numpy()]
    baseline_error = np.abs(table.t02_atlas.to_numpy() - actual)
    metrics = {}
    for key, predictions in values.items():
        table[key] = predictions.cpu().numpy()
        metrics[key] = summarize(table[key].to_numpy(dtype=np.float64), actual, baseline_error)
    for key in ("t02_raw", "t02_atlas"):
        metrics[key] = summarize(table[key].to_numpy(dtype=np.float64), actual, baseline_error)
    result = dict(
        encoder=REPO, revision=REVISION, weights_sha256=WEIGHTS_SHA, gpu=gpu, seed=SEED,
        input_size=INPUT_SIZE, encoder_batch=ENCODER_BATCH, guarded_count=guarded_count,
        train_n=len(train), selection_fit_n=len(fit), selection_dev_n=len(dev), validation_n=len(valid),
        learning_rate=LEARNING_RATE, patience=PATIENCE, min_delta_months=MIN_DELTA,
        reference_weights=float(weight), k=list(SIZES), selected_on_development=selected,
        visual_knn=dict(best_k=knn_k, development_by_weight=knn_scores, corner_control_mae=corner_mae),
        direct=dict(best=direct_best, history=direct_history),
        relative=dict(best=pair_best, history=pair_history),
        metrics=metrics, target_strict=TARGET, target_met=metrics[selected]["mae"] < TARGET,
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "prediksi.csv.gz", index=False)
    trainer.save_model(output / "model_pilot.pt", dict(
        encoder=REPO, revision=REVISION, weights_sha256=WEIGHTS_SHA, input_size=INPUT_SIZE,
        reference_weights=weight, knn_k=knn_k, pair_k=pair_k,
        direct=direct.cpu().state_dict(), relative=relative.cpu().state_dict(),
        gallery_cls=global_half[train].cpu(), gallery_regions=local_half[train].cpu(),
        gallery_age=age[train].cpu(), gallery_sex=sex[train].cpu(),
        gallery_case_ids=frame.case_id.iloc[train.cpu().numpy()].tolist()))
    trainer.save_json(output / "metrik.json", result)
    mae = {key: value["mae"] for key, value in metrics.items()}
    report(epoch=offset + steps + 1, value=mae[selected], metrics=mae)
    print("VISUAL_ANALOGS_COMPLETE", json.dumps(dict(selected=selected, mae=mae)), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-link", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU diperlukan")
    torch.set_num_threads(4)
    baseline_path = HERE / "hasil/pilot/pembanding_t02.csv.gz"
    if trainer.artifact(baseline_path)["sha256"] != BASELINE_SHA:
        raise ValueError("Unexpected historical baseline digest")
    frame, pixels, guarded = load_inputs(Path("/content/rsna-visual-analogs/data"), args.archive_link)
    device = torch.device("cuda")
    encoder = load_encoder(device)
    descriptors = encode(pixels, len(frame), encoder, device)
    del encoder
    compare(frame, descriptors, pd.read_csv(baseline_path), HERE / "hasil_visual_analogs",
            guarded, torch.cuda.get_device_name())


if __name__ == "__main__":
    main()
