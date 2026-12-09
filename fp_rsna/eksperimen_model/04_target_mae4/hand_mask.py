"""Fit a CPU foreground model on masks from the training split and export it with R15."""
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

SIDE = 96
ARCHIVE_BYTES = 306332153
ARCHIVE_MD5 = "a692de2799d99fd4bfec8cd535cd7979"
ARCHIVE_URL = "https://zenodo.org/records/7611677/files/RSNA_bone_age_masks.zip"
_Y, _X = np.mgrid[-1:1:complex(SIDE), -1:1:complex(SIDE)].astype(np.float32)


def file_hash(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def features(image):
    gray = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    near = cv2.GaussianBlur(gray, (0, 0), 2)
    broad = cv2.GaussianBlur(gray, (0, 0), 7)
    texture = np.sqrt(np.maximum(0., cv2.GaussianBlur(gray * gray, (0, 0), 2) - near * near))
    return np.stack((gray, near, broad, gray - broad, np.abs(gray - near), texture,
                     np.abs(_X), _X**2, _Y, _Y**2, np.abs(_X) * broad, _Y * broad), axis=-1)


def infer_small(image, model):
    values = features(image)
    scores = np.einsum("ijk,k->ij", values, np.asarray(model["coef"], np.float32)) + model["bias"]
    binary = cv2.morphologyEx((scores >= 0).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count > 1:
        label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        foreground = (components == label).astype(np.uint8)
        if .10 <= foreground.mean() <= .91:
            return cv2.dilate(foreground, np.ones((3, 3), np.uint8)), False
    return np.ones((SIDE, SIDE), np.uint8), True


def suppress_background(image, small):
    mask = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(image, image, mask=mask)


def align_label(mask, row):
    h, w = int(row.height), int(row.width)
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    mh, mw = mask.shape
    if abs((mw / mh) / (w / h) - 1) > .025:
        raise ValueError("Mask and radiograph have incompatible aspect ratios")
    x, y, x2, y2 = map(int, (row.x, row.y, row.x2, row.y2))
    crop = mask[round(y * mh / h):round(y2 * mh / h), round(x * mw / w):round(x2 * mw / w)]
    factor = 512 / max(x2 - x, y2 - y)
    dims = max(1, round((x2 - x) * factor)), max(1, round((y2 - y) * factor))
    aligned = np.zeros((512, 512), np.uint8)
    top, left = (512 - dims[1]) // 2, (512 - dims[0]) // 2
    aligned[top:top+dims[1], left:left+dims[0]] = cv2.resize((crop > 0).astype(np.uint8), dims,
                                                               interpolation=cv2.INTER_NEAREST)
    return cv2.resize(aligned, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)


def get_archive(folder):
    import requests
    target = folder / "rsna_masks.zip"
    if target.is_file() and target.stat().st_size == ARCHIVE_BYTES and file_hash(target, "md5") == ARCHIVE_MD5:
        return target
    tmp = target.with_suffix(".part")
    urls = (ARCHIVE_URL, "https://zenodo.org/api/records/7611677/files/RSNA_bone_age_masks.zip/content", ARCHIVE_URL)
    for attempt, url in enumerate(urls):
        try:
            with requests.get(url, params={"download": "1", "file": "full-v1"},
                              headers={"Range": f"bytes=0-{ARCHIVE_BYTES-1}"},
                              stream=True, timeout=(15, 75)) as response:
                response.raise_for_status()
                if response.status_code == 206 and response.headers.get("Content-Range") != f"bytes 0-{ARCHIVE_BYTES-1}/{ARCHIVE_BYTES}":
                    raise ValueError("Unexpected mask source range")
                with tmp.open("wb") as f:
                    for block in response.iter_content(2**20):
                        f.write(block)
            if tmp.stat().st_size != ARCHIVE_BYTES or file_hash(tmp, "md5") != ARCHIVE_MD5:
                raise ValueError("Mask archive checksum mismatch")
            tmp.replace(target)
            return target
        except (OSError, ValueError, requests.RequestException) as error:
            if attempt == 2:
                raise RuntimeError("Cannot verify Zenodo mask archive: " + type(error).__name__) from None
            time.sleep(2**attempt)


def load_masks(root, count):
    meta = json.loads((root / "mask" / "model.json").read_text())
    path = root / "mask" / "predicted.npy"
    if file_hash(path) != meta["cache_sha256"]:
        raise ValueError("Invalid predicted mask cache")
    masks = np.load(path, mmap_mode="r")
    assert masks.shape == (count, SIDE, SIDE) and masks.dtype == np.uint8
    return meta, masks


def pack_training_masks(folder, source_index):
    import pandas as pd
    table = pd.read_csv(source_index)
    training = table.loc[table.partition.eq("train"), "image_id"].to_numpy()
    assert len(training) == 10088 and len(np.unique(training)) == len(training)
    archive = get_archive(folder)
    output = folder / "rsna_masks_train_aux.zip"
    partial = output.with_suffix(".tmp")
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as dest:
        names = set(src.namelist())
        eligible = [int(i) for i in training if f"eff_unet/{i}.png" in names]
        selected = np.random.default_rng(42).choice(eligible, size=1280, replace=False)
        for identity in selected:
            name = f"eff_unet/{identity}.png"
            dest.writestr(name, src.read(name))
        dest.writestr("source.json", json.dumps(dict(source_md5=ARCHIVE_MD5, eligible=len(eligible),
                                                      selected=selected.tolist())))
    partial.replace(output)
    print("Training-mask package verified", len(selected), output.stat().st_size, flush=True)


def fit(root):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    folder = root / "mask"
    folder.mkdir(exist_ok=True)
    out = root / "out" / "mask-status.json"
    def status(phase, **values):
        save_json(out, dict(phase=phase, **values))
    if (folder / "model.json").is_file():
        model, _ = load_masks(root, 12611)
        status("ready", dice=model["dice"], fit=model["fit"], validation=model["validation"],
               fallback=model["fallback"])
        return
    try:
        cv2.setNumThreads(1)
        status("download")
        archive = folder / "rsna_masks_train_aux.zip"
        subset = archive.is_file()
        if not subset:
            archive = get_archive(folder)
        table = pd.read_csv(root / "index.csv")
        pixels = np.load(root / "pixels.npy", mmap_mode="r")
        assert len(table) == len(pixels) == 12611 and table.image_id.is_unique
        training = np.flatnonzero(table.partition.eq("train"))
        assert len(training) == 10088
        rng = np.random.default_rng(42)
        features_list, labels_list = [], []
        check_masks = []
        with zipfile.ZipFile(archive) as z:
            by_id = {}
            for info in z.infolist():
                path = Path(info.filename)
                if path.parent.as_posix() == "eff_unet" and path.suffix.lower() == ".png" and path.stem.isdecimal():
                    identity = int(path.stem)
                    if identity in by_id:
                        raise ValueError("Duplicate training mask ID")
                    by_id[identity] = info
            if subset:
                record=json.loads(z.read("source.json"))
                assert record["source_md5"] == ARCHIVE_MD5 and len(record["selected"])==len(by_id)==1280
                assert set(record["selected"]) == by_id.keys()
                positions=pd.Series(training,index=table.iloc[training].image_id)
                ids=positions.loc[record["selected"]].to_numpy()
            else:
                eligible=[i for i in training if int(table.iloc[i].image_id) in by_id]
                ids=np.random.default_rng(42).choice(eligible,size=1280,replace=False)
            assert len(set(ids))==1280 and set(ids)<=set(training)
            fit_ids, check_ids = ids[:1024], ids[1024:]
            status("fitting", fit=len(fit_ids), validation=len(check_ids))
            for n, idx in enumerate(ids):
                row = table.iloc[idx]
                mask = cv2.imdecode(np.frombuffer(z.read(by_id[int(row.image_id)]), np.uint8), cv2.IMREAD_UNCHANGED)
                target = align_label(mask, row)
                if n < len(fit_ids):
                    chosen = rng.choice(SIDE * SIDE, 192, replace=False)
                    features_list.append(features(pixels[idx]).reshape(SIDE * SIDE, -1)[chosen])
                    labels_list.append(target.ravel()[chosen])
                else:
                    check_masks.append(target)
        xs, ys = np.concatenate(features_list), np.concatenate(labels_list)
        if not .07 < ys.mean() < .9:
            raise ValueError("Unexpected foreground label frequency")
        with threadpool_limits(limits=1):
            learner = LogisticRegression(C=1., max_iter=400, random_state=42).fit(xs, ys)
        model = dict(coef=learner.coef_[0].tolist(), bias=float(learner.intercept_[0]), side=SIDE,
                     fit=len(fit_ids), validation=len(check_ids), source_md5=ARCHIVE_MD5,
                     fit_ids=table.iloc[fit_ids].image_id.astype(int).tolist(),
                     check_ids=table.iloc[check_ids].image_id.astype(int).tolist())
        scores = []
        for idx, target in zip(check_ids, check_masks):
            pred, _ = infer_small(pixels[idx], model)
            scores.append(2 * np.count_nonzero(pred & target) / max(1, int(pred.sum() + target.sum())))
        model["dice"] = float(np.mean(scores))
        if model["dice"] < .85:
            status("below_dice", dice=model["dice"], fit=len(fit_ids), validation=len(check_ids))
            return
        status("generating", dice=model["dice"], fit=len(fit_ids), validation=len(check_ids))
        partial = folder / "predicted.partial.npy"
        arrays = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(len(table), SIDE, SIDE))
        fallback = 0
        for idx, image in enumerate(pixels):
            arrays[idx], used = infer_small(image, model)
            fallback += int(used)
        arrays.flush()
        del arrays
        final = folder / "predicted.npy"
        partial.replace(final)
        model.update(fallback=fallback, cache_sha256=file_hash(final))
        save_json(folder / "model.json", model)
        status("ready", dice=model["dice"], fit=len(fit_ids), validation=len(check_ids), fallback=fallback)
    except Exception as error:
        status("failed", reason=f"{type(error).__name__}: {str(error)[:180]}")
        raise


if __name__ == "__main__":
    fit(Path(os.environ.get("FP4_ROOT", "/content/fp4")))
