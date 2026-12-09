"""Verify the locked FP split against the native RSNA PNGs and prepare 512 px inputs."""
import hashlib
import io
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import pandas as pd
import requests

ROOT = Path(os.environ.get("FP4_ROOT", "/content/fp4"))
ARCHIVE = "https://www.kaggle.com/api/v1/datasets/download/kmader/rsna-bone-age?datasetVersionNumber=2"
ARCHIVE_API = "https://api.kaggle.com/v1/datasets/download/kmader/rsna-bone-age?datasetVersionNumber=2"
SIZE = 9972356463
TRAIN_SHA = "ae8c53ac0edebfbf95a9207b9c7859309efb53b6e081b604dbe3564ae7612b6b"
VAL_SHA = "92e9ffb398ed51b8a0a22b5c45f5bc38bef10d3753ecc81c98317a8d49aa2970"


def archive_url(signed_fallback=None):
    failures = []
    urls = [ARCHIVE_API, ARCHIVE]
    if signed_fallback:
        parsed = urlsplit(signed_fallback)
        if parsed.scheme != "https" or parsed.hostname != "storage.googleapis.com" or parsed.username:
            raise ValueError("Unexpected Kaggle storage URL")
        urls.insert(0,signed_fallback)
    for attempt in range(3):
        for url in urls:
            try:
                with requests.get(url, headers={"Range": "bytes=0-7"}, stream=True, timeout=(15, 45)) as response:
                    if (response.status_code == 206 and response.headers.get("Content-Range") == f"bytes 0-7/{SIZE}"
                            and response.raw.read(4) == b"PK\x03\x04"):
                        return response.url
                    failures.append(str(response.status_code))
            except requests.RequestException as error:
                failures.append(type(error).__name__)
        if attempt < 2:
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"RSNA v2 unavailable at both Kaggle endpoints ({', '.join(failures)})")


def download():
    if archive_file := os.environ.get("FP4_ARCHIVE_FILE"):
        local = Path(archive_file)
        if local.is_file() and local.stat().st_size == SIZE and zipfile.is_zipfile(local):
            return local
        raise ValueError("Pilih arsip Kaggle RSNA Bone Age versi 2 yang utuh.")
    target = ROOT / "rsna-v2.zip"
    if target.is_file() and target.stat().st_size == SIZE and zipfile.is_zipfile(target):
        return target
    signed_fallback = os.environ.get("FP4_ARCHIVE_URL")
    signed = archive_url(signed_fallback)
    signed_lock = threading.Lock()
    partial = ROOT / "rsna-v2.partial"
    marks = ROOT / "ranges"
    marks.mkdir(exist_ok=True)
    step = 32 * 2**20
    write_lock = threading.Lock()
    resume = partial.is_file() and partial.stat().st_size == SIZE
    if not resume:
        for start in range(0, SIZE, step):
            (marks / str(start)).unlink(missing_ok=True)
    with partial.open("r+b" if resume else "w+b", buffering=0) as out:
        out.truncate(SIZE)
        def fetch(start):
            nonlocal signed
            end = min(start + step, SIZE) - 1
            mark = marks / str(start)
            if mark.exists():
                return
            for attempt in range(4):
                try:
                    url = signed
                    with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True,
                                      timeout=(15, 90)) as part:
                        if part.status_code in (401,403,404) and attempt < 3:
                            with signed_lock:
                                if signed == url:
                                    signed = archive_url(signed_fallback)
                            continue
                        if part.status_code != 206 or part.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                            raise ValueError(f"Invalid range response {part.status_code}")
                        position = start
                        for chunk in part.iter_content(2**20):
                            with write_lock:
                                out.seek(position)
                                if out.write(chunk) != len(chunk):
                                    raise IOError("Short write")
                            position += len(chunk)
                        if position != end + 1:
                            raise IOError("Incomplete range")
                    mark.touch()
                    return
                except (ValueError, OSError, requests.RequestException) as error:
                    if attempt == 3:
                        raise RuntimeError(f"RSNA range {start} failed ({type(error).__name__})") from None
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i, _ in enumerate(pool.map(fetch, range(0, SIZE, step)), 1):
                if i % 32 == 0:
                    print("Archive", round(100 * min(i * step, SIZE) / SIZE), "%", flush=True)
    if not zipfile.is_zipfile(partial):
        raise ValueError("Invalid ZIP directory")
    partial.replace(target)
    return target


def hand_view(original, size=512, known_polarity=False):
    h, w = original.shape
    # Downsample only for localization. Sample percentiles independent of the age label.
    small = cv2.resize(original, (256, 256), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, (.5, 99.5))
    if hi <= lo:
        lo, hi = float(original.min()), float(original.max())
    scaled = np.clip((small.astype(np.float32) - lo) * (255 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
    bars = np.concatenate((scaled[:8].ravel(), scaled[-8:].ravel(), scaled[:, :8].ravel(), scaled[:, -8:].ravel()))
    invert = not known_polarity and np.median(bars) > max(135, np.median(scaled[50:205, 50:205]) + 25)
    if invert:
        scaled = 255 - scaled
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (scaled > max(8, .48 * otsu)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    box = (0, 0, w, h)
    fallback = True
    if len(stats) > 1:
        x, y, dx, dy, area = stats[1 + np.argmax(stats[1:, 4])]
        if area > .065 * 256**2 and dx >= 65 and dy >= 105:
            mx, my = max(7, .075 * dx), max(7, .075 * dy)
            box = (max(0, int((x-mx)*w/256)), max(0, int((y-my)*h/256)),
                   min(w, int(np.ceil((x+dx+mx)*w/256))), min(h, int(np.ceil((y+dy+my)*h/256))))
            fallback = False
    x, y, x2, y2 = box
    crop = original[y:y2, x:x2]
    ch, cw = crop.shape
    factor = size / max(ch, cw)
    dims = max(1, round(cw * factor)), max(1, round(ch * factor))
    resized = cv2.resize(crop, dims, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    resized = np.clip((resized.astype(np.float32)-lo) * (255 / max(hi-lo, 1)), 0, 255).astype(np.uint8)
    if invert:
        resized = 255 - resized
    result = np.zeros((size, size), np.uint8)
    left, top = (size-dims[0])//2, (size-dims[1])//2
    result[top:top+dims[1], left:left+dims[0]] = resized
    return result, (w, h, *box, int(fallback), int(invert))


def run():
    ROOT.mkdir(exist_ok=True)
    archive = download()
    cv2.setNumThreads(1)
    frames = []
    with zipfile.ZipFile(os.environ.get("FP4_SPLITS", "/content/fp4_splits.zip")) as splits:
        for split, name, digest in [("train", "train_a_rsna", TRAIN_SHA), ("internal", "validation_internal_rsna", VAL_SHA)]:
            raw = splits.read(name + ".csv")
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Changed split {name}")
            frames.append(pd.read_csv(io.BytesIO(raw)).assign(partition=split))
        (ROOT / "baseline.csv.gz").write_bytes(splits.read("prediksi_acuan_224.csv.gz"))
    frame = pd.concat(frames, ignore_index=True)
    assert len(frame) == frame.case_id.nunique() == 12611 and len(frames[0]) == 10088
    with zipfile.ZipFile(archive) as z:
        files = [p for p in z.namelist() if "boneage-training-dataset/" in p and p.lower().endswith(".png")]
        paths = {int(Path(p).stem): p for p in files}
        assert len(paths) == len(files) == len(frame) and set(paths) == set(frame.image_id)
        labels = pd.read_csv(z.open(next(n for n in z.namelist() if Path(n).name == "boneage-training-dataset.csv"))).set_index("id")
        rows = labels.loc[frame.image_id]
        assert np.array_equal(rows.boneage.to_numpy(), frame.bone_age_months.to_numpy())
        assert np.array_equal(rows.male.astype(int).to_numpy(), frame.male.to_numpy())
    image_path = ROOT / "pixels.partial.npy"
    array = np.lib.format.open_memmap(image_path, mode="w+", dtype="uint8", shape=(len(frame),512,512))
    local = threading.local()
    def one(item):
        idx, image_id = item
        if not hasattr(local, "reader"):
            local.reader = zipfile.ZipFile(archive)
        raw = local.reader.read(paths[image_id])
        original = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if original.ndim == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        image, audit = hand_view(original)
        array[idx] = image
        return audit
    audit = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for record in pool.map(one, enumerate(frame.image_id)):
            audit.append(record)
            if len(audit) % 2000 == 0:
                print("Native images", len(audit), flush=True)
    array.flush()
    del array
    audit = pd.DataFrame(audit, columns="width height x y x2 y2 fallback inverted".split())
    frame = pd.concat([frame[["case_id","image_id","bone_age_months","male","partition"]], audit], axis=1)
    assert min(frame.height.median(), frame.width.median()) > 224
    frame.to_csv(ROOT/"index.csv", index=False)
    image_path.replace(ROOT/"pixels.npy")
    meta = dict(source="kmader/rsna-bone-age/2", archive_bytes=SIZE, n=len(frame), train=10088, internal=2523,
                width_median=float(frame.width.median()), height_median=float(frame.height.median()),
                crop_fallback=int(frame.fallback.sum()), inverted=int(frame.inverted.sum()),
                train_sha=TRAIN_SHA, val_sha=VAL_SHA, pipeline="hand-view-512-v1")
    (ROOT/"data_ready.json").write_text(json.dumps(meta))
    print("FP4_DATA_READY", json.dumps(meta), flush=True)


if __name__ == "__main__":
    run()
