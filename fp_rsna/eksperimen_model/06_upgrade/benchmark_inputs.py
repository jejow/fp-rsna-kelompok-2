"""Compare input variants with the frozen RSNA T02 checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import sys
import threading
import zipfile

import cv2
import numpy as np
import pandas as pd
import requests
import struct
import torch
import zlib

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "04_target_mae4"
TEAM = HERE.parent / "05_training_tim" / "hasil"
sys.path.insert(0, str(NATIVE))
from atlas_prior import delta_ci, estimate
import evaluate_final
from prepare_native import ARCHIVE, SIZE, download, hand_view

try:
    from colab_progress import report
except ModuleNotFoundError as error:
    if error.name != "colab_progress":
        raise

    def report(**fields):
        pass


class RangeReader(io.RawIOBase):
    """Read selected public ZIP members without persisting the archive."""
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.start = 0
        self.buffer = b""
        self.http = requests.Session()

    def close(self):
        self.http.close()
        super().close()

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {0: 0, 1: self.position, 2: SIZE}[whence] + offset
        return self.position

    def read(self, count=-1):
        if count < 0:
            count = SIZE - self.position
        start = self.position
        end = min(start + count, SIZE)
        if end <= start:
            return b""
        if end - start > 8_000_000:
            raise ValueError("Probe read exceeds its maximum range")
        if start < self.start or end > self.start + len(self.buffer):
            fetch_end = end if count >= 64 else min(SIZE, end + 131072)
            for attempt in range(3):
                try:
                    with self.http.get(self.url, headers={"Range": f"bytes={start}-{fetch_end-1}"},
                                       stream=True, timeout=(8, 18)) as response:
                        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{fetch_end-1}/{SIZE}":
                            raise IOError("Kaggle did not return the exact ZIP range")
                        data = response.raw.read(fetch_end - start)
                    if len(data) != fetch_end - start:
                        raise IOError("Incomplete ZIP range")
                    break
                except (OSError, requests.RequestException):
                    if attempt == 2:
                        raise
            self.start, self.buffer = start, data
        self.position = end
        return self.buffer[start - self.start:end - self.start]


def central_index(archive):
    members = archive.infolist()
    training = {int(Path(p.filename).stem): p for p in members
                if "boneage-training-dataset/" in p.filename and p.filename.endswith(".png")}
    if len(training) != 12611:
        raise ValueError("Wrong RSNA training archive")
    labels = next(p for p in members if Path(p.filename).name == "boneage-training-dataset.csv")
    return training, pd.read_csv(archive.open(labels)).set_index("id", verify_integrity=True)


def full_view(original, inverted):
    height, width = original.shape
    small = cv2.resize(original, (256, 256), interpolation=cv2.INTER_AREA)
    low, high = np.percentile(small, (.5, 99.5))
    if high <= low:
        low, high = original.min(), original.max()
    scale = 512 / max(height, width)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    view = np.clip((resized.astype(np.float32) - low) * (255 / max(high - low, 1)), 0, 255).astype(np.uint8)
    result = np.zeros((512, 512), np.uint8)
    x, y = (512 - w) // 2, (512 - h) // 2
    result[y:y+h, x:x+w] = 255 - view if inverted else view
    return result


def process(blob, row):
    im = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError(f"Unreadable radiograph {row.case_id}")
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    base, audit = hand_view(im)
    w, h, x, y, x2, y2, fallback, inverted = audit
    area = (x2-x)*(y2-y)/(w*h)
    offset = abs((x+x2)/(2*w)-.5)
    return base, full_view(im, inverted), area, offset, fallback, inverted


def sample_table(table):
    random = table.sample(n=48, random_state=620)
    area = (table.x2-table.x)*(table.y2-table.y)/(table.width*table.height)
    flagged = table.loc[area.lt(.5) & ~table.case_id.isin(random.case_id)]
    return pd.concat((random.assign(sample="random"), flagged.assign(sample="small-crop")), ignore_index=True)


def summarize(rows, print_rows=True):
    predictions = ["old", "full", "small-full", "offcenter-full", "disagreement-blend", "rotate-tta"]
    metrics = {}
    for name, data in rows.groupby("sample", sort=False):
        actual = data.actual.to_numpy()
        metrics[name] = {}
        base_error = np.abs(data.old_atlas.to_numpy() - actual)
        for key in predictions:
            error = np.abs(data[key+"_atlas"].to_numpy() - actual)
            delta, low, high = delta_ci(error, base_error)
            result = dict(n=len(data), tta_mae=float(np.abs(data[key]-actual).mean()),
                          atlas_mae=float(error.mean()), delta=delta, ci95=[low, high])
            metrics[name][key] = result
            if print_rows:
                print(name, key, json.dumps(result), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "hasil")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    evaluate_final.OUT = TEAM
    final = json.loads((TEAM / "model_final.json").read_text(encoding="utf-8"))
    table = pd.read_csv(NATIVE / "hasil/indeks_citra_native.csv.gz").query("partition == 'internal'")
    saved = pd.read_csv(TEAM / "T02-e15.csv.gz")[["case_id","prediction","actual"]]
    table = table.merge(saved, on="case_id", validate="one_to_one")
    if len(table) != 2523 or not np.array_equal(table.actual,table.bone_age_months):
        raise ValueError("Archived cases do not match the locked validation split")
    if args.pilot:
        table = sample_table(table)
    else:
        table = table.assign(sample="full")
    report(phase="dataset")
    url = None
    local = threading.local()
    if args.pilot:
        with requests.get(ARCHIVE, headers={"Range":"bytes=0-7"}, stream=True, timeout=(8,18)) as response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes 0-7/{SIZE}":
                raise IOError("RSNA byte-range endpoint unavailable")
            url = response.url
        with RangeReader(url) as handle, zipfile.ZipFile(handle) as archive:
            paths, labels = central_index(archive)
    else:
        evaluate_final.cv2.setNumThreads(1)
        cache = Path("/content/rsna-upgrade-cache")
        cache.mkdir(exist_ok=True)
        import prepare_native
        prepare_native.ROOT = cache
        path = download()
        with zipfile.ZipFile(path) as archive:
            paths, labels = central_index(archive)
    labels = labels.loc[table.image_id]
    if not np.array_equal(labels.boneage,table.actual) or not np.array_equal(labels.male.astype(int),table.male):
        raise ValueError("RSNA archive labels differ from the local split")

    def one(row):
        info = paths[row.image_id]
        if url is not None:
            if not hasattr(local, "reader"):
                local.reader = RangeReader(url)
            # The central directory was verified once and each entry carries its CRC.
            reader = local.reader
            reader.seek(info.header_offset)
            header = reader.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid ZIP member header")
            name_length, extra_length = struct.unpack_from("<HH", header, 26)
            reader.seek(info.header_offset + 30 + name_length + extra_length)
            compressed = reader.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                blob = zlib.decompress(compressed,-15)
            elif info.compress_type == zipfile.ZIP_STORED:
                blob = compressed
            else:
                raise ValueError("Unsupported ZIP compression")
            if zlib.crc32(blob) != info.CRC or len(blob) != info.file_size:
                raise ValueError("Invalid ZIP member contents")
        else:
            if not hasattr(local, "archive"):
                local.archive = zipfile.ZipFile(path)
            blob = local.archive.read(info.filename)
        return process(blob,row)

    model = evaluate_final.Predictor(final["checkpoint_files"][0],torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    priors = final["atlas_prior"]
    rows = []
    chunk = 16
    report(phase="validating", epoch=1)
    with ThreadPoolExecutor(max_workers=6 if args.pilot else 4) as pool:
        for start in range(0,len(table),chunk):
            selected = table.iloc[start:start+chunk]
            images = list(pool.map(one,selected.itertuples(index=False)))
            base, full, area, offset, _, _ = map(np.asarray,zip(*images))
            sex = selected.male.to_numpy()
            anchor = model.predict(base,sex)
            uncut = model.predict(full,sex)
            flipped = model.predict(np.ascontiguousarray(base[:,::-1,::-1]),sex)
            columns = {
                "old": anchor,
                "full": uncut,
                "small-full": np.where(area<.5, uncut, anchor),
                "offcenter-full": np.where((area<.5)&(offset>.125), uncut, anchor),
                "disagreement-blend": np.where((area<.5)&(np.abs(anchor-uncut)>=12),.5*(anchor+uncut),anchor),
                "rotate-tta": .5*(anchor+flipped),
            }
            data = selected[["case_id","actual","sample","male","prediction"]].copy()
            data["area"],data["offset"]=area,offset
            for key, prediction in columns.items():
                data[key] = prediction
                data[key+"_atlas"] = [estimate(priors,float(p),int(s)) for p,s in zip(prediction,sex)]
            rows.append(data)
            report(phase="validating",epoch=1,batch=len(rows),batches=(len(table)+chunk-1)//chunk)
            print(f"{min(start+chunk,len(table))}/{len(table)} paired predictions",flush=True)
    result=pd.concat(rows,ignore_index=True)
    replay=np.abs(result.old-result.prediction)
    if float(replay.max())>.5:
        raise ValueError(f"Frozen T02 replay failed: max {replay.max():.3f} months")
    metrics=summarize(result)
    if not args.pilot:
        inspected = {
            'rsna_2660', 'rsna_6936', 'rsna_5573', 'rsna_2531', 'rsna_9098', 'rsna_3737',
            'rsna_2158', 'rsna_2962', 'rsna_2061', 'rsna_3998', 'rsna_14596', 'rsna_5964',
        }
        inspected.update(sample_table(table).case_id)
        remaining = result.loc[~result.case_id.isin(inspected)].assign(sample='outside-pilot')
        metrics.update(summarize(remaining))
    args.output.mkdir(exist_ok=True,parents=True)
    result.to_csv(args.output/"prediksi.csv.gz",index=False)
    record=dict(pilot=args.pilot, replay_max_months=float(replay.max()), metrics=metrics)
    (args.output/"metrik.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
    print("Max T02 replay deviation",float(replay.max()),flush=True)
    official=metrics.get("full")
    if official:
        report(epoch=1,value=official["offcenter-full"]["atlas_mae"],
               metrics={key:v["atlas_mae"] for key,v in official.items()})


if __name__ == "__main__":
    main()
