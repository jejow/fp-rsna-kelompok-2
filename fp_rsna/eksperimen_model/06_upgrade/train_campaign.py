"""Run a staged RSNA GPU campaign with the locked 2,523-case validation split."""
from dataclasses import dataclass
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "04_target_mae4"
TEAM = HERE.parent / "05_training_tim" / "hasil"
sys.path.insert(0, str(NATIVE))

import prepare_native
import train_native as trainer
from plan_fp4 import Trial
from atlas_prior import age_prior
from benchmark_inputs import full_view, central_index, report

TARGET = 4.0
OLD = 6.151010701545779
PROFILE = "01"
CAMPAIGN = "rsna-upgrade-training"
OUTPUT = "hasil_training"
ARCHIVE_LINK = None


class CandidateUnavailable(Exception):
    """A dependency for this arm failed while other candidates can continue."""


@dataclass(frozen=True)
class Arm:
    config: Trial
    guarded: bool
    screening: int


ARMS = (
    Arm(Trial("warm-old", init="Best-RSNA", batch=24), False, 4),
    Arm(Trial("warm-guard", init="Best-RSNA", batch=24), True, 4),
    Arm(Trial("convnext-512", model="convnext_tiny", size=512, init="ImageNet", batch=12), True, 8),
)


class GuardedPixels:
    def __init__(self, original, patches, index):
        self.original = original
        self.patches = patches
        self.index = index

    def __getitem__(self, ids):
        batch = self.original[ids]
        replacement = self.index[ids]
        use = replacement >= 0
        batch[use] = self.patches[replacement[use]]
        return batch


def use_full_view(width, height, x, y, x2, y2, *, min_offset=.125):
    area = (x2 - x) * (y2 - y) / (width * height)
    small = area < .5
    if min_offset is not None:
        small &= abs((x2 + x) / (2 * width) - .5) > min_offset
    return small


def make_patches(root, frame, *, min_offset=.125):
    use_full = use_full_view(frame.width, frame.height, frame.x, frame.y, frame.x2, frame.y2,
                             min_offset=min_offset)
    positions = np.flatnonzero(use_full)
    patches = np.empty((len(positions), 512, 512), dtype=np.uint8)
    index = np.full(len(frame), -1, dtype=np.int32)
    with zipfile.ZipFile(prepare_native.download()) as archive:
        names, _ = central_index(archive)
        for patch, pos in enumerate(positions):
            row = frame.iloc[pos]
            source = archive.read(names[row.image_id])
            image = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Unreadable radiograph {row.case_id}")
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            patches[patch] = full_view(image, bool(row.inverted))
            index[pos] = patch
    return positions, patches, index


def metric_predictions(values, sex, priors, *, sigma=8.):
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Atlas sigma must be positive and finite.")
    ages = np.arange(241, dtype=np.float64)
    distance = np.square(values[:, None] - ages)
    distance -= distance.min(axis=1, keepdims=True)
    with np.errstate(over="ignore"):
        mass = np.exp(-.5 * (np.sqrt(distance) / sigma)**2) * priors[sex]
    median = (mass.cumsum(1) >= mass.sum(1)[:, None] * .5).argmax(1)
    return median


def extract_validation_bundle(split_path, metadata):
    with zipfile.ZipFile(split_path) as splits:
        expected = {"train_a_rsna.csv": "train_sha256",
                    "validation_internal_rsna.csv": "validation_sha256"}
        for name, field in expected.items():
            if hashlib.sha256(splits.read(name)).hexdigest() != metadata[field]:
                raise ValueError(f"Wrong split hash: {name}")
        with splits.open("validation_internal_rsna.csv") as stream:
            return pd.read_csv(stream)


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU diperlukan")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    base = trainer.read(TEAM/"model_final.json")
    desc = base["checkpoint_files"][0]
    if any(arm.config.init == "Best-RSNA" for arm in ARMS) and trainer.artifact(TEAM/desc["file"]) != desc:
        raise ValueError("Hash bobot T02 tidak cocok")
    work = Path("/content")/CAMPAIGN
    data_root = work/"data"
    output = HERE/OUTPUT
    for folder in (work,data_root,output):
        folder.mkdir(exist_ok=True, parents=True)

    split_path = HERE/"splits_rsna.zip"
    locked = extract_validation_bundle(split_path, base)
    prepare_native.ROOT = data_root
    trainer.ROOT = data_root
    report(phase="dataset")
    if not (data_root/"data_ready.json").is_file():
        signed_source=ARCHIVE_LINK
        if signed_source is not None:
            os.environ["FP4_ARCHIVE_URL"]=signed_source.read_text(encoding="utf-8").strip()
            signed_source.unlink()
        os.environ["FP4_SPLITS"] = str(split_path)
        prepare_native.run()

    frame = pd.read_csv(data_root/"index.csv")
    valid = frame.loc[frame.partition.eq("internal")].reset_index(drop=True)
    columns = ["case_id","image_id","bone_age_months","male"]
    if len(valid)!=2523 or not valid[columns].equals(locked[columns].reset_index(drop=True)):
        raise ValueError("Data validation berbeda dari split terkunci")
    actual = valid.bone_age_months.to_numpy(np.float64)
    sex = valid.male.to_numpy(dtype=int)
    priors = np.asarray(base["atlas_prior"])
    train = frame.loc[frame.partition.eq("train")]
    if not np.array_equal(priors,age_prior(train.bone_age_months,train.male)):
        raise ValueError("Atlas berbeda dari data latih terkunci")
    positions, patches, patch_index = make_patches(data_root,frame)
    print("Guarded cases",len(positions), "validation",int((positions>=len(train)).sum()),flush=True)

    saved = trainer.save_json
    predict = trainer.predict
    data_class = trainer.Data
    log = {"target_strict": TARGET,"baseline":OLD,"n":len(valid),"guarded":len(positions),
           "gpu":torch.cuda.get_device_name(),"finished":False,
           "protocol": {"warm_start":"T02-e15", "LR_warm": .000055,
                        "LR_imagenet": .00035, "LR_skelex": .00002, "max_epochs": None,
                        "stop":"best raw or atlas MAE; patience 6; min delta .02"},
           "arms": {a.config.key: {"config":a.config.data(),"guarded":a.guarded,
                                  "screening":a.screening,"history":[]} for a in ARMS}}
    best = {}
    plotted_epoch = 0
    state = {}
    last_sent = None

    class PatchedData(data_class):
        def __init__(self):
            super().__init__()
            if state["arm"].guarded:
                self.pixels = GuardedPixels(self.pixels, patches, patch_index)

    def update(path, value):
        nonlocal last_sent
        saved(path,value)
        if path != trainer.STATE or not value.get("current") or not value.get("epoch"):
            return
        batch, total = value.get("batch",0), value.get("total_batches",0)
        current=(plotted_epoch,value["current"],value["epoch"],batch,total)
        if current != last_sent:
            report(phase="validating" if batch==total else "training",
                   epoch=plotted_epoch+1,batch=batch,batches=total)
            last_sent=current

    def predict_and_record(*args):
        report(phase="validating",epoch=plotted_epoch+1)
        p0,p=predict(*args)
        state["prediction"]=p.astype(np.float64)
        return p0,p

    def stopping_score(p, labels, sexes):
        p=p.astype(np.float64)
        return min(np.abs(p-labels).mean(),np.abs(metric_predictions(p,sexes,priors)-labels).mean())

    def selection():
        choices = []
        keys = list(best)
        for size in range(1, min(3,len(keys))+1):
            for members in itertools.combinations(keys,size):
                raw = np.mean([best[key]["raw"] for key in members],axis=0)
                atlas = metric_predictions(raw,sex,priors)
                for value, uses_atlas in ((raw,False),(atlas,True)):
                    score = float(np.abs(value-actual).mean())
                    choices.append((score,len(members),members,uses_atlas,raw,value))
        return min(choices,key=lambda item:item[:4])

    def on_epoch(epoch,last,info):
        nonlocal plotted_epoch
        key=state["arm"].config.key
        raw=state.pop("prediction")
        atlas=metric_predictions(raw,sex,priors)
        tta=float(np.abs(raw-actual).mean())
        adjusted=float(np.abs(atlas-actual).mean())
        score=min(tta,adjusted)
        plotted_epoch+=1
        row={"arm":key,"epoch":epoch,"tta_mae":tta,"atlas_mae":adjusted,
             "seconds":info["history"][-1]["seconds"],"lr":info["history"][-1]["lr"]}
        log["arms"][key]["history"].append(row)
        if key not in best or (score,epoch)<(best[key]["mae"],best[key]["epoch"]):
            checkpoint = last.parent/"retained.pt"
            payload = torch.load(last,map_location="cpu",weights_only=True)
            retained = {name:payload[name] for name in ("config","model","mu","sd")}
            retained.update(epoch=epoch,mae=tta,guarded=state["arm"].guarded)
            trainer.save_model(checkpoint,retained)
            best[key] = dict(mae=score,epoch=epoch,raw=raw,checkpoint=checkpoint)
        chosen=selection()
        log["best"]={"mae":chosen[0],"arms":list(chosen[2]),"atlas":chosen[3]}
        log["target_reached"]=chosen[0]<TARGET
        report(epoch=plotted_epoch,value=score,metrics={"MAE TTA":tta,"MAE atlas":adjusted,
               "MAE terbaik kampanye":chosen[0]},lr=row["lr"],seconds=row["seconds"])
        saved(output/"kampanye.json",log)
        print(json.dumps({**row,"best_campaign":log["best"]}),flush=True)
        if log["target_reached"]:
            info["early_stop"]=True

    def train_arm(arm,limit):
        trainer.OUT=work/arm.config.key
        trainer.OUT.mkdir(exist_ok=True)
        trainer.STATE=trainer.OUT/"progress.json"
        if not trainer.STATE.exists() and arm.config.init=="Best-RSNA":
            target=trainer.OUT/desc["file"]
            if not target.exists():
                shutil.copyfile(TEAM/desc["file"],target)
            saved(trainer.STATE,{"started":trainer.now(),"trials":{},"ensembles":[],"stage":"setup",
                                "extension_source":{"best":desc,"key":"T02"}})
        state["arm"]=arm
        if limit is not None:
            trainer.FINAL=limit
        print("Training",arm.config.key,"until",limit if limit is not None else "early stopping",flush=True)
        try:
            trainer.run(independent=arm.config,session=CAMPAIGN,profile=PROFILE,on_epoch=on_epoch,
                        until_plateau=limit is None,stopping_score=stopping_score,keep_latest=True)
        except (torch.cuda.OutOfMemoryError, FloatingPointError, CandidateUnavailable) as error:
            log["arms"][arm.config.key]["error"]=type(error).__name__
            saved(output/"kampanye.json",log)
            print(arm.config.key,type(error).__name__,flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()

    trainer.Data = PatchedData
    trainer.save_json = update
    trainer.predict = predict_and_record
    if any((work/arm.config.key/"progress.json").exists() for arm in ARMS):
        raise RuntimeError("Jalankan kampanye baru pada runtime baru. Simpan artefak dari percobaan sebelumnya.")
    for arm in ARMS:
        train_arm(arm,arm.screening)
        if log.get("target_reached"):
            break
    if not best:
        raise RuntimeError("Tidak ada epoch yang selesai")
    if not log.get("target_reached"):
        eligible = [arm for arm in ARMS if arm.config.key in best and
                    "error" not in log["arms"][arm.config.key]]
        eligible.sort(key=lambda arm: best[arm.config.key]["mae"])
        for arm in eligible:
            train_arm(arm,None)
            if log.get("target_reached"):
                break

    score, count, members, atlas, raw, final = selection()
    result=pd.DataFrame({"case_id": valid.case_id,"actual":actual,"raw":raw,"prediction":final})
    result.to_csv(output/"prediksi.csv.gz",index=False)
    log["best"]["epochs"]=[best[key]["epoch"] for key in members]
    log["finished"]=True
    log["improves_t02"]=score<OLD
    saved(output/"kampanye.json",log)
    with zipfile.ZipFile(output/"kandidat.zip","w",compression=zipfile.ZIP_STORED) as archive:
        for key in members:
            archive.write(best[key]["checkpoint"],f"{key}.pt")
        archive.write(output/"kampanye.json","kampanye.json")
        archive.write(output/"prediksi.csv.gz","prediksi.csv.gz")
        if atlas:
            archive.writestr("atlas_prior.json",json.dumps(base["atlas_prior"]))


if __name__=="__main__":
    run()
