"""Evaluate the locked internal winner on external data. Optional --wait uses no chat polling."""
import argparse
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from filelock import FileLock, Timeout
from torch.nn import functional as F

from atlas_prior import age_prior, estimate, delta_ci
from plan_fp4 import Trial
from prepare_external import OUT as EXTERNAL, PREP, digest
from train_native import Network

HERE=Path(__file__).resolve().parent
OUT=HERE/"hasil"
LOG=HERE/"Log_Eksperimen_Sementara.md"
COHORTS={"rsna":("Validasi resmi RSNA",1425),"rhpe":("RHPE",713),
         "brasil":("Brasil",429),"rsna200":("Uji RSNA konsensus",200)}


def atomic(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(data,encoding="utf-8")
    os.replace(temp,path)


class Predictor:
    def __init__(self,desc,device):
        path=OUT/desc["file"]
        assert digest(path)==desc["sha256"] and path.stat().st_size==desc["bytes"]
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        self._load_checkpoint(checkpoint, device)

    @classmethod
    def from_checkpoint(cls, checkpoint, device):
        predictor = cls.__new__(cls)
        predictor._load_checkpoint(checkpoint, device)
        return predictor

    def _load_checkpoint(self, checkpoint, device):
        self.cfg=Trial(**checkpoint["config"])
        self.mu,self.sd=checkpoint["mu"],checkpoint["sd"]
        self.epoch=checkpoint["epoch"]
        self.mask_model=checkpoint.get("mask_model")
        if self.cfg.method=="hand_mask" and not self.mask_model:
            raise ValueError("Missing fitted training mask preprocessor")
        self.device=device
        self.net=Network(self.cfg,pretrained=False).eval()
        self.net.load_state_dict(checkpoint["model"],strict=True)
        self.net.to(device=device,memory_format=torch.channels_last)
        self.mean,self.std=[torch.tensor(x,device=device).view(1,3,1,1) for x in
                            ([.485,.456,.406],[.229,.224,.225])]
        self.contrast=cv2.createCLAHE(2.,(8,8)) if self.cfg.clahe else None

    @torch.inference_mode()
    def predict(self,gray,male):
        batch=8 if self.device.type=="cpu" else self.cfg.batch
        result=[]
        for i in range(0,len(male),batch):
            a=np.array(gray[i:i+batch],copy=True)
            if self.mask_model is not None:
                from hand_mask import infer_small, suppress_background
                for j,im in enumerate(a):
                    a[j]=suppress_background(im,infer_small(im,self.mask_model)[0])
            if self.contrast is not None:
                for j,im in enumerate(a):
                    high=cv2.addWeighted(im,.5,self.contrast.apply(im),.5,0)
                    high[im==0]=0
                    a[j]=high
            x=torch.from_numpy(a).to(self.device).unsqueeze(1).float().div_(255)
            if self.cfg.size!=512:
                x=F.interpolate(x,(self.cfg.size,self.cfg.size),mode="bilinear",align_corners=False,antialias=True)
            x=((x-self.mean)/self.std).contiguous(memory_format=torch.channels_last)
            sex=torch.as_tensor(male[i:i+batch],dtype=torch.long,device=self.device)
            with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=="cuda"):
                p,_=self.net(x,sex)
                q,_=self.net(x.flip([-1]),sex)
            if self.device.type == "cuda" and not (torch.isfinite(p).all() and torch.isfinite(q).all()):
                p, _ = self.net(x.float(), sex)
                q, _ = self.net(x.float().flip([-1]), sex)
            if not (torch.isfinite(p).all() and torch.isfinite(q).all()):
                raise FloatingPointError(f"Invalid predictions for {self.cfg.key}")
            p,q=(v.float()*self.sd+self.mu for v in (p,q))
            result.append(((p+q)*.5).clamp_min(0).cpu().numpy())
        return np.concatenate(result)


def check_replay(model):
    split=pd.read_csv(PREP/"splits/validation_internal_rsna.csv").set_index("case_id")
    with zipfile.ZipFile(OUT/"probe_internal.zip") as archive:
        keys=[Path(f).stem for f in archive.namelist()]
        assert len(set(keys))==len(keys)==8 and set(keys)<=set(split.index)
        pixels=np.stack([np.frombuffer(archive.read(key+".gray"),np.uint8).reshape(512,512) for key in keys])
    reference=pd.read_csv(OUT/f"{model.cfg.key}-e{model.epoch:02}.csv.gz").set_index("case_id")
    pred=model.predict(pixels,split.loc[keys,"male"].to_numpy())
    gap=float(np.max(np.abs(pred-reference.loc[keys,"prediction"].to_numpy())))
    if not np.isfinite(gap) or gap>.5: raise ValueError("CPU/GPU replay differs by more than 0.5 months")
    return gap


def interval(errors):
    rng=np.random.default_rng(42)
    boot=np.concatenate([errors[rng.integers(0,len(errors),(100,len(errors)))].mean(1) for _ in range(30)])
    return np.quantile(boot,[.025,.975]).tolist()


def report(result):
    def fmt(n):return f"{n:.3f}".replace(".",",")
    marker="<!-- FP4 EXTERNAL BEGIN -->"
    end="<!-- FP4 EXTERNAL END -->"
    lines=[marker,"## Evaluasi kandidat terkunci","",
           f"Pilihan menurut validasi internal adalah **{result['name']}** dengan MAE {fmt(result['internal_mae'])} bulan. "
           "Bobot dan aturan postproses dikunci sebelum menghitung hasil berikut. Interval menggunakan 3.000 sampel ulang kasus.",
           "","| Kohort | n | MAE [IK 95%] | Δ terhadap ResNet50 FP [IK 95%] |",
           "| --- | ---: | ---: | ---: |"]
    for row in result["cohorts"]:
        diff="—" if "delta" not in row else f"{fmt(row['delta'])} [{fmt(row['delta_ci'][0])} hingga {fmt(row['delta_ci'][1])}]"
        lines.append(f"| {COHORTS[row['key']][0]} | {row['n']} | {fmt(row['mae'])} [{fmt(row['ci'][0])} hingga {fmt(row['ci'][1])}] | {diff} |")
    lines+=["","Uji konsensus 200 citra memakai label desimal yang dirilis bersama Deeplasia dan seluruh ID berada di luar split FP latih dan validasi. "
            "Pencapaian target utama tetap dinilai pada 2.523 radiograf internal. [Rujukan label](https://github.com/aimi-bonn/Deeplasia/blob/b010cff8693f6471/data/rsna_test.csv)",
            "",end]
    previous=LOG.read_text(encoding="utf-8")
    before,found,rest=previous.partition(marker)
    tail=rest.partition(end)[2] if found else "\n"
    atomic(LOG,before.rstrip()+"\n\n"+"\n".join(lines)+tail)


def evaluate(chosen):
    frozen=OUT/"pilihan_terkunci.json"
    identity={k:chosen[k] for k in ("name","mae","atlas","weights","epochs","predictions","checkpoint_files")}
    if frozen.exists() and json.loads(frozen.read_text())!=identity:
        raise ValueError("The pre-existing external evaluation used another candidate")
    internal=pd.read_csv(PREP/"splits/validation_internal_rsna.csv").set_index("case_id")
    if not chosen["weights"]:
        raise ValueError("Native model weights are required")
    chosen_cases=pd.read_csv(OUT/chosen["predictions"]).set_index("case_id")
    assert chosen_cases.index.is_unique and set(chosen_cases.index)==set(internal.index)
    internal_mae=float(np.abs(chosen_cases.loc[internal.index,"prediction"]-internal.bone_age_months).mean())
    assert abs(internal_mae-chosen["mae"])<1e-5
    atomic(frozen,json.dumps(identity,indent=2,allow_nan=False))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    cv2.setNumThreads(1)
    estimators=[Predictor(v,device) for v in chosen["checkpoint_files"]]
    assert len(estimators)==len(chosen["weights"])>0
    gaps=[check_replay(m) for m in estimators]
    train=pd.read_csv(PREP/"splits/train_a_rsna.csv")
    priors=age_prior(train.bone_age_months,train.male) if chosen["atlas"] else None
    baseline=pd.read_csv(HERE/"prediksi_acuan_224.csv.gz").set_index("case_id")
    entries=[]
    for key,(_,n) in COHORTS.items():
        m=json.loads((EXTERNAL/f"{key}.json").read_text())
        pix,index=EXTERNAL/f"{key}.npy",EXTERNAL/f"{key}-index.csv"
        assert digest(pix)==m["sha256"] and digest(index)==m["index_sha256"]
        df=pd.read_csv(index)
        assert len(df)==df.case_id.nunique()==n==m["n"]
        a=np.load(pix,mmap_mode="r")
        assert a.shape==(n,512,512) and a.dtype==np.uint8
        sex=df.male.to_numpy()
        preds=np.mean(np.stack([model.predict(a,sex) for model in estimators]).astype(np.float64),axis=0)
        df["raw"]=preds
        if priors:
            preds=np.array([estimate(priors,float(p),int(s)) for p,s in zip(preds,sex)])
        assert np.isfinite(preds).all()
        df["prediction"]=preds
        actual=df.bone_age_months.to_numpy()
        errors=np.abs(preds-actual)
        row=dict(key=key,n=n,mae=float(errors.mean()),ci=interval(errors),rmse=float(np.sqrt(((preds-actual)**2).mean())),
                 bias=float((preds-actual).mean()))
        if key!="rsna200":
            base=baseline.loc[df.case_id]
            assert np.array_equal(base.actual.to_numpy(),actual) and set(base.cohort)=={key}
            delta,lo,hi=delta_ci(errors,np.abs(base.resnet50.to_numpy()-actual))
            row.update(delta=delta,delta_ci=[lo,hi])
        out=OUT/f"akhir-{key}.csv.gz"
        temp=out.with_suffix(".tmp")
        df.to_csv(temp,index=False,compression="gzip")
        temp.replace(out)
        entries.append(row)
        print("External evaluation complete",key,n,flush=True)
    result=dict(name=chosen["name"],internal_mae=internal_mae,device=str(device),cpu_gpu_max_months=gaps,cohorts=entries)
    atomic(OUT/"hasil_akhir.json",json.dumps(result,indent=2,allow_nan=False))
    report(result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    selected=OUT/"pilihan_internal.json"
    lock=FileLock(OUT/".evaluation.lock",timeout=0)
    try:
        with lock:
            print("External evaluator ready. Waiting for the locked model and all four cohorts.",flush=True)
            while True:
                choice=json.loads(selected.read_text()) if selected.is_file() else {}
                if choice.get("final") and all((EXTERNAL/f"{k}.json").is_file() for k in COHORTS):
                    break
                if choice.get("runtime_status") in ("failed", "paused") or not args.wait:
                    return
                time.sleep(60)
            completed=OUT/"hasil_akhir.json"
            if completed.is_file():
                previous=json.loads(completed.read_text())
                frozen=json.loads((OUT/"pilihan_terkunci.json").read_text())
                if previous["name"]==choice["name"] and abs(previous["internal_mae"]-choice["mae"])<1e-5 and all(
                        frozen[k]==choice[k] for k in frozen) and all(
                        (OUT/f"akhir-{k}.csv.gz").is_file() for k in COHORTS):
                    report(previous)
                    return
            evaluate(choice)
    except Timeout:
        return


if __name__=="__main__":
    main()
