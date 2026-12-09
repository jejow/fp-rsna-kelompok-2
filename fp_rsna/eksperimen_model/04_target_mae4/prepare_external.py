"""Prepare untouched external evaluation cohorts from their original PNG/JPEG archives."""
import hashlib
import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import requests

from prepare_native import hand_view

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "dataset"
PREP = DATA / "boneage_prepared"
OUT = DATA / "boneage_native_eval"
PIN = "e1484a2bc911bcb29f80681e7ef868798b8155d0b581c7736c2be3b0b6d67831"
OFFICIAL_URL = "https://www.kaggle.com/api/v1/datasets/download/arafat7r5/rsna-bone-age-dataset-02?datasetVersionNumber=1"
OFFICIAL_SIZE = 1108318827


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def official_archive():
    path=DATA/"RSNA/RSNA-validasi-native-v1.zip"
    if path.is_file() and path.stat().st_size==OFFICIAL_SIZE and zipfile.is_zipfile(path):
        return path
    temp=path.with_suffix(".zip.part")
    for attempt in range(4):
        start=temp.stat().st_size if temp.exists() else 0
        if start==OFFICIAL_SIZE and zipfile.is_zipfile(temp):
            temp.replace(path)
            return path
        headers={"Range":f"bytes={start}-{OFFICIAL_SIZE-1}"}
        try:
            with requests.get(OFFICIAL_URL,headers=headers,stream=True,timeout=(15,120)) as response:
                if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{OFFICIAL_SIZE-1}/{OFFICIAL_SIZE}":
                    raise ValueError(f"Inconsistent official archive range ({response.status_code})")
                with temp.open("ab") as stream:
                    for block in response.iter_content(2**20): stream.write(block)
            if temp.stat().st_size!=OFFICIAL_SIZE or not zipfile.is_zipfile(temp):
                raise IOError("Incomplete official archive")
            temp.replace(path)
            return path
        except (OSError,ValueError,requests.RequestException) as e:
            if attempt==3: raise RuntimeError(f"Cannot fetch RSNA validation v1 ({type(e).__name__})") from None
            time.sleep(2**attempt)


def validate_official(archive, split):
    table=pd.read_csv(archive.open("Bone Age Validation Set/Validation Dataset.csv"))
    keyed=table.set_index("Image ID").loc[split.image_id]
    assert len(keyed)==len(table)==len(split) and keyed.index.is_unique
    assert np.array_equal(keyed["Bone Age (months)"].to_numpy(),split.bone_age_months.to_numpy())
    flags=keyed["male"].astype(str).str.strip().str.lower().map({"true":1,"false":0,"1":1,"0":0,"m":1,"f":0,"male":1,"female":0})
    assert np.array_equal(flags.to_numpy(),split.male.to_numpy())


def create(key, split, archive_path, qc):
    target=OUT/f"{key}.npy"
    manifest=OUT/f"{key}.json"
    if target.exists() and manifest.exists():
        previous=json.loads(manifest.read_text())
        if previous["pipeline"]=="fp4-external-v1" and digest(target)==previous["sha256"]:
            return previous
    with zipfile.ZipFile(archive_path) as handle:
        if key=="rsna": validate_official(handle,split)
        files=[n for n in handle.namelist() if "__MACOSX" not in n and not Path(n).name.startswith("._")
               and Path(n).suffix.lower() in (".jpg",".jpeg",".png")]
        by_id={int(Path(n).stem):n for n in files if Path(n).stem.isdecimal()}
        assert len(by_id)==len(files) and set(split.image_id)<=set(by_id)
    names=split.case_id.tolist()
    quality=qc.loc[names]
    assert quality.index.is_unique
    size=len(split)
    tmp=OUT/f"{key}.partial.npy"
    arrays=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=(size,512,512))
    local=threading.local()
    def render(i):
        if not hasattr(local,"archive"): local.archive=zipfile.ZipFile(archive_path)
        row=split.iloc[i]
        record=quality.iloc[i]
        raw=local.archive.read(by_id[int(row.image_id)])
        original=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
        if original.ndim==3: original=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
        assert original.shape==(int(record.height),int(record.width))
        if key=="rhpe":
            x,y,x2,y2=map(int,[record.x0,record.y0,record.x1,record.y1])
            original=original[y:y2,x:x2]
            if str(record.inverted).lower() in ("true","1"):
                original=np.iinfo(original.dtype).max-original
            original=np.ascontiguousarray(np.rot90(original,k=int(record.rotation_ccw)//90))
        view,audit=hand_view(original,known_polarity=(key=="rhpe"))
        arrays[i]=view
        return audit[-2:]
    with ThreadPoolExecutor(max_workers=2) as pool:
        audits=list(pool.map(render,range(size)))
    arrays.flush()
    del arrays
    tmp.replace(target)
    s=split[["case_id","image_id","male","bone_age_months"]].copy()
    index=OUT/f"{key}-index.csv"
    s.to_csv(index,index=False)
    entry=dict(pipeline="fp4-external-v1",cohort=key,n=size,sha256=digest(target),index_sha256=digest(index),
               fallback=sum(a[0] for a in audits),inversions=sum(a[1] for a in audits))
    temp=manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(entry))
    temp.replace(manifest)
    print("EXTERNAL_READY",key,size,flush=True)
    return entry


def main():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    sums=PREP/"SHA256SUMS.txt"
    assert digest(sums)==PIN
    checked=dict(line.split("  ",1)[::-1] for line in sums.read_text().splitlines())
    assert digest(PREP/"audit/image_quality.csv")==checked["audit/image_quality.csv"]
    qc=pd.read_csv(PREP/"audit/image_quality.csv").set_index("case_id")
    sources=[("brasil","evaluation_external_brasil",429,DATA/"Brasil_Teodoro_2026/Data_UCI.zip"),
             ("rhpe","evaluation_rhpe",713,DATA/"RHPE_Kolombia/RHPE_validasi.zip")]
    with ThreadPoolExecutor(max_workers=1) as network:
        loading=network.submit(official_archive)
        for key,name,size,p in [*sources,("rsna","evaluation_rsna",1425,None)]:
            rel=f"splits/{name}.csv"
            assert digest(PREP/rel)==checked[rel]
            frame=pd.read_csv(PREP/rel)
            assert len(frame)==frame.case_id.nunique()==size
            create(key,frame,p or loading.result(),qc)


if __name__=="__main__":
    main()
