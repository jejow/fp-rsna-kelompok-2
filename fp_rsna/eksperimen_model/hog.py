"""A handcrafted image comparator with the same IDs and evaluation views."""
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F


def hog_input(gray, resolution, descriptor):
    view = gray[:, None].float().div_(255)
    if resolution != 224:
        view = F.interpolate(view,(resolution,resolution),mode="bilinear",align_corners=False,antialias=True)
        view = F.interpolate(view,(224,224),mode="bilinear",align_corners=False,antialias=True)
    small = F.interpolate(view,(112,112),mode="bilinear",align_corners=False,antialias=True)
    images = small.mul_(255).round_().clamp_(0,255).byte().squeeze(1).numpy()
    return np.stack([descriptor.compute(img).ravel() for img in images])


def fit_hog_controls(root, frames, output, evaluate=True):
    descriptor = cv2.HOGDescriptor((112,112),(32,32),(16,16),(16,16),9)
    arrays = {}
    tables = {}
    for cohort in ("B","internal","rsna","rhpe","brasil"):
        if not evaluate and cohort not in ("B","internal"):
            continue
        f = frames[cohort]
        for res in ((224,) if cohort=="B" or not evaluate else (224,168,112)):
            X = np.empty((len(f),descriptor.getDescriptorSize()+1),np.float32)
            for name, g in f.groupby("array_file",sort=False):
                if name not in arrays:
                    arrays[name] = np.load(root/name,mmap_mode="r")
                for at in range(0,len(g),128):
                    batch = g.iloc[at:at+128]
                    gray = torch.from_numpy(arrays[name][batch.array_row.to_numpy()])
                    X[batch.index,:-1] = hog_input(gray,res,descriptor)
            X[:,-1] = f.male
            tables[cohort,res] = X
    preds = {}
    ids = pd.Index(frames["B"].case_id)
    for regime in ("A","B"):
        train = frames[regime]
        rows = ids.get_indexer(train.case_id)
        assert np.all(rows>=0)
        X = tables["B",224][rows]
        scale = StandardScaler().fit(X)
        ridge = Ridge(alpha=32.,solver="cholesky").fit(scale.transform(X),train.bone_age_months.to_numpy(dtype=np.float32))
        torch.save(dict(kind="hog",center=torch.tensor(scale.mean_,dtype=torch.float32),
                        spread=torch.tensor(scale.scale_,dtype=torch.float32),coef=torch.tensor(ridge.coef_),
                        intercept=float(ridge.intercept_),regime=regime), output/f"hog_{regime}.pt")
        for (cohort,res),features in tables.items():
            if cohort != "B":
                preds[regime,cohort,res] = np.maximum(0,ridge.predict(scale.transform(features)))
    return preds

