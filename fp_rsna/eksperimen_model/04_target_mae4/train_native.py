"""Train and promote native-resolution bone-age regressors on the locked FP split."""
import hashlib
from itertools import count
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torchvision.models import (ConvNeXt_Tiny_Weights, EfficientNet_B0_Weights, EfficientNet_B3_Weights,
                                ResNet50_Weights, convnext_tiny, efficientnet_b0, efficientnet_b3, resnet50)

from plan_fp4 import (EXTEND, FINAL, FOLLOWUP, FOLLOWUP_DELTA, MIN_DELTA, PATIENCE,
                      PROFILE, PROMOTE, RUN_ID, SCREEN, TARGET, TRIALS, plateau)

ROOT = Path(os.environ.get("FP4_ROOT", "/content/fp4"))
OUT = Path(os.environ.get("FP4_OUT", str(ROOT / "out")))
STATE = OUT / "progress.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def save_model(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def artifact(path):
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(file=path.name, bytes=path.stat().st_size, sha256=sha)


def initial_weights(name):
    record = read(Path("/content/fp4_weights.json"))[name]
    path = ROOT / (name + "-starting.pt")
    if not path.is_file():
        temp = path.with_suffix(".tmp")
        h = hashlib.sha256()
        with temp.open("wb") as out:
            for part in record["parts"]:
                data = (Path("/content") / part).read_bytes()
                h.update(data)
                out.write(data)
        assert h.hexdigest() == record["sha256"]
        temp.replace(path)
    assert artifact(path)["sha256"] == record["sha256"]
    return torch.load(path, map_location="cpu", weights_only=True)


class Network(nn.Module):
    def __init__(self, config, pretrained):
        super().__init__()
        if config.model == "resnet50":
            base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.encoder, channels = nn.Sequential(*list(base.children())[:-2]), 2048
        elif config.model == "efficientnet_b0":
            base = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
            self.encoder, channels = base.features, 1280
        elif config.model == "convnext_tiny":
            base = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
            self.encoder, channels = base.features, 768
        else:
            assert config.model == "efficientnet_b3"
            base = efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None)
            self.encoder, channels = base.features, 1536
        self.sex = nn.Embedding(2, 8)
        self.head = nn.Sequential(nn.Linear(channels * 9 + 8, 128), nn.LayerNorm(128), nn.SiLU(),
                                  nn.Dropout(.2), nn.Linear(128, 1))
        self.aux = nn.Linear(128, 81) if config.method == "distribution" else None
        self.uncertainty = nn.Linear(128, 1) if config.method == "uncertainty" else None
        if self.uncertainty is not None:
            nn.init.zeros_(self.uncertainty.weight)
            nn.init.zeros_(self.uncertainty.bias)
        self.bilinear_projection = None
        if config.method == "bilinear":
            self.bilinear_projection = nn.Conv2d(channels, 32, 1, bias=False)
            self.bilinear_readout = nn.Linear(32 * 32, 1)
            nn.init.zeros_(self.bilinear_readout.weight)
            nn.init.zeros_(self.bilinear_readout.bias)
        self.gate = nn.Conv2d(channels, 1, 1) if config.method == "spatial" else None
        self.region = None
        if config.method == "global_local":
            assert config.model == "resnet50"
            self.region = nn.Conv2d(1024, 3, 1)
            self.local_head = nn.Sequential(nn.Linear(1024*3,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,1))
            nn.init.zeros_(self.local_head[-1].weight)
            nn.init.zeros_(self.local_head[-1].bias)
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x, male):
        if self.region is not None:
            f=x
            for i,layer in enumerate(self.encoder):
                f=layer(f)
                if i==6:
                    maps=self.region(f).flatten(2).softmax(-1)
                    local=torch.bmm(maps,f.flatten(2).transpose(1,2)).flatten(1)
        else:
            f=self.encoder(x)
        if self.gate is not None:
            f = f * (2 * self.gate(f).sigmoid())
        grid = F.adaptive_avg_pool2d(f, 3).flatten(1)
        feat = torch.cat((grid, self.sex(male)), 1)
        for i in range(4):
            feat = self.head[i](feat)
        score=self.head[4](feat).flatten()
        if self.region is not None:
            score=score+self.local_head(local).flatten()
        if self.bilinear_projection is not None:
            projected = self.bilinear_projection(f).flatten(2)
            with torch.autocast(projected.device.type, enabled=False):
                projected = projected.float()
                gram = projected.bmm(projected.transpose(1, 2)) / projected.shape[-1]
                pooled = gram.sign() * (gram.abs() + 1e-6).sqrt()
                pooled = F.normalize(pooled.flatten(1), dim=1)
            score = score + self.bilinear_readout(pooled).flatten()
        if self.uncertainty is not None:
            return score, self.uncertainty(feat).flatten()
        return score, self.aux(feat) if self.aux is not None else None


class Data:
    def __init__(self):
        meta = read(ROOT / "data_ready.json")
        self.frame = pd.read_csv(ROOT / "index.csv")
        self.train = np.flatnonzero(self.frame.partition.eq("train"))
        self.val = np.flatnonzero(self.frame.partition.eq("internal"))
        assert len(self.train) == meta["train"] == 10088 and len(self.val) == meta["internal"] == 2523
        assert self.frame.case_id.is_unique and self.frame.male.isin((0, 1)).all()
        self.pixels = np.load(ROOT/"pixels.npy", mmap_mode="r")
        assert self.pixels.shape == (12611, 512, 512) and self.pixels.dtype == np.uint8
        self.contrast = None
        self.masks = None
        self.mask_model = None
        self.age = torch.tensor(self.frame.bone_age_months.to_numpy(), dtype=torch.float32, device="cuda")
        self.sex = torch.tensor(self.frame.male.to_numpy(), dtype=torch.long, device="cuda")
        self.mean, self.std = (torch.tensor(v, device="cuda").view(1,3,1,1) for v in
                               ([.485,.456,.406],[.229,.224,.225]))
        self.centers = torch.arange(0, 241, 3, dtype=torch.float32, device="cuda")

    def select(self, config):
        if config.method == "hand_mask" and self.masks is None:
            from hand_mask import load_masks
            self.mask_model, self.masks = load_masks(ROOT, len(self.frame))
        if not config.clahe or self.contrast is not None:
            return
        path = ROOT/"clahe.npy"
        if not path.is_file():
            temp = ROOT/"clahe.partial.npy"
            array = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=self.pixels.shape)
            cv2.setNumThreads(1)
            op = cv2.createCLAHE(clipLimit=2., tileGridSize=(8,8))
            for i, x in enumerate(self.pixels):
                view = cv2.addWeighted(x, .5, op.apply(x), .5, 0)
                view[x == 0] = 0
                array[i] = view
            array.flush()
            del array
            temp.replace(path)
        self.contrast = np.load(path, mmap_mode="r")

    def image(self, ids, config, train=False):
        pixels = self.contrast if config.clahe else self.pixels
        batch = pixels[ids]
        if config.method == "hand_mask":
            from hand_mask import suppress_background
            for k, i in enumerate(ids):
                batch[k] = suppress_background(batch[k], self.masks[i])
        x = torch.from_numpy(batch).to("cuda").unsqueeze(1).float().div_(255)
        if config.size != 512:
            x = F.interpolate(x, (config.size, config.size), mode="bilinear", align_corners=False, antialias=True)
        if train:
            n = len(ids)
            rand = torch.rand(n, 7, device="cuda")
            angle = (rand[:,0]-.5) * (16 * math.pi / 180)
            scale = .93 + .14 * rand[:,1]
            sign = torch.where(rand[:,2] < .5, -1., 1.)
            c, s = angle.cos()*scale, angle.sin()*scale
            theta = torch.stack((sign*c, -s, .065*(rand[:,3]-.5), sign*s, c, .065*(rand[:,4]-.5)), 1).view(n,2,3)
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
            x = (x.pow((.9 + .2 * rand[:,5]).view(-1,1,1,1)) *
                 (.92 + .16 * rand[:,6]).view(-1,1,1,1)).clamp_(0,1)
        return ((x - self.mean) / self.std).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(net, data, cfg, mu, sd):
    net.eval()
    clean, tta = [], []
    for start in range(0, len(data.val), cfg.batch):
        ids = data.val[start:start + cfg.batch]
        imgs = data.image(ids, cfg)
        with torch.autocast("cuda", torch.float16):
            raw, _ = net(imgs, data.sex[ids])
            flipped, _ = net(imgs.flip([-1]), data.sex[ids])
        if not (torch.isfinite(raw).all() and torch.isfinite(flipped).all()):
            raw, _ = net(imgs.float(),data.sex[ids])
            flipped, _ = net(imgs.float().flip([-1]),data.sex[ids])
            if not (torch.isfinite(raw).all() and torch.isfinite(flipped).all()):
                raise FloatingPointError(f"{cfg.key}: prediksi validasi non-finite juga pada FP32")
        raw, flipped = (p.float() * sd + mu for p in (raw, flipped))
        clean.append(raw.clamp_min(0).cpu().numpy())
        tta.append(((raw + flipped) * .5).clamp_min(0).cpu().numpy())
    return np.concatenate(clean), np.concatenate(tta)


def objective(scores, aux, targets, ages, centers, method):
    loss = F.smooth_l1_loss(scores.float(), targets, beta=.24)
    if method == "distribution":
        label = (-.5 * ((ages[:,None] - centers[None,:])/6.)**2).softmax(1)
        loss = loss - .15 * (label * F.log_softmax(aux.float(), 1)).sum(1).mean()
    if method == "ranking":
        gap = ages[:,None] - ages[None,:]
        differ = gap.abs() >= 6
        margin = gap.sign() * (scores.float()[:,None] - scores.float()[None,:])
        rank = F.softplus(-margin/.25) * differ
        loss = loss + .10 * rank.sum() / differ.sum().clamp_min(1)
    if method == "uncertainty":
        log_variance = aux.float().clamp(-6, 3)
        residual = scores.float() - targets
        nll = .5 * (log_variance + residual.square() * (-log_variance).exp())
        loss = loss + .25 * nll.mean()
    return loss


def paired(pred, actual, reference):
    from_gt = np.abs(np.asarray(pred,np.float64) - actual)
    delta = from_gt - np.abs(reference - actual)
    rng = np.random.default_rng(42)
    boot = np.concatenate([delta[rng.integers(0,len(delta),(100,len(delta)))].mean(1) for _ in range(30)])
    return dict(mae=float(from_gt.mean()), delta=float(delta.mean()), ci95=np.quantile(boot,[.025,.975]).tolist())


def run(followup=False, *, independent=None, session=RUN_ID, profile=PROFILE, on_epoch=None,
        until_plateau=False, stopping_score=None, keep_latest=False):
    OUT.mkdir(parents=True, exist_ok=True)
    state = read(STATE) if STATE.exists() else dict(started=now(), trials={}, ensembles=[], stage="setup")
    def publish(**updates):
        mask_status=OUT/"mask-status.json"
        if mask_status.is_file():
            state["mask_preparation"]=read(mask_status)
        state.update(updated=now(), **updates)
        save_json(STATE, state)
    try:
        state.pop("error", None)
        assert torch.cuda.is_available()
        if independent is not None and (state.get("session", session)!=session or
                any(k!=independent.key or v["config"]!=independent.data() for k,v in state["trials"].items())):
            raise ValueError("Checkpoint belongs to a different team task")
        publish(status="running", ended=None, session=session, profile=profile, gpu=torch.cuda.get_device_name(0),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), manifest=read(ROOT/"data_ready.json"))
        data = Data()
        val = data.frame.iloc[data.val].reset_index(drop=True)
        reference = pd.read_csv(ROOT/"baseline.csv.gz").query("cohort == 'internal'").set_index("case_id")
        assert len(reference) == len(val) and set(reference.index) == set(val.case_id)
        reference = reference.loc[val.case_id]
        actual = val.bone_age_months.to_numpy(np.float64)
        assert np.array_equal(reference.actual.to_numpy(), actual)
        base = reference.resnet50.to_numpy(np.float64)
        entries = state["trials"]
        candidates=(independent,) if independent is not None else (FOLLOWUP if followup else TRIALS)
        for c in candidates:
            entries.setdefault(c.key, dict(config=c.data(), history=[], status="queued"))
        from atlas_prior import age_prior, estimate
        train=data.frame.iloc[data.train]
        priors=age_prior(train.bone_age_months,train.male)
        def atlas_check(item):
            series=pd.read_csv(OUT/item["predictions"]["file"]).set_index("case_id").loc[val.case_id]
            preds=[estimate(priors,p,sex) for p,sex in zip(series.prediction,val.male)]
            return float(np.abs(np.asarray(preds)-actual).mean())
        def retained_mae(item):
            return min(item.get("best_mae",item.get("mae",math.inf)),item.get("best_atlas_mae",math.inf))
        def scored_rows():
            return [item for item in [*entries.values(),*state.get("ensembles",[])] if item.get("predictions")]
        for item in scored_rows():
            if "best_atlas_mae" not in item:
                item["best_atlas_mae"]=atlas_check(item)
        existing_best=min((retained_mae(item) for item in scored_rows()),default=math.inf)
        stop_key = "stopping_mae" if stopping_score is not None else "mae"
        if independent is None and existing_best<=TARGET:
            publish(status="target_reached",current=None,ended=now())
            return
        if followup and "extension_source" not in state:
            previous=[entries[c.key] for c in TRIALS if c.model=="resnet50" and c.method!="spatial" and entries[c.key].get("best")]
            winner=min(previous,key=lambda v:v["best_mae"])
            publish(extension_source=dict(key=winner["config"]["key"],epoch=winner["best_epoch"],best=winner["best"]))
        if followup and "extension_baseline" not in state:
            publish(extension_baseline=existing_best)
        publish(stopping_policy=dict(patience=PATIENCE,min_delta_months=MIN_DELTA,screen=SCREEN,
                                     new_backbone_screen=8,extension_gate_months=FOLLOWUP_DELTA))

        def train_to(c, limit):
            info = entries[c.key]
            if ((limit is not None and len(info["history"]) >= limit)
                    or info.get("early_stop") or info.get("status")=="skipped"):
                return
            if c.method=="hand_mask":
                marker=OUT/"mask-status.json"
                prep=read(marker) if marker.exists() else {"phase":"unavailable"}
                state["mask_preparation"]=prep
                if prep.get("phase")!="ready":
                    info.update(status="skipped",reason="Mask preprocess: "+prep["phase"])
                    publish()
                    return
            publish(current=c.key, end_epoch=limit, batch=0, total_batches=math.ceil(len(data.train)/c.batch))
            torch.manual_seed(c.seed)
            rng = np.random.default_rng(c.seed)
            data.select(c)
            last = OUT / (c.key+"-last.pt")
            if info["history"] and not last.exists() and c.key in state.get("restored_trials",[]):
                from run_campaign import wait_paths
                wait_paths([last],7200,ROOT/"recovery-failed.json")
            resume = last.is_file()
            net = Network(c, pretrained=c.init in {"ImageNet", "SKELEX"} and not resume)
            mu, sd = (float(data.frame.iloc[data.train].bone_age_months.mean()),
                      float(data.frame.iloc[data.train].bone_age_months.std(ddof=0)))
            if c.init == "FP" and not resume:
                snap = initial_weights(c.model)
                missing, unexpected = net.load_state_dict(snap["model"], strict=False)
                assert not unexpected and all(k.startswith(("aux.","gate.")) for k in missing)
                mu, sd = snap["age_mean"], snap["age_std"]
                del snap
            if c.init == "Best-RSNA" and not resume:
                item=state["extension_source"]["best"]
                source=OUT/item["file"]
                if not source.is_file() and state["extension_source"]["key"] in state.get("restored_trials",[]):
                    from run_campaign import wait_paths
                    wait_paths([source],7200,ROOT/"recovery-failed.json")
                assert artifact(source)["sha256"]==item["sha256"]
                payload=torch.load(source,map_location="cpu",weights_only=True)
                common={k:v for k,v in payload["model"].items() if k.startswith(("head.","encoder.","sex."))}
                missing,unexpected=net.load_state_dict(common,strict=False)
                assert not unexpected and all(k.startswith(("region.","local_head.","uncertainty.",
                                                           "bilinear_projection.","bilinear_readout.")) for k in missing)
                mu,sd=payload["mu"],payload["sd"]
                del common,payload
            net.to(device="cuda", memory_format=torch.channels_last)
            lr = {"Best-RSNA":.000055, "FP":.00018, "ImageNet":.00035, "Random":.0006, "SKELEX":.00002}[c.init]
            if c.model in {"efficientnet_b4","convnextv2_tiny"}:
                lr=min(lr,.00015)
            others = [p for k,p in net.named_parameters() if not k.startswith("encoder.")]
            optimizer = torch.optim.AdamW([{"params":net.encoder.parameters(),"lr":lr},{"params":others,"lr":lr*2}],
                                          weight_decay=.001)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=2, min_lr=3e-6)
            scaler = torch.amp.GradScaler("cuda")
            if resume:
                ck = torch.load(last, map_location="cpu", weights_only=True)
                assert ck["config"] == c.data()
                net.load_state_dict(ck["model"])
                optimizer.load_state_dict(ck["optimizer"])
                scheduler.load_state_dict(ck["scheduler"])
                scaler.load_state_dict(ck["scaler"])
                rng.bit_generator.state=ck["numpy_rng"]
                torch.set_rng_state(ck["cpu_rng"])
                torch.cuda.set_rng_state(ck["gpu_rng"])
                mu, sd, info = ck["mu"], ck["sd"], ck["info"]
                entries[c.key] = info
                del ck
                if independent is not None and info.get("best"):
                    for field in ("best","predictions"):
                        if not (OUT/info[field]["file"]).is_file():
                            raise RuntimeError("Missing artifact from the best epoch")
                if info.get("predictions") and "best_atlas_mae" not in info:
                    info["best_atlas_mae"]=atlas_check(info)
                if plateau(info["history"],metric=stop_key):
                    info["early_stop"]=True
            elif info["history"]:
                raise RuntimeError("Resume checkpoint is missing for " + c.key)
            info["status"]="training"
            first_epoch=len(info["history"])+1
            epochs=count(first_epoch) if limit is None else range(first_epoch,limit+1)
            for epoch in epochs:
                if info.get("early_stop"):
                    break
                net.train()
                start_time = time.monotonic()
                publish(epoch=epoch,batch=0)
                order = rng.permutation(data.train)
                for n,start in enumerate(range(0,len(order),c.batch),1):
                    ids=order[start:start+c.batch]
                    x=data.image(ids,c,True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda",torch.float16):
                        scores, aux=net(x,data.sex[ids])
                        loss=objective(scores,aux,(data.age[ids]-mu)/sd,data.age[ids],data.centers,c.method)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(c.key)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
                    scaler.step(optimizer)
                    scaler.update()
                    if n==1 and not (OUT/"first-update.json").exists():
                        save_json(OUT/"first-update.json",dict(trial=c.key,epoch=epoch,batch=n,gpu=torch.cuda.get_device_name(),
                                                               phase="optimizer_step",at=now()))
                    if n % 40 == 0:
                        publish(batch=n)
                p0, p = predict(net,data,c,mu,sd)
                if not np.isfinite(p).all():
                    raise FloatingPointError(f"{c.key}: prediksi validasi non-finite")
                assert len(p)==2523
                score=float(np.abs(p.astype(np.float64)-actual).mean())
                raw=float(np.abs(p0.astype(np.float64)-actual).mean())
                stop_mae=score if stopping_score is None else float(stopping_score(p,actual,val.male.to_numpy()))
                rate=optimizer.param_groups[0]["lr"]
                scheduler.step(stop_mae)
                entry=dict(epoch=epoch,mae=score,raw_mae=raw,lr=rate,seconds=round(time.monotonic()-start_time,2))
                if stopping_score is not None:
                    entry[stop_key]=stop_mae
                info["history"].append(entry)
                replaced=[]
                if score < info.get("best_mae", math.inf):
                    if keep_latest and "best_epoch" in info:
                        old_stem=f"{c.key}-e{int(info['best_epoch']):02}"
                        replaced=[OUT/(old_stem+suffix) for suffix in (".pt",".csv.gz")]
                    stem=f"{c.key}-e{epoch:02}"
                    weights=OUT/(stem+".pt")
                    payload=dict(config=c.data(),model=net.state_dict(),mu=mu,sd=sd,epoch=epoch,mae=score)
                    if c.method=="hand_mask":
                        payload["mask_model"]={k:data.mask_model[k] for k in ("coef","bias","side","source_md5","dice")}
                    save_model(weights,payload)
                    pred_file=OUT/(stem+".csv.gz")
                    pd.DataFrame(dict(case_id=val.case_id,actual=actual,raw=p0,prediction=p)).to_csv(pred_file,index=False,compression="gzip")
                    measured=paired(p,actual,base)
                    info.update(best_epoch=epoch,best_mae=score,best=artifact(weights),predictions=artifact(pred_file),
                                delta=measured["delta"],ci95=measured["ci95"])
                    info["best_atlas_mae"]=atlas_check(info)
                if plateau(info["history"],metric=stop_key):
                    info["early_stop"]=True
                save_model(last,dict(config=c.data(),model=net.state_dict(),mu=mu,sd=sd,optimizer=optimizer.state_dict(),
                                      scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),numpy_rng=rng.bit_generator.state,
                                      cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),info=info))
                publish(batch=math.ceil(len(data.train)/c.batch))
                if on_epoch is not None:
                    on_epoch(epoch, last, info)
                for prior in replaced:
                    prior.unlink(missing_ok=True)
                print(c.key,epoch,score,flush=True)
                if info.get("early_stop") or (independent is None and min(score,info.get("best_atlas_mae",math.inf)) <= TARGET):
                    break
            info["status"]="stage_complete"
            info["resume_epoch"]=len(info["history"])
            # A stage-boundary filename remains stable during subsequent training.
            if independent is None:
                boundary=OUT/f"{c.key}-resume-{info['resume_epoch']:02}.pt"
                if not boundary.exists():
                    os.link(last,boundary)
                info["resume"]=artifact(boundary)
            publish()

        if independent is not None:
            publish(stage="final")
            train_to(independent,None if until_plateau else FINAL)
            row=entries[independent.key]
            if not row.get("best") or not row.get("predictions"):
                raise RuntimeError("Team task finished without model weights or validation predictions")
            publish(status="complete",current=None,ended=now(),
                    stop_reason="plateau" if row.get("early_stop") else "epoch_limit")
            return

        def combine():
            choices=sorted((v for v in entries.values() if v.get("best")),key=lambda v:v["best_mae"])
            if len(choices)<2: return
            chosen=choices[:2]
            keys=[v["config"]["key"] for v in chosen]
            preds=[]
            for item in chosen:
                frame=pd.read_csv(OUT/item["predictions"]["file"]).set_index("case_id").loc[val.case_id]
                assert np.array_equal(frame.actual,actual)
                preds.append(frame.prediction.to_numpy())
            estimate=np.mean(preds,axis=0)
            metrics=paired(estimate,actual,base)
            path=OUT/f"ensemble-{state['stage']}.csv.gz"
            pd.DataFrame(dict(case_id=val.case_id,actual=actual,prediction=estimate)).to_csv(path,index=False,compression="gzip")
            row=dict(stage=state["stage"],models=keys,epochs=[v["best_epoch"] for v in chosen],predictions=artifact(path),**metrics)
            row["best_atlas_mae"]=atlas_check(row)
            state["ensembles"]=[r for r in state["ensembles"] if r["stage"]!=state["stage"]]+[row]
            publish()

        stages=(("extension_screen",SCREEN),("extension",EXTEND)) if followup else (("screen",SCREEN),("promotion",PROMOTE),("final",FINAL))
        finished=state.setdefault("finished_stages",[])
        prior_stage=state.get("stage")
        stage_names=[name for name,_ in stages]
        for stage,limit in stages:
            if stage in finished or (prior_stage in stage_names and stage_names.index(stage)<stage_names.index(prior_stage)):
                continue
            publish(stage=stage)
            if stage in ("screen","extension_screen"):
                eligible=list(candidates)
            else:
                # Freeze the shortlist before training any member of this stage.
                shortlist=state.setdefault("shortlists",{})
                if stage not in shortlist:
                    minimum=SCREEN if stage in ("promotion","extension") else PROMOTE
                    rank=sorted((c for c in candidates if len(entries[c.key]["history"])>=minimum and
                                 not entries[c.key].get("early_stop")),key=lambda c:(
                                     retained_mae(entries[c.key]) if stage=="extension" else entries[c.key]["best_mae"]))
                    shortlist_size={"promotion":3,"final":1,"extension":2}[stage]
                    shortlist[stage]=[c.key for c in rank[:shortlist_size]]
                    if stage=="promotion" and "R09" not in shortlist[stage]:
                        shortlist[stage].append("R09")  # Fresh ImageNet backbone needs a longer comparison.
                    publish()
                eligible=[next(c for c in candidates if c.key==key) for key in shortlist[stage]]
            for c in eligible:
                budget=8 if stage=="extension_screen" and c.init=="ImageNet" else limit
                train_to(c,budget)
                torch.cuda.empty_cache()
                if min(entries[c.key].get("best_mae",math.inf),entries[c.key].get("best_atlas_mae",math.inf))<=TARGET:
                    publish(status="target_reached",current=None,ended=now())
                    return
            combine()
            if any(retained_mae(r)<=TARGET for r in scored_rows()):
                publish(status="target_reached",current=None,ended=now())
                return
            finished.append(stage)
            if stage=="extension_screen":
                gain=state["extension_baseline"]-min(retained_mae(item) for item in scored_rows())
                if gain<FOLLOWUP_DELTA:
                    publish(status="extension_complete",stop_reason="screen_plateau",screen_gain=gain,current=None,ended=now())
                    return
            publish()
        publish(status="extension_complete" if followup else "round_complete",current=None,ended=now())
    except Exception as error:
        publish(status="failed",error=f"{type(error).__name__}: {str(error)[:240]}")
        raise


if __name__=="__main__":
    import sys
    run(followup="--followup" in sys.argv)
