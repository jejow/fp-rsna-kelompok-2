"""Read and publish a resumable Bram fold at an epoch boundary."""
import re
import shutil

import torch

import train_native as trainer


INTERVAL = 5
MARKER = "in_progress.json"
ACTIVE_FILE = re.compile(r"active-(?:control|preprocess|preprocess_augment)-fold[1-5]-e[1-9]\d*\.pt")


def read_marker(folder):
    marker = folder / MARKER
    if not marker.is_file():
        return None
    entry = trainer.read(marker)
    name = f"active-{entry['fold']}-e{entry['epoch']}.pt"
    if not ACTIVE_FILE.fullmatch(name) or entry["artifact"]["file"] != name:
        raise ValueError("Invalid incomplete Bram checkpoint name")
    return entry


def copy_active(source, work):
    entry = read_marker(source)
    if entry is None or source.resolve() == work.resolve():
        return
    path = source / entry["artifact"]["file"]
    if trainer.artifact(path) != entry["artifact"]:
        raise ValueError("Invalid incomplete Bram checkpoint digest")
    target = work / path.name
    temp = target.with_suffix(".part")
    shutil.copyfile(path, temp)
    temp.replace(target)
    trainer.save_json(work / MARKER, entry)


def load_active(work, key, signature):
    entry = read_marker(work)
    if entry is None or entry["fold"] != key:
        return None
    path = work / entry["artifact"]["file"]
    if trainer.artifact(path) != entry["artifact"]:
        raise ValueError("Invalid incomplete Bram checkpoint digest")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["signature"] != signature or not saved["history"]
            or saved["history"][-1]["epoch"] != entry["epoch"]):
        raise ValueError(f"Incompatible incomplete checkpoint for {key}")
    return saved


def save_active(work, key, epoch, state):
    previous = read_marker(work)
    path = work / f"active-{key}-e{epoch}.pt"
    trainer.save_model(path, state)
    trainer.save_json(work / MARKER, {"fold": key, "epoch": epoch, "artifact": trainer.artifact(path)})
    keep = {path.name}
    if previous is not None:
        keep.add(previous["artifact"]["file"])
    for candidate in work.glob("active-*.pt"):
        if ACTIVE_FILE.fullmatch(candidate.name) and candidate.name not in keep:
            candidate.unlink()
    print(f"Saved resumable checkpoint for {key} epoch {epoch}", flush=True)
