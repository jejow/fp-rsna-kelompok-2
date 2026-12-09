"""Lanjutkan eksperimen Bram di Colab atau di komputer dengan GPU CUDA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "fp_rsna" / "eksperimen_model"
ENTRY = MODEL / "06_upgrade" / "train_bram.py"
sys.path.insert(0, str(MODEL / "03_colab"))
from colab_progress import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasil", type=Path, default=ROOT / "hasil_lanjutan",
                        help="Folder checkpoint, progres, dan hasil akhir.")
    parser.add_argument("--kerja", type=Path, default=ROOT / "cache_bram",
                        help="Folder lokal untuk unduhan dan array preprocessing.")
    parser.add_argument("--data", type=Path, help="ZIP asli Kaggle RSNA Bone Age versi 2.")
    parser.add_argument("--dari-awal", action="store_true",
                        help="Mulai run baru dari bobot ImageNet. Checkpoint run yang sudah ada dipakai kembali.")
    args = parser.parse_args()

    output = args.hasil.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "checkpoint"
    snapshot = checkpoints / "snapshot.json"
    has_progress = snapshot.is_file() and (
        bool(json.loads(snapshot.read_text(encoding="utf-8"))["folds"])
        or (checkpoints / "in_progress.json").is_file()
    )
    resume = None if args.dari_awal else ROOT / "checkpoint_bram"
    if has_progress:
        resume = checkpoints
    if resume is not None and not (resume / "snapshot.json").is_file():
        parser.error("Ekstrak bram-checkpoints.zip di root repo atau gunakan --dari-awal untuk run baru.")
    env = dict(os.environ, PYTHONUTF8="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(MODEL / "03_colab"), os.environ.get("PYTHONPATH"),
    ]))
    env["PANTAU_COLAB_PROGRESS"] = str(output / "progress.json")
    if args.data is not None:
        env["FP4_ARCHIVE_FILE"] = str(args.data.resolve(strict=True))
    os.environ["PANTAU_COLAB_PROGRESS"] = env["PANTAU_COLAB_PROGRESS"]
    command = [
        sys.executable, "-u", str(ENTRY),
        "--work-dir", str(args.kerja.resolve()),
        "--checkpoint-dir", str(checkpoints),
        "--output-dir", str(output),
    ]
    if resume is not None:
        command.extend(("--resume-dir", str(resume)))

    print(f"Checkpoint {resume}" if resume is not None else "Bobot awal ImageNet", flush=True)
    print(f"Folder hasil {output}", flush=True)
    report(phase="dataset", epoch=0, batch=0)
    log_path = output / "training.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
            status = child.wait()
    report(phase="complete" if status == 0 else "failed")
    if status:
        print(f"Periksa log di {log_path}", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())
