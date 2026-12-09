"""Framework-independent progress reporting for Python training scripts."""
import json
import math
import os
from pathlib import Path
import tempfile


def report(*, phase=None, epoch=None, batch=None, batches=None, value=None, metrics=None, seconds=None, lr=None):
    """Record a batch, completed epoch metric, or stage for the local dashboard."""
    destination = os.environ.get("PANTAU_COLAB_PROGRESS")
    if not destination:
        return  # The same training entrypoint can run locally without a tracker.
    path = Path(destination)
    progress = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"history": []}
    for key, item in (("phase", phase), ("epoch", epoch), ("batch", batch), ("batches", batches)):
        if item is not None:
            progress[key] = item if key == "phase" else int(item)
    if value is not None:
        score = float(value)
        if epoch is None or int(epoch) < 1 or not math.isfinite(score):
            raise ValueError("Provide a positive epoch number and a finite primary metric.")
        entry = {"epoch": int(epoch), "value": score}
        for key, item in (("seconds", seconds), ("lr", lr)):
            if item is not None and math.isfinite(float(item)):
                entry[key] = float(item)
        if metrics:
            entry["metrics"] = {str(k): float(v) for k, v in metrics.items() if math.isfinite(float(v))}
        history = {item["epoch"]: item for item in progress["history"]}
        history[entry["epoch"]] = entry
        progress["history"] = [history[key] for key in sorted(history)]
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(progress, stream, allow_nan=False)
        name = stream.name
    os.replace(name, path)
