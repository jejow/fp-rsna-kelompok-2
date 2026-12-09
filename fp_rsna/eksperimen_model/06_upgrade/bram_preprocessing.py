"""Standardize guarded RSNA radiographs using hand masks and pose alignment."""
import json
import math

import cv2
import numpy as np

import hand_mask
from train_campaign import report

PIPELINE = "foreground-equalize-align-v1"
SIDE = 512


def threshold_mask(image):
    small = cv2.resize(image, (hand_mask.SIDE, hand_mask.SIDE), interpolation=cv2.INTER_AREA)
    threshold, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    foreground = (small > max(8, .48 * threshold)).astype(np.uint8)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if n <= 1:
        return None
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return (labels == largest).astype(np.uint8)


def align_and_equalize(image, mask):
    """Return a square hand crop and whether the foreground passed geometry checks."""
    if mask is None or not .07 <= mask.mean() <= .91:
        return image, False
    foreground = cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
    y, x = np.nonzero(foreground)
    width, height = np.ptp(x) + 1, np.ptp(y) + 1
    values = image[y, x]
    if min(width, height) < SIDE * .17 or values.std() < 9:
        return image, False

    # Compute the major axis on the coarse mask. Keep already upright fingers pointing up.
    y_small, x_small = np.nonzero(mask)
    eigenvalues, axes = np.linalg.eigh(np.cov(np.stack((x_small, y_small))))
    axis = axes[:, -1]
    if axis[1] < 0:
        axis = -axis
    correction = -math.degrees(math.atan2(axis[0], axis[1]))
    enhanced = np.zeros_like(image)
    equalized = cv2.equalizeHist(values[:, None]).ravel().astype(np.uint16)
    enhanced[y, x] = (8 + (equalized * 247 + 127) // 255).astype(np.uint8)

    if eigenvalues[-1] > 1.3 * eigenvalues[0] and 2 <= abs(correction) <= 28:
        diagonal = math.ceil(SIDE * math.sqrt(2))
        matrix = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), correction, 1)
        matrix[:, 2] += (diagonal - SIDE) / 2
        enhanced = cv2.warpAffine(enhanced, matrix, (diagonal, diagonal), flags=cv2.INTER_LINEAR)
        foreground = cv2.warpAffine(foreground, matrix, (diagonal, diagonal), flags=cv2.INTER_NEAREST)
    left, top, width, height = cv2.boundingRect(foreground)
    crop = enhanced[top:top + height, left:left + width]
    factor = SIDE * .90 / max(width, height)
    target = (max(1, round(width * factor)), max(1, round(height * factor)))
    resized = cv2.resize(crop, target, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (SIDE - target[0]) // 2, (SIDE - target[1]) // 2
    output = np.zeros_like(image)
    output[pad_y:pad_y + target[1], pad_x:pad_x + target[0]] = resized
    return output, True


def standardize(image, mask_model):
    if mask_model is not None:
        mask, missing = hand_mask.infer_small(image, mask_model)
        if not missing:
            result, usable = align_and_equalize(image, mask)
            if usable:
                return result, "fitted mask"
    result, usable = align_and_equalize(image, threshold_mask(image))
    return result, "threshold mask" if usable else "guarded input"


def validate_mask(model, frame):
    train = set(frame.loc[frame.partition.eq("train"), "image_id"])
    fit = set(model["fit_ids"])
    check = set(model["check_ids"])
    if not fit <= train or not check <= train or fit & check or model["dice"] < .85:
        raise ValueError("Foreground model provenance or Dice threshold did not match the FP split")
    return model


def fitted_mask(root, frame):
    (root / "out").mkdir(exist_ok=True)
    path = root / "mask" / "model.json"
    if not path.is_file():
        try:
            hand_mask.fit(root)
        except RuntimeError as error:
            if not str(error).startswith("Cannot verify Zenodo mask archive"):
                raise
            print("Zenodo mask archive unavailable; using the deterministic mask fallback", flush=True)
    if not path.is_file():
        return None
    model = json.loads(path.read_text(encoding="utf-8"))
    return validate_mask(model, frame)


def prepare_standardized(root, frame, pixels, previous=None):
    path = root / "bram_pixels.npy"
    journal = root / "bram_preprocessing.json"
    shape = (len(frame), SIDE, SIDE)
    if previous is not None and previous["pipeline"] != PIPELINE:
        raise ValueError("The completed folds used a different preprocessing pipeline")
    if path.is_file() and journal.is_file():
        metadata = json.loads(journal.read_text(encoding="utf-8"))
        packed = np.load(path, mmap_mode="r")
        comparable = previous is None or all(metadata[key] == previous[key] for key in ("counts", "mask_model"))
        if (comparable and metadata["pipeline"] == PIPELINE and packed.shape == shape
                and packed.dtype == np.uint8 and sum(metadata["counts"].values()) == len(frame)):
            return packed, metadata
        del packed

    if previous is None:
        model = fitted_mask(root, frame)
    else:
        model = previous["mask_model"]
        if model is not None:
            validate_mask(model, frame)
        print("Reusing the completed folds' foreground preprocessing", flush=True)
    partial = path.with_suffix(".partial.npy")
    packed = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=shape)
    counts = {"fitted mask": 0, "threshold mask": 0, "guarded input": 0}
    for start in range(0, len(frame), 64):
        ids = np.arange(start, min(start + 64, len(frame)))
        for idx, raw in zip(ids, pixels[ids]):
            packed[idx], method = standardize(raw, model)
            counts[method] += 1
        done = int(ids[-1]) + 1
        if done % 512 == 0 or done == len(frame):
            report(phase="dataset", batch=done, batches=len(frame))
            print(f"Standardized radiographs {done}/{len(frame)}", flush=True)
    packed.flush()
    del packed
    if previous is not None and counts != previous["counts"]:
        print(f"Preprocessing counts on this runtime: {counts}", flush=True)
    partial.replace(path)
    metadata = dict(pipeline=PIPELINE, counts=counts, mask_model=model)
    hand_mask.save_json(journal, metadata)
    return np.load(path, mmap_mode="r"), metadata
