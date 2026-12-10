import cv2
import numpy as np
import math
import io
from PIL import Image

SIDE = 96
_Y, _X = np.mgrid[-1:1:complex(SIDE), -1:1:complex(SIDE)].astype(np.float32)

def features(image):
    gray = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    near = cv2.GaussianBlur(gray, (0, 0), 2)
    broad = cv2.GaussianBlur(gray, (0, 0), 7)
    texture = np.sqrt(np.maximum(0., cv2.GaussianBlur(gray * gray, (0, 0), 2) - near * near))
    return np.stack((gray, near, broad, gray - broad, np.abs(gray - near), texture,
                     np.abs(_X), _X**2, _Y, _Y**2, np.abs(_X) * broad, _Y * broad), axis=-1)

def infer_small(image, model):
    values = features(image)
    scores = np.einsum("ijk,k->ij", values, np.asarray(model["coef"], np.float32)) + model["bias"]
    binary = cv2.morphologyEx((scores >= 0).astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count > 1:
        label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        foreground = (components == label).astype(np.uint8)
        if .10 <= foreground.mean() <= .91:
            return cv2.dilate(foreground, np.ones((3, 3), np.uint8)), False
    return np.ones((SIDE, SIDE), np.uint8), True

def suppress_background(image, small):
    mask = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(image, image, mask=mask)

def hand_view(original, size=512, known_polarity=False):
    h, w = original.shape
    # Downsample only for localization. Sample percentiles independent of the age label.
    small = cv2.resize(original, (256, 256), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(small, (.5, 99.5))
    if hi <= lo:
        lo, hi = float(original.min()), float(original.max())
    scaled = np.clip((small.astype(np.float32) - lo) * (255 / max(hi - lo, 1)), 0, 255).astype(np.uint8)
    bars = np.concatenate((scaled[:8].ravel(), scaled[-8:].ravel(), scaled[:, :8].ravel(), scaled[:, -8:].ravel()))
    invert = not known_polarity and np.median(bars) > max(135, np.median(scaled[50:205, 50:205]) + 25)
    if invert:
        scaled = 255 - scaled
    otsu, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (scaled > max(8, .48 * otsu)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    box = (0, 0, w, h)
    fallback = True
    if len(stats) > 1:
        x, y, dx, dy, area = stats[1 + np.argmax(stats[1:, 4])]
        if area > .065 * 256**2 and dx >= 65 and dy >= 105:
            mx, my = max(7, .075 * dx), max(7, .075 * dy)
            box = (max(0, int((x-mx)*w/256)), max(0, int((y-my)*h/256)),
                   min(w, int(np.ceil((x+dx+mx)*w/256))), min(h, int(np.ceil((y+dy+my)*h/256))))
            fallback = False
    x, y, x2, y2 = box
    crop = original[y:y2, x:x2]
    ch, cw = crop.shape
    factor = size / max(ch, cw)
    dims = max(1, round(cw * factor)), max(1, round(ch * factor))
    resized = cv2.resize(crop, dims, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    resized = np.clip((resized.astype(np.float32)-lo) * (255 / max(hi-lo, 1)), 0, 255).astype(np.uint8)
    if invert:
        resized = 255 - resized
    result = np.zeros((size, size), np.uint8)
    left, top = (size-dims[0])//2, (size-dims[1])//2
    result[top:top+dims[1], left:left+dims[0]] = resized
    return result, (w, h, *box, int(fallback), int(invert))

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

def use_full_view(width, height, x, y, x2, y2, *, min_offset=.125):
    area = (x2 - x) * (y2 - y) / (width * height)
    small = area < .5
    if min_offset is not None:
        small &= abs((x2 + x) / (2 * width) - .5) > min_offset
    return small

def radiograph_pixels(image):
    pixels = np.asarray(image)
    if pixels.ndim != 2 or image.mode == "P":
        pixels = np.asarray(image.convert("L"))
    if pixels.dtype not in (np.uint8, np.uint16):
        pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    if pixels.size == 0 or not np.isfinite(pixels).all() or pixels.min() == pixels.max():
        raise ValueError("Citra harus berisi rontgen dengan intensitas yang bervariasi.")
    return pixels

def guarded_input(pixels, crop, audit, *, min_offset=.125):
    width, height, x, y, x2, y2, _, inverted = audit
    if use_full_view(width, height, x, y, x2, y2, min_offset=min_offset):
        return full_view(pixels, bool(inverted))
    return crop

"""Inference entry point assembled with the original preprocessing functions at export."""
from types import SimpleNamespace

hand_mask = SimpleNamespace(SIDE=96, infer_small=infer_small)


def prepare(data, configuration):
    with Image.open(io.BytesIO(data)) as image:
        if image.format not in ("PNG", "JPEG", "TIFF"):
            raise ValueError("Gunakan citra PNG, JPEG, atau TIFF.")
        width, height = image.size
        if min(width, height) < 64 or width * height > 18_000_000 or getattr(image,"n_frames",1) != 1:
            raise ValueError("Gunakan satu citra antara 64 piksel per sisi dan 18 megapiksel.")
        pixels = radiograph_pixels(image)
    crop, audit = hand_view(pixels)
    guarded = guarded_input(pixels, crop, audit)
    result = []
    for option in configuration["campaign"]:
        view = (guarded if option["guarded"] else crop).copy()
        if option["mask"] is not None:
            view = suppress_background(view, infer_small(view, option["mask"])[0])
        if option["clahe"]:
            contrasted = cv2.addWeighted(view, .5, cv2.createCLAHE(2.,(8,8)).apply(view), .5, 0)
            contrasted[view == 0] = 0
            view = contrasted
        result.append(view)
    result.append(standardize(guarded_input(pixels,crop,audit,min_offset=None), configuration["bram_mask"])[0])
    return np.stack(result)


BRAM_SIDE = 512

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
    foreground = cv2.resize(mask, (BRAM_SIDE, BRAM_SIDE), interpolation=cv2.INTER_NEAREST)
    y, x = np.nonzero(foreground)
    width, height = np.ptp(x) + 1, np.ptp(y) + 1
    values = image[y, x]
    if min(width, height) < BRAM_SIDE * .17 or values.std() < 9:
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
        diagonal = math.ceil(BRAM_SIDE * math.sqrt(2))
        matrix = cv2.getRotationMatrix2D((BRAM_SIDE / 2, BRAM_SIDE / 2), correction, 1)
        matrix[:, 2] += (diagonal - BRAM_SIDE) / 2
        enhanced = cv2.warpAffine(enhanced, matrix, (diagonal, diagonal), flags=cv2.INTER_LINEAR)
        foreground = cv2.warpAffine(foreground, matrix, (diagonal, diagonal), flags=cv2.INTER_NEAREST)
    left, top, width, height = cv2.boundingRect(foreground)
    crop = enhanced[top:top + height, left:left + width]
    factor = BRAM_SIDE * .90 / max(width, height)
    target = (max(1, round(width * factor)), max(1, round(height * factor)))
    resized = cv2.resize(crop, target, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    pad_x, pad_y = (BRAM_SIDE - target[0]) // 2, (BRAM_SIDE - target[1]) // 2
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