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
