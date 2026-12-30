"""Demo: released script as it is, then matching accuracy under known homographies. Offline, CPU."""
import contextlib
import io
import os
import runpy
import sys
import tempfile
import time

import cv2
import imageio
import matplotlib.pyplot as plt
import numpy as np
import scipy.misc
import torch

import rapnet_features as rf

ROOT = "/opt/RaP-Net"
SIZE = 280


def released_script(folder):
    """Run extract_features.py unchanged; return its variables after the last image."""
    argv, sys.argv = sys.argv, ["extract_features.py", "--image_list", folder, "--file_type", "png",
                                "--model_file", rf.WEIGHTS]
    load = torch.load
    if not torch.cuda.is_available():
        torch.load = lambda path: load(path, map_location="cpu")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return runpy.run_path(os.path.join(ROOT, "extract_features.py"), run_name="__main__")
    finally:
        sys.argv, torch.load = argv, load


def main():
    torch.set_num_threads(2)
    out = os.environ.get("DEMO_OUT") or tempfile.mkdtemp()
    model = rf.load_model()
    face = cv2.resize(scipy.misc.face(), (SIZE, SIZE * 3 // 4), interpolation=cv2.INTER_AREA)
    stairs = cv2.resize(scipy.misc.ascent().astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    images = {"face": face, "ascent": np.repeat(stairs[:, :, None], 3, 2)}

    with tempfile.TemporaryDirectory() as folder:
        imageio.imwrite(os.path.join(folder, "face.png"), face)
        result = released_script(folder)
        written = sorted(set(os.listdir(folder)) - {"face.png"})
    mine = rf.extract(model, face)
    top = rf.order(mine, "RP")[:520]
    same = (np.allclose(result["keypoints"], mine["xy"][top], atol=1e-4)
            and np.allclose(result["descriptors"], mine["desc"][top], atol=1e-4))
    print("[demo] released script: %d keypoints in memory, files written: %s" % (len(result["keypoints"]), written))
    print("[demo] docker/rapnet_features.py gives the same keypoints and descriptors: %s" % same)

    rows, picture = [], None
    print("[demo] %-8s %-9s %5s %5s %7s  MMA@1  MMA@3  MMA@5" % ("image", "method", "n1", "n2", "matches"))
    for name, image in images.items():
        height, width = image.shape[:2]
        corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        moved = corners + np.float32([[.06, .04], [-.03, .08], [-.07, -.05], [.05, -.03]]) * [width, height]
        homography = cv2.getPerspectiveTransform(corners, moved.astype(np.float32))
        warped = cv2.convertScaleAbs(cv2.warpPerspective(image, homography, (width, height)), alpha=0.8, beta=10)
        start = time.time()
        one, two = rf.extract(model, image), rf.extract(model, warped)
        seconds = (time.time() - start) / 2
        sets = {"P top520": [(f["xy"][k], f["desc"][k]) for f in (one, two) for k in [rf.order(f, "P")[:520]]],
                "R+P": [(f["xy"][k], f["desc"][k]) for f in (one, two) for k in [rf.order(f, "RP")[:520]]],
                "RootSIFT": [rf.rootsift(i, 520) for i in (image, warped)]}
        for method, ((xy1, d1), (xy2, d2)) in sets.items():
            pairs = rf.mutual(d1, d2)
            err = rf.errors(xy1[pairs[:, 0]], xy2[pairs[:, 1]], homography)
            acc = [float(np.mean(err <= t)) for t in (1, 3, 5)]
            rows.append((method, acc))
            print("[demo] %-8s %-9s %5d %5d %7d  %.3f  %.3f  %.3f" % ((name, method, len(xy1), len(xy2), len(pairs))
                                                                     + tuple(acc)))
            if name == "face" and method == "R+P":
                picture = (image, warped, xy1[pairs[:, 0]], xy2[pairs[:, 1]], err, one["Rmap"])
        print("[demo] %s: %.1f s per image on the CPU" % (name, seconds))

    image, warped, left, right, err, region = picture
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].imshow(np.concatenate([image, warped], 1))
    for color, mask in (("#2a78d6", err <= 3), ("#e34948", err > 3)):
        axes[0].plot(np.stack([left[mask, 0], right[mask, 0] + image.shape[1]]),
                     np.stack([left[mask, 1], right[mask, 1]]), color=color, lw=0.5)
    axes[0].set_title("RaP-Net matches: blue = error up to 3 px, red = larger")
    axes[1].imshow(region, cmap="Blues")
    axes[1].set_title("region-wise weight R (darker = higher)")
    for axis in axes:
        axis.axis("off")
    path = os.path.join(out, "demo_matches.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("[demo] figure:", path)
    good = same and not written and all(acc[1] >= 0.6 for method, acc in rows if method != "RootSIFT")
    print("[demo] RESULT:", "PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
