"""Callable version of extract_features.py (which saves nothing): same steps, authors' network and functions.

The only change is detect(): the authors' HardDetectionModule applied to groups of channels, with its 27x27
maximum taken in two steps: less memory and time, same result (docker/check_equal.py).
"""
import contextlib
import io
import warnings

import cv2
import numpy as np
import scipy.misc
import torch
import torch.nn.functional as F

from lib.model_test import RaPNet
from lib.nms import nms_point
from lib.utils import interpolate_dense_features, preprocess_image, upscale_positions

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
POOL = F.max_pool2d
WEIGHTS = "/opt/RaP-Net/models/rapnet.overall.pth"


def load_model(device="cpu", weights=WEIGHTS):
    if device == "cpu":  # the authors' torch.load has no map_location and the file may hold CUDA tensors
        original = torch.load
        torch.load = lambda path: original(path, map_location="cpu")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            model = RaPNet(model_file=weights)
    finally:
        if device == "cpu":
            torch.load = original
    return model.to(device).eval()


def pool_in_two_steps(data, size, stride=1, padding=0):
    """Maximum over a square window, columns then rows: same values as F.max_pool2d, faster for 27x27."""
    rows = POOL(data, (size, 1), stride=stride, padding=(padding, 0))
    return POOL(rows, (1, size), stride=stride, padding=(0, padding))


def detect(module, dense, group=32):
    """Same positions, in the same order, as torch.nonzero(module(dense)[0]).t()."""
    peak = dense.max(dim=1, keepdim=True)[0]
    found = []
    F.max_pool2d = pool_in_two_steps
    try:
        for first in range(0, dense.size(1), group):
            part = dense[:, first:first + group]
            # one extra channel holds the maximum over all channels, its own detections are dropped
            hits = torch.nonzero(module(torch.cat([part, peak], dim=1))[0, :-1], as_tuple=False)
            hits[:, 0] += first
            found.append(hits)
    finally:
        F.max_pool2d = POOL
    return torch.cat(found).t()


def resize(image, max_edge=640, max_sum=1500):
    if image.ndim == 2:
        image = np.repeat(image[:, :, np.newaxis], 3, -1)
    small = image
    if max(small.shape) > max_edge:
        small = scipy.misc.imresize(small, max_edge / max(small.shape)).astype("float")
    if sum(small.shape[:2]) > max_sum:
        small = scipy.misc.imresize(small, max_sum / sum(small.shape[:2])).astype("float")
    return small, image.shape[0] / small.shape[0], image.shape[1] / small.shape[1]


def extract(model, image, max_edge=640, max_sum=1500, nms=True):
    """All keypoints after NMS (or all detections if nms is False), by falling P: dict with xy (original pixels), P, R, descriptors, Rmap."""
    device = next(model.parameters()).device
    small, fact_i, fact_j = resize(image, max_edge, max_sum)
    data = preprocess_image(small, preprocessing="torch")[np.newaxis].astype(np.float32)
    with torch.no_grad():
        dense = model.dense_feature_extraction(torch.tensor(data).to(device))
        height, width = dense.shape[2:]
        pos = detect(model.detection, dense).cpu()
        raw, _, ids = interpolate_dense_features(pos[1:].float().to(device), dense[0])
        pos = pos[:, ids.cpu()]
        points = upscale_positions(pos[1:].float(), scaling_steps=0)
        region = F.relu(model.attention(dense).squeeze(1)).cpu()[0]
        desc = F.normalize(raw, dim=0).cpu().t().numpy()
        score = dense[0, pos[0], pos[1], pos[2]].cpu().numpy()
        weight = region[pos[1], pos[2]].numpy()
    if nms:
        points, score, keep = nms_point(points.t().numpy(), score, height, width, dist_thresh=4)
    else:
        keep = np.argsort(-score)
        points, score = points.t().numpy()[keep], score[keep]
    points = points * np.array([fact_i, fact_j], dtype=np.float32)
    return {"xy": points[:, ::-1].copy(), "P": score, "R": weight[keep], "desc": desc[keep],
            "Rmap": region[:height, :width].numpy(), "detected": int(pos.shape[1])}


def reweight(feat):
    """score = P / sum(P) * exp(R - mean R), the mean over the keypoints, as released."""
    score = feat["P"] / np.sum(feat["P"])
    score *= np.exp(feat["R"] - np.mean(feat["R"]))
    return score


def order(feat, method):
    return np.argsort(-(reweight(feat) if method == "RP" else feat["P"]))


def rootsift(image, count, max_edge=640):
    small, fact_i, fact_j = resize(image, max_edge)
    gray = cv2.cvtColor(small.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(nfeatures=int(count)).detectAndCompute(gray, None)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    xy = np.array([p.pt for p in points], np.float32) * np.array([fact_j, fact_i], np.float32)
    return xy[:count], np.sqrt(desc / np.maximum(desc.sum(1, keepdims=True), 1e-9))[:count]


def mutual(desc_a, desc_b):
    """Mutual nearest neighbours by largest dot product (unit vectors)."""
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.zeros((0, 2), int)
    sim = torch.from_numpy(desc_a) @ torch.from_numpy(desc_b).t()
    ab, ba = sim.argmax(1).numpy(), sim.argmax(0).numpy()
    left = np.arange(len(desc_a))
    good = ba[ab] == left
    return np.stack([left[good], ab[good]], 1)


def errors(xy_a, xy_b, homography):
    points = np.concatenate([xy_a, np.ones((len(xy_a), 1))], 1) @ homography.T
    return np.linalg.norm(points[:, :2] / points[:, 2:] - xy_b, axis=1)
