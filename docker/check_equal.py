"""Checks: weights file, detection by channel groups, CPU against GPU. check_equal.py <png> <png>"""
import sys

import imageio
import numpy as np
import torch

import rapnet_features as rf


def main():
    torch.set_num_threads(2)
    state = torch.load(rf.WEIGHTS, map_location="cpu")["model"]
    model = rf.load_model()
    own = model.state_dict()
    print("weights: %d tensors in the file, %d in the model, missing %s, unused %s, all equal %s" % (
        len(state), len(own), sorted(set(own) - set(state)), sorted(set(state) - set(own)),
        all(torch.equal(own[k], state[k]) for k in own if k in state)))
    for part in ("dense_feature_extraction", "attention"):
        print("parameters", part, sum(p.numel() for p in getattr(model, part).parameters()))
    data = torch.randn(1, 3, 160, 200)
    with torch.no_grad():
        dense = model.dense_feature_extraction(data)
        print("detection by groups equals the authors' module:",
              torch.equal(rf.detect(model.detection, dense),
                          torch.nonzero(model.detection(dense)[0], as_tuple=False).t()))
    if not torch.cuda.is_available():
        return
    cpu = [rf.extract(model, np.asarray(imageio.imread(f))) for f in sys.argv[1:]]
    model.to("cuda:0")
    for path, one in zip(sys.argv[1:], cpu):
        two = rf.extract(model, np.asarray(imageio.imread(path)))
        a, b = {tuple(p): i for i, p in enumerate(one["xy"])}, {tuple(p): i for i, p in enumerate(two["xy"])}
        both = sorted(set(a) & set(b))
        i, j = [a[p] for p in both], [b[p] for p in both]
        print("CPU / GPU: %d / %d keypoints, %d the same; largest difference P %.1e, R %.1e, descriptor %.1e" % (
            len(a), len(b), len(both), np.abs(one["P"][i] - two["P"][j]).max(), np.abs(one["R"][i] - two["R"][j]).max(),
            np.abs(one["desc"][i] - two["desc"][j]).max()))


if __name__ == "__main__":
    main()
