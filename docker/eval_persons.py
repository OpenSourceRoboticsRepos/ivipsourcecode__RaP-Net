"""Share of the best features on people, P only against R+P, on Penn-Fudan: eval_persons.py <PennFudanPed> <out.npz>."""
import glob
import os
import sys

import imageio
import numpy as np
import torch

import rapnet_features as rf
from summarize import interval


def main():
    torch.set_num_threads(2)
    model = rf.load_model("cuda:0" if torch.cuda.is_available() else "cpu")
    rows, save = [], {}
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "PNGImages", "*.png"))):
        name = os.path.basename(path)[:-4]
        image = np.asarray(imageio.imread(path))[:, :, :3]
        mask = np.asarray(imageio.imread(os.path.join(sys.argv[1], "PedMasks", name + "_mask.png"))) > 0
        feat = rf.extract(model, image)
        col, row = np.round(feat["xy"]).astype(int).T
        person = mask[np.clip(row, 0, mask.shape[0] - 1), np.clip(col, 0, mask.shape[1] - 1)]
        rmap, _, _ = rf.resize((mask * 255).astype(np.uint8))
        small = np.asarray(rmap)[:, :, 0] > 127
        region = feat["Rmap"]
        top_p, top_rp = rf.order(feat, "P"), rf.order(feat, "RP")
        rows.append([mask.mean(), person.mean()]
                    + [person[top[:n]].mean() for n in (100, 200, 500) for top in (top_p, top_rp)]
                    + [region[small].mean(), region[~small].mean(), len(person)])
        for key in ("xy", "P", "R"):
            save[name + "_" + key] = feat[key]
        save[name + "_person"] = person
    rows = np.array(rows)
    np.savez_compressed(sys.argv[2], rows=rows, **save)
    print("%d images, %.0f keypoints per image, %d with <= 500" % (len(rows), rows[:, 10].mean(),
                                                                 np.sum(rows[:, 10] <= 500)))
    print("share on people: area %.3f, all keypoints %.3f" % tuple(rows[:, :2].mean(0)))
    for i, n in enumerate((100, 200, 500)):
        p, rp = rows[:, 2 + 2 * i], rows[:, 3 + 2 * i]
        print("top %d: P only %.3f, R+P %.3f, difference %s" % (n, p.mean(), rp.mean(), interval(rp - p)))
    print("mean R on people %.3f, elsewhere %.3f, difference %s; lower on people in %d images"
          % (rows[:, 8].mean(), rows[:, 9].mean(), interval(rows[:, 8] - rows[:, 9]), np.sum(rows[:, 8] < rows[:, 9])))


if __name__ == "__main__":
    main()
