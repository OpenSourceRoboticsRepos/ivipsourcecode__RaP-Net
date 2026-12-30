"""Features and matches of RaP-Net and RootSIFT on HPatches, one npz per sequence (see summarize.py).

eval_hpatches.py <hpatches-sequences-release> <out dir> [--max-edge 640] [--sequences N per kind]
"""
import argparse
import os
import time

import imageio
import numpy as np
import torch

import rapnet_features as rf

# left out by D2-Net (too large)
LARGE = {"i_contruction", "i_crownnight", "i_dc", "i_pencils", "i_whitebuilding",
         "v_artisans", "v_astronautis", "v_talent"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("out")
    parser.add_argument("--max-edge", type=int, default=640)
    parser.add_argument("--max-sum", type=int, default=1500)
    parser.add_argument("--sequences", type=int, default=1000)
    parser.add_argument("--no-nms", action="store_true", help="keep all detections (matches Fig. 3 of the paper best)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = rf.load_model(device)
    names = sorted(set(os.listdir(args.data)) - LARGE)
    names = [n for kind in "iv" for n in [m for m in names if m.startswith(kind + "_")][:args.sequences]]
    print(len(names), "sequences on", device)
    for name in names:
        target = os.path.join(args.out, name + ".npz")
        if os.path.exists(target):
            continue
        save, sets, seconds = {}, {}, []
        try:
            for k in range(1, 7):
                image = np.asarray(imageio.imread(os.path.join(args.data, name, "%d.ppm" % k)))
                start = time.time()
                feat = rf.extract(model, image, args.max_edge, args.max_sum, not args.no_nms)
                seconds.append(time.time() - start)
                total = len(feat["P"])
                for key in ("xy", "P", "R"):
                    save["%s_%d" % (key, k)] = feat[key]
                save["Rmap_stats_%d" % k] = np.array([feat["Rmap"].min(), feat["Rmap"].mean(), feat["Rmap"].max()])
                save["detected_%d" % k] = feat["detected"]
                chosen = {"all": np.arange(total)}
                for count in (520, 1000):
                    chosen["P%d" % count] = rf.order(feat, "P")[:count]
                    chosen["RP%d" % count] = rf.order(feat, "RP")[:count]
                sets[k] = {m: (feat["xy"][i], feat["desc"][i]) for m, i in chosen.items()}
                sets[k]["sift520"] = rf.rootsift(image, 520, args.max_edge)
                sets[k]["siftall"] = rf.rootsift(image, total, args.max_edge)
        except RuntimeError as error:
            if "out of memory" not in str(error):
                raise
            print(name, "left out: GPU memory", image.shape, flush=True)
            torch.cuda.empty_cache()
            continue
        for k in range(2, 7):
            save["H_%d" % k] = np.loadtxt(os.path.join(args.data, name, "H_1_%d" % k))
            for method in sets[1]:
                (xy1, d1), (xy2, d2) = sets[1][method], sets[k][method]
                pairs = rf.mutual(d1, d2)
                save["m_%s_%d" % (method, k)] = np.concatenate([xy1[pairs[:, 0]], xy2[pairs[:, 1]]], 1)
                save["n_%s_%d" % (method, k)] = np.array([len(xy1), len(xy2)])
        save["seconds"] = np.array(seconds)
        np.savez_compressed(target, **save)
        print(name, total, "keypoints, %.2f s per image" % np.median(seconds), flush=True)


if __name__ == "__main__":
    main()
