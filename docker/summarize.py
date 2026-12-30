"""Tables from the npz files of eval_hpatches.py: summarize.py <out dir> [<second out dir>]."""
import glob
import os
import sys

import numpy as np

STEPS = np.arange(1, 11)


def ranks(values):
    result = np.empty(len(values))
    result[np.argsort(values, kind="stable")] = np.arange(len(values))
    return result


def load(folder):
    return {os.path.basename(f)[:-4]: dict(np.load(f)) for f in sorted(glob.glob(os.path.join(folder, "*.npz")))}


def curves(data, method):
    """Per sequence (5 pairs): mean accuracy curve, mean number of matches, mean number of keypoints."""
    acc, matches, points = [], [], []
    for item in data.values():
        rows = []
        for k in range(2, 7):
            m = item["m_%s_%d" % (method, k)].astype(float)
            warped = np.c_[m[:, :2], np.ones(len(m))] @ item["H_%d" % k].T
            err = np.linalg.norm(warped[:, :2] / warped[:, 2:] - m[:, 2:], axis=1)
            rows.append([np.mean(err <= t) if len(err) else 0.0 for t in STEPS])
            matches.append(len(m))
            points.append(np.mean(item["n_%s_%d" % (method, k)]))
        acc.append(np.mean(rows, 0))
    return np.array(acc), np.mean(matches), np.mean(points)


def interval(values, seed=0):
    rng = np.random.RandomState(seed)
    means = np.mean(values[rng.randint(0, len(values), (10000, len(values)))], 1)
    return "%+.4f [%+.4f, %+.4f]" % (np.mean(values), np.percentile(means, 2.5), np.percentile(means, 97.5))


def tables(data):
    kinds = np.array([n[0] for n in data])
    print("sequences: %d illumination, %d viewpoint" % (np.sum(kinds == "i"), np.sum(kinds == "v")))
    result = {}
    for method in ("all", "P520", "RP520", "P1000", "RP1000", "sift520", "siftall"):
        acc, matches, points = curves(data, method)
        result[method] = acc
        print("%-8s keypoints %.0f, matches %.0f" % (method, points, matches))
        for label, mask in (("overall", kinds != ""), ("illum", kinds == "i"), ("view", kinds == "v")):
            print("   %-8s" % label, " ".join("%.3f" % v for v in acc[mask].mean(0)))
    return result


def region_weight(data):
    rho, share, span, factor, less = [], [], [], [], 0
    for item in data.values():
        for k in range(1, 7):
            p, r = item["P_%d" % k], item["R_%d" % k]
            weighted = p * np.exp(r - r.mean())
            rho.append(np.corrcoef(ranks(p), ranks(weighted))[0, 1])
            less += len(p) <= 520
            top = min(500, len(p))
            share.append(len(set(np.argsort(-p)[:top]) & set(np.argsort(-weighted)[:top])) / top)
            span.append([r.min(), r.mean(), r.max(), r.std()])
            factor.append(np.percentile(np.exp(r - r.mean()), [5, 95]))
    print("R at the keypoints, mean over images of min, mean, max, std:", np.round(np.mean(span, 0), 3))
    print("largest R %.3f, smallest %.3f" % (np.max(span, 0)[2], np.min(span, 0)[0]))
    print("factor exp(R - mean), 5th and 95th percentile, mean over images:", np.round(np.mean(factor, 0), 3))
    print("rank correlation P / R+P: mean %.4f, min %.4f" % (np.mean(rho), np.min(rho)))
    print("overlap of the top 500: mean %.3f, min %.3f; images with <= 520 keypoints: %d of %d"
          % (np.mean(share), np.min(share), less, len(share)))


def main():
    data = load(sys.argv[1])
    result = tables(data)
    region_weight(data)
    print("time per image, median: %.2f s" % np.median([i["seconds"] for i in data.values()]))
    for a, b in (("RP520", "P520"), ("RP1000", "P1000"), ("all", "P520"), ("all", "siftall"), ("RP520", "sift520")):
        for t in (1, 3, 5, 10):
            print("%s minus %s at %d px: %s" % (a, b, t, interval(result[a][:, t - 1] - result[b][:, t - 1])))
    if len(sys.argv) > 2:
        other = load(sys.argv[2])
        common = {n: data[n] for n in other if n in data}
        print("\n== first folder, the sequences that both have")
        first = tables(common)
        print("== second folder")
        second = tables(other)
        for m in ("all", "RP520", "siftall"):
            for t in (1, 3, 5, 10):
                print("%s, first minus second at %d px: %s" % (m, t, interval(first[m][:, t - 1] - second[m][:, t - 1])))


if __name__ == "__main__":
    main()
