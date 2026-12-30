# RaP-Net (IROS 2021)

Local features for indoor localization: a VGG-like base net at full resolution gives dense 512-channel features; P is the
largest activation at a detected point, R is a region-wise weight from an attention branch. Score = P/sum(P) * exp(R - mean R).
Inference only: the training code was never released, and neither was the modified ORB-SLAM2 of the paper.

## Code
- `extract_features.py`: the only entry point. Resizes to a longest edge of 640, extracts, NMS, re-weights, keeps the best 520.
  **It saves nothing: the saving block is commented out.** Needs SciPy < 1.3 (`scipy.misc.imresize`).
- `lib/model_test.py`: network, hard detection (from D2-Net); `lib/nms.py`: grid NMS; `lib/utils.py`: preprocessing, interpolation.
- Weights: GitHub release 1.0, `models.zip` with `rapnet.overall.pth` only (`rapnet.basenet.pth` of the README is not in it).

## Docker (added for the replication)
- Build and demo: `docker build -t osrr/ivipsourcecode__rap-net:demo .`, `docker run --rm --init osrr/ivipsourcecode__rap-net:demo`
- `docker/rapnet_features.py`: callable version of the script with the authors' functions; detection by channel groups to save memory.
- HPatches (`<data>` holds hpatches-sequences-release, `<out>` is writable by uid 1000 or use `-u`):
  `docker run --rm --init --gpus all -v <data>:/d:ro -v <out>:/out osrr/ivipsourcecode__rap-net:demo python docker/eval_hpatches.py /d/hpatches-sequences-release /out/hp640`
  then `python docker/summarize.py /out/hp640`. Add `--max-edge 100000 --max-sum 100000 --sequences 10` for native size,
  or `--no-nms` to match all detections (closest to Fig. 3 of the paper).
- `docker/eval_persons.py <PennFudanPed> <out.npz>`: share of the best features on people.
- `docker/check_equal.py <png> <png>`: weights, grouped detection, CPU against GPU.
- About 6 GB of RAM or GPU memory for 640x640 images; on two CPU cores close to a minute for 360x270.
