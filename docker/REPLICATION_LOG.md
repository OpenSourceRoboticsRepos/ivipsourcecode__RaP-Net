---
venue: IROS
year: 2021
repo: ivipsourcecode__RaP-Net
url: https://github.com/ivipsourcecode/RaP-Net
commit: b9faa28
paper: "RaP-Net: A Region-wise and Point-wise Weighting Network to Extract Robust Features for Indoor Localization"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/ (run_demo.py, rapnet_features.py, eval_hpatches.py, summarize.py, eval_persons.py, check_equal.py, fetch_weights.py)
base_image: python:3.7-slim-bookworm (PyTorch 1.7.1, SciPy 1.2.3)
gpu_required: optional
data: "weights 43 MB from the GitHub release (in the image); HPatches 1.28 GB and Penn-Fudan 54 MB downloaded for the evaluation"
demo: runs the released script unchanged, then matches two images with warped copies (P only, R+P, RootSIFT); offline, CPU
run_command: "docker build -t osrr/ivipsourcecode__rap-net:demo . && docker run --rm --init osrr/ivipsourcecode__rap-net:demo"
result: partial
result_detail: "HPatches MMA at 3/5/10 px 0.347/0.521/0.638 with the released NMS (paper 0.58/0.70/0.75): criterion not met; without NMS, a setting found afterwards, 0.587/0.705/0.751 on all 108 sequences, equal to Fig. 3; at the released top 520, R+P is 0.06 to 0.10 below P only; indoor localization not testable"
fixes: "SciPy pinned below 1.3 for imresize; saving code is commented out upstream, so a callable version was added (same output as the script); detection by channel groups to fit in 6 GB"
image_size: 2.08 GB
build_minutes: 3
work_minutes: 98
date: "2026-12-30"
---

## Summary
The released weights and code run, but the released pipeline does not give the HPatches curve of Fig. 3: mean matching accuracy (MMA) is 0.11 to 0.23 lower at 3 to 10 px. The cause is the non-maximum suppression (NMS) in the script: without it, matching all detections on the 108 sequences gives the curve of the figure within 0.01 at every threshold. The region-wise weight R does what the paper says on people (fewer of the best features fall on them), but it costs matching accuracy when the number of features is limited, as in the released script. The paper's main result, indoor localization, could not be tested.

## Repository
One script, `extract_features.py`, and the network; no training, evaluation or SLAM code. The README announces `rapnet.basenet.pth` and `rapnet.overall.pth`, but release 1.0 holds only the second, so the claim that the base net was frozen could not be checked. All 40 tensors of the file load into the model (7,635,264 parameters in the base net, 1,360,161 in the region-wise branch). Licence GPL-3.0.

## Steps
1. Criterion written before the first run (`criterion.txt`), not changed; later diagnostics are in `amendments.txt`.
2. The released script runs with SciPy 1.2.3 and **writes nothing**: its saving block is commented out. `docker/rapnet_features.py` repeats its steps with the authors' functions. Keypoints, scores and descriptors are identical to the script's variables on two images (reduced to 400 px).
3. The authors' detection holds several 512-channel maps at once. I apply their module to groups of 32 channels and take the 27x27 maximum in two steps; the detections are equal on a random 160x200 input. CPU and GPU give the same keypoints on two images (P differs by up to 1.2e-3).

## Result
```
[demo] released script: 520 keypoints in memory, files written: []
[demo] docker/rapnet_features.py gives the same keypoints and descriptors: True
[demo] face     P top520    520   520     352  0.369  0.838  0.980
[demo] RESULT: PASS
```
**HPatches, longest edge 640, errors in original pixels, mean over 540 pairs, mutual nearest neighbours.** Paper values are read from the pixels of Fig. 3 (error about 0.01).

| Method | keypoints / matches | 1 px | 2 px | 3 px | 5 px | 10 px |
|---|---|---|---|---|---|---|
| Paper, ours (the two curves coincide) | not given | 0.198 | 0.434 | 0.580 | 0.702 | 0.750 |
| All after the released NMS (R+P = P) | 2687 / 1281 | 0.089 | 0.220 | 0.347 | 0.521 | 0.638 |
| **All, without NMS (run at review, post hoc)** | 10498 / 4093 | 0.197 | 0.441 | 0.587 | 0.705 | 0.751 |
| P only, top 520 | 519 / 250 | 0.112 | 0.245 | 0.357 | 0.504 | 0.607 |
| R+P, top 520 (released setting) | 519 / 231 | 0.095 | 0.203 | 0.293 | 0.412 | 0.503 |
| Paper, Hessian-Affine + RootSIFT | not given | 0.266 | 0.436 | 0.525 | 0.612 | 0.691 |
| RootSIFT (OpenCV), 520 | 506 / 234 | 0.352 | 0.479 | 0.532 | 0.577 | 0.600 |
| RootSIFT, as many as RaP-Net | 1963 / 875 | 0.342 | 0.474 | 0.529 | 0.575 | 0.598 |

At 3/5/10 px, all after NMS: illumination 0.441/0.602/0.683 (paper 0.68/0.77/0.80), viewpoint 0.260/0.445/0.596 (paper 0.49/0.64/0.71).

**Why lower?** Diagnostics made after the result, on 16 evenly spaced sequences, MMA at 1/3/5/10 px: released NMS 0.095/0.340/0.502/0.601 (2455 keypoints); **no NMS 0.219/0.580/0.677/0.715 (9117 keypoints)**; no NMS with 'caffe' preprocessing 0.193/0.541/0.643/0.684. Measuring errors in resized pixels (108 sequences, with NMS) gives 0.516/0.630/0.650 at 3/5/10 px, which closes only part of the gap.

**Is the region-wise weight useful?**
- R at the keypoints: 0.36 on average, up to 3.76; the factor exp(R - mean) is mostly 0.73 to 1.85. It changes the ranking a lot: rank correlation 0.60, 45 % of the top 500 in common.
- HPatches, R+P minus P only, top 520 (bootstrap over sequences, 95 %): -0.065 [-0.074, -0.055] at 3 px, -0.092 [-0.105, -0.080] at 5 px; top 1000: -0.039 and -0.059. The paper reports no difference. Without a limit the two are equal by construction, because only the order changes.
- Penn-Fudan, 170 street images (not the paper's indoor scenes): people cover 17.3 % of the area and hold 23.2 % of all keypoints. Share of the top 500 on people: 28.5 % for P only, 23.2 % for R+P (-0.054 [-0.063, -0.044]); top 100: 34.1 % and 20.3 %. So R+P puts fewer features on people than P; in the top 500 this only brings them back to their share of all keypoints. Mean R is lower on people in 149 of 170 images.

**Native size against 640 px** (14 of 20 sequences; 6 did not fit in GPU memory), all after NMS: 0.444/0.524/0.542 at 3/5/10 px against 0.396/0.529/0.598. **Time:** median 2.85 s per image at 640 px on the Quadro P3000 (load 2 to 3).
**Criteria:** C1, MMA within 0.05 of Fig. 3 at 3, 5 and 10 px: not met (-0.23, -0.18, -0.11). C2, R+P and P only within 0.02 at the top 520: not met (-0.06, -0.09, -0.10). C3, same output as the released script: met.

## How to reproduce
`git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ivipsourcecode__RaP-Net.git`, `cd ivipsourcecode__RaP-Net`, then the run command above (about 2 minutes on 2 cores, up to 6 GB of RAM). For HPatches, unpack `hpatches-sequences-release.zip` (huggingface.co/datasets/vbalnt/hpatches) in `<data>` and follow `CLAUDE.md`; `--no-nms` gives the setting closest to the figure.

## Limitations / notes
- That the authors plotted all detections without NMS is an inference from the agreement; the paper does not say it. The setting was found after seeing the first result, so C1 stays "not met" for the released pipeline.
- Not run: SuperPoint (licence), D2-Net, and Fig. 5 and 6 (modified ORB-SLAM2 not released, data by request form).
- In the script, if no keypoint is found, the `except EmptyTensorError: pass` branch goes on with undefined or old `ids` (read in the code, not triggered). The paper speaks of 500 features, the script keeps 520.
- Review (main session): MMA recomputed from the saved matches with separate code, equal for all rows; share of features on people recomputed (28.5 / 23.2 %). The run without NMS was extended to all 108 sequences (45 min on the GPU): overall 0.197/0.441/0.587/0.705/0.751 at 1/2/3/5/10 px (paper 0.198/0.434/0.580/0.702/0.750), illumination 0.686/0.768/0.796 and viewpoint 0.495/0.646/0.709 at 3/5/10 px. With a limit of 520 features and no NMS, R+P is again below P only (-0.108 at 3 px, 95 % interval -0.126 to -0.089).
