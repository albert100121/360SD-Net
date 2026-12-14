---
venue: ICRA
year: 2020
repo: albert100121__360SD-Net
url: https://github.com/albert100121/360SD-Net
commit: 5bec51a
paper: "360SD-Net: 360° Stereo Depth Estimation with Learnable Cost Volume"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/run_demo.sh, docker/demo/eval_bundled.py, docker/demo/run_testing.py, docker/demo/compat.py
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "yes"
data: bundled (6 synthetic MP3D/SF3D samples with GT disparity, 3 real-world pairs; MP3D/SF3D datasets only on request)
demo: released MP3D/SF3D checkpoints on the 6 bundled synthetic samples with disparity/depth MAE/RMSE, Realworld checkpoint on 3 real pairs, upstream testing.py on data/inference/MP3D
run_command: docker build -t osrr/albert100121__360sd-net:demo . && docker run --rm --gpus all osrr/albert100121__360sd-net:demo
result: partial
result_detail: "Released checkpoints on 3+3 bundled samples: MP3D disp MAE 0.165 / RMSE 0.611, depth MAE 0.081 / RMSE 0.219 (paper 0.145/0.693, 0.059/0.218); SF3D disp 0.144/0.333, depth 0.093/0.181 (paper 0.103/0.369, 0.034/0.091); full test sets and training gated by request-only datasets"
fixes: PYTHONPATH=models for Python 2 implicit import; sed maxdisp / 4 -> // in the image copy; torchvision 0.2.1 Normalize on RGB channels only (4-channel input); PyTorch 0.4.0 trilinear align_corners=True; numpy.lib.pad alias; skimage as_grey -> as_gray in the demo's real-world path
image_size: 6.5 GB
build_minutes: 1
work_minutes: 35
date: "2026-12-14"
---

## Summary

360SD-Net estimates depth from a top-bottom pair of 360° equirectangular images with a
PSMNet-style network plus polar-angle input, ASPP and a learnable cost volume (LCV). The
repo ships the network, training/testing scripts, three checkpoints (MP3D, SF3D, Realworld)
and a few samples. The MP3D and SF3D stereo datasets are distributed only through a Google
Form request (README and project page). No public copy was found: no release assets and no
other link on the project page. So neither the full Table I evaluation nor training could
be run. I ported the code to PyTorch 2.5.1 in Docker without touching tracked files, ran the
released checkpoints on the 6 bundled synthetic samples that have ground-truth disparity,
and got errors of the same size as Table I. The real-world checkpoint ran on the 3
bundled real pairs, and upstream `testing.py` ran unchanged through a compatibility shim.
Result: **partial**. Inference is reproduced on the bundled samples. The test-set metrics
and training (README: 32 GB GPU) are blocked by the request-only datasets.

## Repository

- `main.py` trains (MP3D, then SF3D fine-tuned from MP3D epoch 50). `testing.py` runs inference.
  `utils/disp2de.py` converts disparity to depth (baseline 0.2 m).
- `models/LCV_ours_sub3.py` and `models/sub_ASPP.py` hold the network (5,306,215 parameters).
- `checkpoints/*/checkpoint.tar` (62 MB in total). `data/inference/{MP3D,SF3D}` has 3 + 3
  samples with `disp_up` ground truth. `data/realworld` has 3 pairs with no ground truth.
- Original environment: Python 2.7, PyTorch 0.4.0, torchvision 0.2.1, CUDA 9.0 (conda explicit list).

## Steps

1. Dataset gate. The README and project page link only to a Google Form for MP3D/SF3D.
   `gh api .../releases` has no assets. As instructed, I did not fill in the form. Training
   is therefore impossible. The README also says training needs a GPU with 32 GB or more.
   That is beyond this 16 GB laptop GPU in any case, unless the batch size were reduced.
2. Dockerfile on `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` plus scikit-image, tqdm and tensorboardX.
3. First run: `ModuleNotFoundError: No module named 'sub_ASPP'`. This is a Python 2 implicit
   relative import. Fixed with `ENV PYTHONPATH=/opt/360SD-Net/models`.
4. `RuntimeError: The size of tensor a (4) must match the size of tensor b (3)` in
   `Normalize`. The input has 4 channels (RGB + polar angle). torchvision 0.2.1 zipped over the 3
   means/stds and left channel 4 unnormalised. `docker/demo/compat.py` restores that behaviour.
5. `TypeError: new(): argument 'size' ... got float` comes from `self.maxdisp / 4 * 3` (Python 2
   integer division). The Dockerfile seds it to `//` in the image copy only.
6. The demo then ran. In PyTorch 0.4.0, trilinear `F.upsample` behaved like
   `align_corners=True`. With the modern default (`False`), disparity MAE more than doubles
   (MP3D 0.367 vs 0.165). `compat.py` therefore defaults to `align_corners=True`, and the demo
   reports both settings.
7. Upstream `testing.py` then failed with `module 'numpy.lib' has no attribute 'pad'` (NumPy 2).
   `compat.py` adds the alias. `docker/demo/run_testing.py` applies the shims and runs `testing.py`
   unchanged via `runpy`. Its `--real` path uses `skimage.io.imread(as_grey=)`, which was
   removed, so the demo's own `eval_bundled.py` handles the real-world images, using `as_gray`.
8. Metrics follow `main.py` validation. Disparity error uses the mask 0 < gt < 68. Depth
   error uses `todepth()`, rows 26:486, and gt depth > 0. Values are per-image means averaged over the 3 images.

## Result

```
[eval] MP3D align_corners=True MEAN over 3: disp MAE 0.1652 RMSE 0.6108 | depth MAE 0.0812 RMSE 0.2187 | 0.465s/img
[eval] MP3D align_corners=False MEAN over 3: disp MAE 0.3667 RMSE 0.6647 | depth MAE 0.1620 RMSE 0.3003 | 0.417s/img
[eval] SF3D align_corners=True MEAN over 3: disp MAE 0.1444 RMSE 0.3325 | depth MAE 0.0931 RMSE 0.1808 | 0.417s/img
[eval] SF3D align_corners=False MEAN over 3: disp MAE 0.3844 RMSE 0.4737 | depth MAE 0.2005 RMSE 0.2475 | 0.417s/img
[eval] realworld hall.png: disp range 0.10..56.92 deg, median depth 2.22 m (rows 26:486), 0.417s
[eval] realworld room.png: disp range 0.12..66.50 deg, median depth 1.94 m (rows 26:486), 0.417s
[eval] realworld stairs.png: disp range 0.08..28.78 deg, median depth 1.72 m (rows 26:486), 0.417s
[eval] paper Table I (full test sets): MP3D disp MAE 0.1447 RMSE 0.6930, depth MAE 0.0593 RMSE 0.2182; SF3D disp MAE 0.1034 RMSE 0.3691, depth MAE 0.0335 RMSE 0.0914
[eval] bundled-sample check: PASS
[demo] upstream testing.py on data/inference/MP3D
Total time:  1.422943353652954 Average time:  0.47431445121765137
[demo] testing.py wrote 3 disparity maps
[demo] RESULT: PASS
```

| | Disp MAE | Disp RMSE | Depth MAE | Depth RMSE | Time |
|---|---|---|---|---|---|
| MP3D paper (full test) | 0.1447 | 0.6930 | 0.0593 | 0.2182 | 0.572 s |
| MP3D here (3 bundled) | 0.1652 | 0.6108 | 0.0812 | 0.2187 | 0.47 s (3080 Laptop) |
| SF3D paper (full test) | 0.1034 | 0.3691 | 0.0335 | 0.0914 | 0.55 s |
| SF3D here (3 bundled) | 0.1444 | 0.3325 | 0.0931 | 0.1808 | 0.42 s |

The errors are of the same size as Table I, and the MP3D depth RMSE matches almost exactly.
With only 3 images per set they are not a test of the paper's numbers. It is also unknown
whether the bundled samples come from the test split.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/albert100121__360SD-Net.git
cd albert100121__360SD-Net
docker build -t osrr/albert100121__360sd-net:demo .
docker run --rm --gpus all osrr/albert100121__360sd-net:demo
# keep outputs: -v <out>:/out -e OUTPUT_DIR=/out
# with the request-only dataset in <data>/MP3D/test:
docker run --rm --gpus all -v <data>:/opt/360SD-Net/data/MP3D osrr/albert100121__360sd-net:demo \
  python docker/demo/run_testing.py --datapath data/MP3D/test/ \
  --checkpoint checkpoints/MP3D_checkpoint/checkpoint.tar --outfile /tmp/out
```

## Limitations / notes

- This is a new replication (training was in scope). No
  training was run, because the training data (MP3D/SF3D 360° stereo sets) is request-only.
- The metrics cover 6 bundled images, not the full test sets. Depth metrics use the crop and
  mask from `main.py` validation; the paper does not say exactly which crop its Table I uses.
- The results depend on reproducing PyTorch 0.4.0 trilinear upsampling (`align_corners=True`).
  With the modern default, disparity MAE is about 2.3 times worse.
- GPU only: the model hard-codes `.cuda()`, so there is no CPU path. Inference at 512x1024 fits easily in the 16 GB laptop GPU.
- The non-root `USER demo` was tested. The demo takes about 15 s.
