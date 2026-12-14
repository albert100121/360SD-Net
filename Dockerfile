# 360SD-Net (ICRA 2020): 360-degree stereo depth estimation with a learnable cost volume.
#
# Build:  docker build -t osrr/albert100121__360sd-net:demo .
# Demo:   docker run --rm --gpus all osrr/albert100121__360sd-net:demo
#   Runs the released MP3D / SF3D checkpoints on the bundled synthetic samples
#   (data/inference, with ground-truth disparity) and reports disparity/depth
#   MAE and RMSE, then runs the Realworld checkpoint on data/realworld and
#   upstream testing.py on data/inference/MP3D. Ends with "[demo] RESULT: PASS|FAIL".
#   Outputs go to $OUTPUT_DIR (default: a fresh temporary directory).
#   Mount a host dir with -v <host_dir>:/out -e OUTPUT_DIR=/out to keep them.
#
# The code targets PyTorch 0.4.0 / Python 2.7. Ported to PyTorch 2.5.1 without editing
# tracked files: PYTHONPATH=models (Python 2 implicit imports), a sed on the image copy
# for integer division, and docker/demo/compat.py (torchvision 0.2.1 Normalize on the RGB
# channels only, PyTorch 0.4.0 trilinear align_corners=True, numpy.lib.pad alias).
# Full MP3D/SF3D test sets are only distributed on request (Google Form), not here.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir scikit-image==0.24.0 tqdm==4.67.1 tensorboardX==2.6.2.2

WORKDIR /opt/360SD-Net
COPY . /opt/360SD-Net
# Python 2 integer division in the cost-volume size (maxdisp / 4 * 3), applied to the image copy only.
RUN sed -i 's#self.maxdisp / 4 \* 3#self.maxdisp // 4 * 3#g' models/LCV_ours_sub3.py \
 && grep -c 'self.maxdisp // 4 \* 3' models/LCV_ours_sub3.py

RUN useradd -m -u 1000 demo && chown -R demo:demo /opt/360SD-Net
USER demo
ENV MPLCONFIGDIR=/tmp \
    PYTHONPATH=/opt/360SD-Net/models
CMD ["bash", "docker/demo/run_demo.sh"]
