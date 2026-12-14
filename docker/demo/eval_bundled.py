"""Evaluate the released 360SD-Net checkpoints on the samples bundled in data/.

Synthetic samples (data/inference/{MP3D,SF3D}) ship ground-truth disparity, so
disparity MAE/RMSE (mask 0 < gt < maxdisp, as in main.py) and depth MAE/RMSE
(rows 26:486, gt depth > 0, as in main.py validation) are computed per image.
Real-world samples have no ground truth: the predicted disparity/depth is saved.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import skimage.io
import torch
import torch.nn as nn
from torchvision import transforms

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compat  # noqa: E402
compat.apply()
from dataloader import preprocess  # noqa: E402
from models import LCV_ours_sub3  # noqa: E402

MAXDISP = 68
LR_PAD = 32
H, W = 512, 1024


def todepth(disp, b=0.2):
    theta = math.pi - ((np.arange(H) + 0.5) * math.pi / H)
    theta = np.tile(theta[:, None], (1, W))
    a1, a2 = b * np.sin(theta), b * np.cos(theta)
    de = np.zeros_like(disp, dtype=np.float64)
    m = disp > 0
    de[m] = a1[m] / np.tan(disp[m] / 180 * math.pi) + a2[m]
    return de


EQUI = np.tile(np.array([(i - 0.5) / 512 * 180 for i in range(256, -256, -1)])[:, None, None], (1, 1024, 1))


def prep(path, real):
    if real:
        img = np.tile(skimage.io.imread(path, as_gray=True)[:, :, None], (1, 1, 3)) * 255
        t = transforms.Compose([transforms.ToTensor()])
    else:
        img = skimage.io.imread(path)
        t = preprocess.get_transform(augment=False)
    x = t(np.concatenate([img, EQUI], 2)).numpy()[None]
    x = np.pad(x, ((0, 0), (0, 0), (0, 0), (LR_PAD, LR_PAD)), mode='wrap')
    return torch.FloatTensor(x).cuda()


def load(ckpt):
    model = nn.DataParallel(LCV_ours_sub3(MAXDISP), device_ids=[0]).cuda()
    state = torch.load(ckpt, map_location='cuda', weights_only=False)
    model.load_state_dict(state['state_dict'])
    model.eval()
    return model


def infer(model, root, name, real=False):
    up = prep(os.path.join(root, 'image_up', name), real)
    down = prep(os.path.join(root, 'image_down', name), real)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model(up, down)
    torch.cuda.synchronize()
    return torch.squeeze(out).cpu().numpy()[:, LR_PAD:-LR_PAD], time.time() - t0


def evaluate(dataset, outdir, align):
    compat.apply(align)
    model = load('checkpoints/%s_checkpoint/checkpoint.tar' % dataset)
    root = 'data/inference/%s' % dataset
    rows = []
    for name in sorted(os.listdir(os.path.join(root, 'image_up'))):
        pred, dt = infer(model, root, name)
        gt = np.load(os.path.join(root, 'disp_up', name[:-4] + '.npy'))
        m = (gt > 0) & (gt < MAXDISP)
        e = pred[m] - gt[m]
        dg, dp = todepth(gt)[26:486], todepth(pred)[26:486]
        md = dg > 0
        ed = dp[md] - dg[md]
        rows.append([np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(ed).mean(), np.sqrt((ed ** 2).mean()), dt])
        if align:
            np.save(os.path.join(outdir, '%s_%s' % (dataset, name[:-4] + '.npy')), pred)
        print('[eval] %s align_corners=%s %s: disp MAE %.4f RMSE %.4f | depth MAE %.4f RMSE %.4f | %.3fs'
              % ((dataset, align, name) + tuple(rows[-1])))
    mean = np.mean(rows, 0)
    print('[eval] %s align_corners=%s MEAN over %d: disp MAE %.4f RMSE %.4f | depth MAE %.4f RMSE %.4f | %.3fs/img'
          % ((dataset, align, len(rows)) + tuple(mean)))
    del model
    torch.cuda.empty_cache()
    return mean


def realworld(outdir):
    compat.apply(True)
    model = load('checkpoints/Realworld_checkpoint/checkpoint.tar')
    root = 'data/realworld'
    ok = True
    for name in sorted(os.listdir(os.path.join(root, 'image_up'))):
        pred, dt = infer(model, root, name, real=True)
        depth = todepth(pred)
        np.save(os.path.join(outdir, 'realworld_' + name[:-4] + '.npy'), pred)
        vis = (np.clip(pred / max(pred.max(), 1e-6), 0, 1) * 255).astype(np.uint8)
        skimage.io.imsave(os.path.join(outdir, 'realworld_' + name), vis, check_contrast=False)
        d = depth[26:486][depth[26:486] > 0]
        ok = ok and np.isfinite(pred).all()
        print('[eval] realworld %s: disp range %.2f..%.2f deg, median depth %.2f m (rows 26:486), %.3fs'
              % (name, pred.min(), pred.max(), np.median(d), dt))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    ok = True
    for ds in ('MP3D', 'SF3D'):
        m = evaluate(ds, args.outdir, align=True)
        evaluate(ds, args.outdir, align=False)
        ok = ok and m[0] < 0.5 and m[3] < 0.5
    ok = realworld(args.outdir) and ok
    print('[eval] paper Table I (full test sets): MP3D disp MAE 0.1447 RMSE 0.6930, depth MAE 0.0593 RMSE 0.2182;'
          ' SF3D disp MAE 0.1034 RMSE 0.3691, depth MAE 0.0335 RMSE 0.0914')
    if ok:
        open(os.path.join(args.outdir, 'PASS'), 'w').close()
    print('[eval] bundled-sample check: %s' % ('PASS' if ok else 'FAIL'))


if __name__ == '__main__':
    main()
