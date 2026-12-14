"""Restore PyTorch 0.4.0 / torchvision 0.2.1 behaviour the released checkpoints rely on.

- torchvision 0.2.1 Normalize zipped (channel, mean, std), so with 3 means it
  normalised only the RGB channels of the 4-channel (RGB + polar angle) input
  and left the polar-angle channel untouched; modern Normalize broadcasts and fails.
- numpy.lib.pad (used by testing.py) was removed in NumPy 2; alias it to numpy.pad.
- PyTorch 0.4.0 trilinear F.upsample behaved like align_corners=True.
"""
import numpy as np
import torch.nn.functional as F
from torchvision import transforms

_Normalize = transforms.Normalize
_upsample = F.upsample


class Normalize04(_Normalize):
    def forward(self, tensor):
        n = len(self.mean)
        out = tensor.clone()
        out[:n] = super().forward(tensor[:n])
        return out


def upsample_04(*args, **kwargs):
    kwargs.setdefault('align_corners', True)
    return _upsample(*args, **kwargs)


def apply(align_corners=True):
    transforms.Normalize = Normalize04
    if not hasattr(np.lib, 'pad'):
        np.lib.pad = np.pad
    F.upsample = upsample_04 if align_corners else _upsample
