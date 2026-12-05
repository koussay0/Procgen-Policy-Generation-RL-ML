import torch
import torch.nn.functional as F


def _random_window(x, pad, mode="constant"):
    """Pad by `pad` on every side, then crop back to the original size."""
    n, c, h, w = x.shape
    dev = x.device
    if mode == "constant":
        xp = F.pad(x, (pad, pad, pad, pad))
    else:
        xp = F.pad(x, (pad, pad, pad, pad), mode=mode)
    i = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    j = torch.randint(0, 2 * pad + 1, (n,), device=dev)
    rows = i[:, None] + torch.arange(h, device=dev)[None, :]
    cols = j[:, None] + torch.arange(w, device=dev)[None, :]
    bi = torch.arange(n, device=dev)[:, None, None, None]
    ci = torch.arange(c, device=dev)[None, :, None, None]
    return xp[bi, ci, rows[:, None, :, None], cols[:, None, None, :]]


def random_crop(x, pad=8):
    """
    Random crop, independent per sample.
    Zero-pads by `pad` pixels, then crops a window of the original size.
    The black border is part of the transform. x: (N, C, H, W) in [0, 1].
    """
    return _random_window(x, pad, mode="constant")


def random_shift(x, pad=4):
    """
    Translation by at most `pad` pixels. Replicate padding, so the image moves
    without a black border. Distinct from random_crop, which is a stronger
    zero-padded crop.
    """
    return _random_window(x, pad, mode="replicate")


def random_cutout(x, size=16):
    """Zero a random square of side `size`, independent per sample."""
    n, _, h, w = x.shape
    dev = x.device
    y = torch.randint(0, h, (n,), device=dev)
    x0 = torch.randint(0, w, (n,), device=dev)
    yy = torch.arange(h, device=dev)[None, :]
    xx = torch.arange(w, device=dev)[None, :]
    row_mask = (yy >= y[:, None]) & (yy < (y[:, None] + size))
    col_mask = (xx >= x0[:, None]) & (xx < (x0[:, None] + size))
    mask = row_mask[:, None, :, None] & col_mask[:, None, None, :]
    return x.masked_fill(mask, 0.0)


def color_jitter(x, brightness=0.4, contrast=0.4):
    """Per-sample brightness and contrast. Output stays in [0, 1]."""
    n = x.shape[0]
    dev = x.device
    scale = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) * 2.0 - 1.0) * brightness
    y = x * scale
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    contrast_scale = 1.0 + (torch.rand(n, 1, 1, 1, device=dev) * 2.0 - 1.0) * contrast
    return (y - mean).mul(contrast_scale).add(mean).clamp(0.0, 1.0)


def apply_aug(name, x, crop_pad=8, shift_pad=4, cutout_size=16):
    """One of: none, crop, shift, cutout, color."""
    if name is None or name == "none":
        return x
    if name == "crop":
        return random_crop(x, crop_pad)
    if name == "shift":
        return random_shift(x, shift_pad)
    if name == "cutout":
        return random_cutout(x, cutout_size)
    if name == "color":
        return color_jitter(x)
    raise ValueError("unknown augmentation: {}".format(name))
