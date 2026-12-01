"""Geometry parametrisations for the cVAE, and aspect-ratio sample weights.

The cVAE learns (and outputs) a standardised geometry vector. Two parametrisations are supported:

  raw  h_pill, d_pill, w_pill, d_sep, w_sep, angle                      (the reference; plain StandardScaler)
  ar   log(h / sqrt(d w)), log(d / w), log(sqrt(d w)), d_sep, w_sep, angle

`ar` puts the in-plane aspect ratio d/w (the strongest single predictor of the dip position, see
tools/aspect_ratio_check.py) and the height-to-footprint ratio on their own axes, separate from the pillar size.
Log ratios are symmetric (d/w = 2 and w/d = 2 are equally far from a square pillar). The map is exactly
invertible: s = sqrt(d w), r = d / w  ->  d = s sqrt(r), w = s / sqrt(r), h = s exp(u0).

`GeoScaler` duck-types sklearn's StandardScaler (transform / inverse_transform / mean_ / scale_), so the rest of
the code only needs `torch_inverse` where it differentiates through the decoder (designer.py).
"""
from __future__ import annotations

import numpy as np
import torch

PARAMS = ("raw", "ar")
AR_NAMES = ("log_h_over_s", "log_d_over_w", "log_s", "d_sep", "w_sep", "angle")


def to_features(geo, param: str):
    """(N, 6) physical geometry -> (N, 6) unscaled features."""
    if param == "raw":
        return np.asarray(geo, dtype=np.float64)
    h, d, w, ds, ws, a = np.asarray(geo, dtype=np.float64).T
    s = np.sqrt(d * w)
    return np.column_stack([np.log(h / s), np.log(d / w), np.log(s), ds, ws, a])


def from_features(u, param: str):
    """Inverse of to_features; works on numpy arrays and torch tensors."""
    if param == "raw":
        return u
    lib = torch if isinstance(u, torch.Tensor) else np
    s, sr = lib.exp(u[:, 2]), lib.exp(0.5 * u[:, 1])
    cols = [s * lib.exp(u[:, 0]), s * sr, s / sr, u[:, 3], u[:, 4], u[:, 5]]
    return lib.stack(cols, 1) if lib is torch else np.column_stack(cols)


class GeoScaler:
    """Feature map + standardisation. param='raw' is numerically identical to the reference StandardScaler."""

    def __init__(self, param: str = "raw", mean=None, scale=None):
        if param not in PARAMS:
            raise ValueError(f"param must be one of {PARAMS}, got {param!r}")
        self.param = param
        self.mean_ = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale_ = None if scale is None else np.asarray(scale, dtype=np.float64)

    def fit(self, geo, rows=None):
        u = to_features(geo if rows is None else np.asarray(geo)[rows], self.param)
        self.mean_, self.scale_ = u.mean(0), u.std(0)
        return self

    def transform(self, geo):
        return (to_features(geo, self.param) - self.mean_) / self.scale_

    def inverse_transform(self, scaled):
        return from_features(np.asarray(scaled, dtype=np.float64) * self.scale_ + self.mean_, self.param)

    def torch_inverse(self, scaled: torch.Tensor) -> torch.Tensor:
        """Differentiable scaled -> physical, on the tensor's device and dtype."""
        m = torch.as_tensor(self.mean_, dtype=scaled.dtype, device=scaled.device)
        s = torch.as_tensor(self.scale_, dtype=scaled.dtype, device=scaled.device)
        return from_features(scaled * s + m, self.param)


def elongation(geo) -> np.ndarray:
    """In-plane elongation max(d/w, w/d) >= 1."""
    d, w = np.asarray(geo)[:, 1], np.asarray(geo)[:, 2]
    return np.maximum(d / w, w / d)


def ar_weights(geo, n_bins: int = 16, max_ratio: float = 10.0) -> np.ndarray:
    """Per-sample weights ~ 1 / p(log(d/w)), so every in-plane aspect ratio counts equally in the loss.

    p is a histogram over the given rows. Weights are clipped to max_ratio x the smallest weight (the sparse tails
    hold only a few dozen samples; unclipped they would dominate a batch) and normalised to mean 1.
    """
    x = np.log(np.asarray(geo)[:, 1] / np.asarray(geo)[:, 2])
    counts, edges = np.histogram(x, bins=n_bins)
    b = np.clip(np.digitize(x, edges[1:-1]), 0, n_bins - 1)
    w = 1.0 / counts[b]
    w = np.minimum(w, w.min() * max_ratio)
    return (w / w.mean()).astype(np.float32)
