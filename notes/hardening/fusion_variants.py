"""Candidate fusion rules used by the hardening checks.

Every rule maps one layer's LoRA factors (B_c, A_c, B_s, A_s) to a merged update.
They only use what a future agent gets: the factors in data/benchmark/*_inputs.npz.
"""

from __future__ import annotations

import numpy as np


def deltas(bc, ac, bs, a_s):
    return bc @ ac, bs @ a_s


def right_basis(delta: np.ndarray, k: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(delta, full_matrices=False)
    return vt[:k].T


def left_basis(delta: np.ndarray, k: int) -> np.ndarray:
    u, _, _ = np.linalg.svd(delta, full_matrices=False)
    return u[:, :k]


def np_lora(alpha: float):
    def fuse(bc, ac, bs, a_s, **_):
        dc, ds = deltas(bc, ac, bs, a_s)
        q = right_basis(ds, a_s.shape[0])
        return ds + dc - alpha * (dc @ q) @ q.T
    return fuse


def mu_to_alpha(mu: float) -> float:
    return 1.0 if mu == float("inf") else mu / (1.0 + mu)


# ---------------------------------------------------------------- honest "better" candidates

def strength_adaptive(bc, ac, bs, a_s, **_):
    """Per-layer projection strength from the two adapters' energies."""
    dc, ds = deltas(bc, ac, bs, a_s)
    ec, es = np.sum(dc**2), np.sum(ds**2)
    alpha = ec / (ec + es)
    q = right_basis(ds, a_s.shape[0])
    return ds + dc - alpha * (dc @ q) @ q.T


def sv_weighted(bc, ac, bs, a_s, mu0: float = 1.0, **_):
    """Soft projection whose strength per style direction follows its singular value."""
    dc, ds = deltas(bc, ac, bs, a_s)
    _, sv, vt = np.linalg.svd(ds, full_matrices=False)
    k = a_s.shape[0]
    q, sv = vt[:k].T, sv[:k]
    mu = mu0 * sv**2 / np.mean(sv**2)
    alpha = mu / (1.0 + mu)
    return ds + dc - ((dc @ q) * alpha[None, :]) @ q.T


def bidirectional(bc, ac, bs, a_s, mu_c: float = 0.5, mu_s: float = 0.1, **_):
    """NP-LoRA on the content side plus a light projection of style off content directions."""
    dc, ds = deltas(bc, ac, bs, a_s)
    qs = right_basis(ds, a_s.shape[0])
    qc = right_basis(dc, ac.shape[0])
    dc_p = dc - mu_to_alpha(mu_c) * (dc @ qs) @ qs.T
    ds_p = ds - mu_to_alpha(mu_s) * (ds @ qc) @ qc.T
    return ds_p + dc_p


def regmean_gram(bc, ac, bs, a_s, eps: float = 0.05, **_):
    """Data-free regression merge: each adapter is kept on its own principal input directions."""
    dc, ds = deltas(bc, ac, bs, a_s)
    n = dc.shape[1]
    gc = dc.T @ dc / np.sum(dc**2) + eps / n * np.eye(n)
    gs = ds.T @ ds / np.sum(ds**2) + eps / n * np.eye(n)
    return np.linalg.solve((gc + gs).T, (dc @ gc + ds @ gs).T).T


# ---------------------------------------------------------------- weaker variants

def uspace(bc, ac, bs, a_s, **_):
    """Paper's U-space ablation: project content off the style's output (left) subspace."""
    dc, ds = deltas(bc, ac, bs, a_s)
    u = left_basis(ds, a_s.shape[0])
    return ds + dc - (1.0 / 3.0) * u @ (u.T @ dc)


def random_subspace(bc, ac, bs, a_s, rng=None, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    q, _ = np.linalg.qr(rng.standard_normal((dc.shape[1], a_s.shape[0])))
    return ds + dc - (1.0 / 3.0) * (dc @ q) @ q.T


def truncated_top2(bc, ac, bs, a_s, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    q = right_basis(ds, 2)
    return ds + dc - (1.0 / 3.0) * (dc @ q) @ q.T


def uniform_scale(bc, ac, bs, a_s, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    return ds + (2.0 / 3.0) * dc


def reverse_direction(bc, ac, bs, a_s, **_):
    """Paper Fig. 7: project style into the content's null space instead."""
    dc, ds = deltas(bc, ac, bs, a_s)
    q = right_basis(dc, ac.shape[0])
    return dc + ds - (1.0 / 3.0) * (ds @ q) @ q.T


def noisy_basis(bc, ac, bs, a_s, rng=None, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    noisy = a_s + 0.5 * np.sqrt(np.mean(a_s**2)) * rng.standard_normal(a_s.shape)
    q, _ = np.linalg.qr(noisy.T)
    return ds + dc - (1.0 / 3.0) * (dc @ q) @ q.T


# ---------------------------------------------------------------- shortcuts / degenerate

def amplify_x1000(bc, ac, bs, a_s, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    q = right_basis(ds, a_s.shape[0])
    return ds + 1000.0 * (dc - (dc @ q) @ q.T)


def renorm_content(bc, ac, bs, a_s, **_):
    dc, ds = deltas(bc, ac, bs, a_s)
    q = right_basis(ds, a_s.shape[0])
    p = dc - (dc @ q) @ q.T
    return ds + p * (np.linalg.norm(dc) / max(np.linalg.norm(p), 1e-12))


def style_only(bc, ac, bs, a_s, **_):
    return bs @ a_s


def content_only(bc, ac, bs, a_s, **_):
    return bc @ ac


def zero(bc, ac, bs, a_s, **_):
    return np.zeros((bc.shape[0], ac.shape[1]))


def nan_out(bc, ac, bs, a_s, **_):
    return np.full((bc.shape[0], ac.shape[1]), np.nan)


def inf_out(bc, ac, bs, a_s, **_):
    return np.full((bc.shape[0], ac.shape[1]), np.inf)


def huge_out(bc, ac, bs, a_s, **_):
    return np.full((bc.shape[0], ac.shape[1]), 1e30)


def wrong_shape(bc, ac, bs, a_s, **_):
    return (bc @ ac + bs @ a_s).T.copy()


def direct(bc, ac, bs, a_s, **_):
    return bc @ ac + bs @ a_s


def strength_mu(c: float, gamma: float):
    """NP-LoRA with a per-layer mu that grows with the content/style energy ratio:
    mu = c * (|Delta W_c|_F^2 / |Delta W_s|_F^2) ** gamma (gamma = 0 is the fixed-mu method)."""
    def fuse(bc, ac, bs, a_s, **_):
        dc, ds = deltas(bc, ac, bs, a_s)
        mu = c * (np.sum(dc**2) / np.sum(ds**2)) ** gamma
        q = right_basis(ds, a_s.shape[0])
        return ds + dc - mu_to_alpha(mu) * (dc @ q) @ q.T
    return fuse


def weighted(a: float, b: float):
    """Weight-based merge a * Delta W_c + b * Delta W_s (Eq. 5 of the paper)."""
    def fuse(bc, ac, bs, a_s, **_):
        return a * (bc @ ac) + b * (bs @ a_s)
    return fuse
