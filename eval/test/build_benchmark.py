#!/usr/bin/env python3
"""Builder for the functional LoRA-fusion benchmark (maintainer tool, hidden with eval/test/).

What it simulates
-----------------
One frozen "base model" with six adapted linear layers (input dim n, output dim m).
For every layer it fixes the statistics of the base model's input activations on
ordinary prompts: a mean vector and a power-law covariance whose top directions are
shared by every prompt.

A *subject* (content concept) adds a low-dimensional latent signal ``G s`` to the
activations of prompts that mention it, and its true output change is ``H s``. Part of
``G`` lives in the base model's dominant shared directions.

A *style* re-renders whatever the base model produces: its true output change on an
ordinary prompt is ``T x = H R^T x``, a rank-6 transformation that reads mostly the
dominant shared directions of the activations (the mean and top principal directions)
plus some private ones. Both adapters therefore use the base model's dominant input
directions, which is where independently trained content and style LoRAs overlap.

For each concept the builder trains a rank-8 LoRA ``B A`` with Adam from a few "images"
(5 latent draws for a subject, 2 for a style), each seen under 16 different base
activations (the noise levels / timesteps of diffusion training), starting from the
usual LoRA init (A small random, B zero) and without prior preservation (the common
default for DreamBooth / StyleDrop LoRAs; prior_weight > 0 turns it on). Content and
style adapters vary in relative strength over a log-uniform 8x range, as community
LoRAs do.

Exports
-------
  data/benchmark/train_inputs.npz   LoRA factors of the visible train pairs
  data/benchmark/train_truth.npz    probe statistics of the train pairs (train scoring)
  data/benchmark/test_inputs.npz    LoRA factors of the held-out test pairs
  eval/test/test_truth.npz          probe statistics of the test pairs (hidden)

The test truth is never written outside eval/test/. Scoring needs only the truth and a
method's merged updates; it never retrains anything.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

LAYER_DIMS = ((64, 64), (96, 64), (64, 96), (96, 96), (128, 96), (128, 128))  # (n_in, m_out)
KINDS = ("content", "style")

BASE_SEED = 730155201
SPLIT_SEEDS = {"train": 440127066, "test": 915733824}
SPLIT_PAIRS = {"train": 32, "test": 64}


@dataclass(frozen=True)
class Config:
    rank: int = 8
    latent: int = 6                 # dimension of a concept's latent signal
    shared_dirs: int = 12           # dominant base directions concepts draw on
    mean_energy: float = 0.25       # ||mean activation||^2 / n
    spectrum_power: float = 1.0     # base covariance eigenvalues ~ i^-power
    tau: float = 0.6                # spread of a concept's latent across prompts
    nu_scale: float = 0.9           # size of a concept's mean latent
    signal_scale: tuple = (1.5, 2.5)
    overlap: tuple = (0.3, 0.9)     # share of a concept embedding inside the shared directions
    content_energy: tuple = (0.35, 2.8)  # content target energy relative to style (= 1), log-uniform
    layer_jitter: float = 0.15
    content_images: int = 5         # DreamBooth: 4-5 subject images
    style_images: int = 2           # StyleDrop-like: one or two style images
    samples_per_image: int = 32     # activations seen per image (noise levels / timesteps / crops)
    prior_shots: int = 0
    prior_weight: float = 0.0       # no prior preservation (diffusers DreamBooth/StyleDrop LoRA default)
    target_noise: float = 0.05      # label-noise energy as a fraction of target energy
    steps: int = 800
    lr: float = 3e-3


def rng_for(*keys: int) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in keys])


def unit_columns(mat: np.ndarray) -> np.ndarray:
    return mat / np.linalg.norm(mat, axis=0, keepdims=True)


# ----------------------------------------------------------------------------------
# Base model statistics (shared by every split)
# ----------------------------------------------------------------------------------

def base_stats(cfg: Config) -> list[dict]:
    layers = []
    for layer, (n, _m) in enumerate(LAYER_DIMS):
        rng = rng_for(BASE_SEED, layer, 0)
        u, _ = np.linalg.qr(rng.standard_normal((n, n)))
        lam = (1.0 / np.arange(1, n + 1)) ** cfg.spectrum_power
        lam *= n / lam.sum()
        m0 = rng.standard_normal(n)
        m0 *= math.sqrt(cfg.mean_energy * n) / np.linalg.norm(m0)
        layers.append({"U": u, "Wg": u * np.sqrt(lam)[None, :], "m0": m0})
    return layers


# ----------------------------------------------------------------------------------
# Concepts
# ----------------------------------------------------------------------------------

def pair_params(split_seed: int, pair: int, cfg: Config) -> dict:
    rng = rng_for(split_seed, pair, 10_000)
    return {
        "content_energy": float(math.exp(rng.uniform(math.log(cfg.content_energy[0]),
                                                     math.log(cfg.content_energy[1])))),
        "overlap_content": float(rng.uniform(*cfg.overlap)),
        "overlap_style": float(rng.uniform(*cfg.overlap)),
        "signal_content": float(rng.uniform(*cfg.signal_scale)),
        "signal_style": float(rng.uniform(*cfg.signal_scale)),
    }


def concept_params(split_seed: int, pair: int, layer: int, kind: str, base: dict,
                   pp: dict, cfg: Config) -> dict:
    n, m = LAYER_DIMS[layer]
    kind_id = KINDS.index(kind)
    rng = rng_for(split_seed, pair, layer, kind_id, 1)
    overlap = pp[f"overlap_{kind}"] + rng.normal(0.0, 0.05)
    overlap = float(np.clip(overlap, 0.05, 0.95))
    signal = pp[f"signal_{kind}"] * math.exp(rng.normal(0.0, cfg.layer_jitter))
    k = cfg.latent
    if kind == "style":
        dominant = np.concatenate([(base["m0"] / np.linalg.norm(base["m0"]))[:, None],
                                   base["U"][:, : cfg.shared_dirs]], axis=1)
        shared = unit_columns(dominant @ rng.standard_normal((cfg.shared_dirs + 1, k)))
        private = unit_columns(rng.standard_normal((n, k)))
        r = math.sqrt(overlap) * shared + math.sqrt(1.0 - overlap) * private
        h = rng.standard_normal((m, k))
        t = h @ r.T
        cur = float(np.sum((t @ base["m0"]) ** 2) + np.sum((t @ base["Wg"]) ** 2))
        h *= math.sqrt(1.0 / cur)
        return {"R": r, "H": h, "energy": 1.0}
    shared = unit_columns(base["U"][:, : cfg.shared_dirs] @ rng.standard_normal((cfg.shared_dirs, k)))
    private = unit_columns(rng.standard_normal((n, k)))
    g = signal * (math.sqrt(overlap) * shared + math.sqrt(1.0 - overlap) * private)
    nu = cfg.nu_scale * rng.standard_normal(k)
    h = rng.standard_normal((m, k))
    energy = pp["content_energy"] * math.exp(rng.normal(0.0, cfg.layer_jitter))
    cur = float(np.sum((h @ nu) ** 2) + cfg.tau**2 * np.sum(h**2))
    h *= math.sqrt(energy / cur)
    return {"G": g, "nu": nu, "H": h, "energy": energy}


def split_truth(split_seed: int, n_pairs: int, cfg: Config, base: list[dict]) -> dict:
    truth: dict[str, np.ndarray] = {
        "n_pairs": np.array(n_pairs, dtype=np.int64),
        "n_layers": np.array(len(LAYER_DIMS), dtype=np.int64),
        "rank": np.array(cfg.rank, dtype=np.int64),
        "tau": np.array(cfg.tau, dtype=np.float64),
        "layer_dims": np.array(LAYER_DIMS, dtype=np.int64),
    }
    for layer, b in enumerate(base):
        truth[f"layer{layer:02d}_m0"] = b["m0"]
        truth[f"layer{layer:02d}_Wg"] = b["Wg"]
    for pair in range(n_pairs):
        pp = pair_params(split_seed, pair, cfg)
        for layer, b in enumerate(base):
            for kind in KINDS:
                cp = concept_params(split_seed, pair, layer, kind, b, pp, cfg)
                prefix = f"pair{pair:03d}_layer{layer:02d}_{kind}"
                for key in ("G", "nu", "R", "H"):
                    if key in cp:
                        truth[f"{prefix}_{key}"] = cp[key]
    return truth


# ----------------------------------------------------------------------------------
# Few-shot LoRA training (batched Adam over every adapter of one layer)
# ----------------------------------------------------------------------------------

def sample_training_set(split_seed: int, pair: int, layer: int, kind: str, base: dict,
                        truth: dict, cfg: Config, n_slots: int):
    n, m = LAYER_DIMS[layer]
    prefix = f"pair{pair:03d}_layer{layer:02d}_{kind}"
    rng = rng_for(split_seed, pair, layer, KINDS.index(kind), 2)
    images = cfg.content_images if kind == "content" else cfg.style_images
    shots = images * cfg.samples_per_image
    h = truth[f"{prefix}_H"]
    if kind == "content":
        g, nu = truth[f"{prefix}_G"], truth[f"{prefix}_nu"]
        energy = float(np.sum((h @ nu) ** 2) + cfg.tau**2 * np.sum(h**2))
        latents = nu[None, :] + cfg.tau * rng.standard_normal((images, cfg.latent))
        s = np.repeat(latents, cfg.samples_per_image, axis=0)
        x_c = base["m0"][None, :] + rng.standard_normal((shots, n)) @ base["Wg"].T + s @ g.T
        y_c = s @ h.T
    else:
        t = h @ truth[f"{prefix}_R"].T
        energy = 1.0
        x_c = base["m0"][None, :] + rng.standard_normal((shots, n)) @ base["Wg"].T
        y_c = x_c @ t.T
    noise_sd = math.sqrt(cfg.target_noise * energy / m)
    y_c = y_c + noise_sd * rng.standard_normal((shots, m))
    x_p = base["m0"][None, :] + rng.standard_normal((cfg.prior_shots, n)) @ base["Wg"].T
    y_p = noise_sd * rng.standard_normal((cfg.prior_shots, m))

    x = np.zeros((n_slots, n))
    y = np.zeros((n_slots, m))
    w = np.zeros(n_slots)
    x[:shots], y[:shots], w[:shots] = x_c, y_c, 1.0 / shots
    end = shots + cfg.prior_shots
    if cfg.prior_shots and kind == "content":
        x[shots:end], y[shots:end], w[shots:end] = x_p, y_p, cfg.prior_weight / cfg.prior_shots
    init_rng = rng_for(split_seed, pair, layer, KINDS.index(kind), 3)
    a0 = init_rng.uniform(-1.0, 1.0, size=(cfg.rank, n)) / math.sqrt(n)
    return x, y, w, a0


def train_loras(x: np.ndarray, y: np.ndarray, w: np.ndarray, a0: np.ndarray, cfg: Config):
    """Minimise sum_i w_i ||B A x_i - y_i||^2 for a batch of adapters with Adam."""
    k, _, m = y.shape
    a = a0.copy()
    b = np.zeros((k, m, cfg.rank))
    ma, va = np.zeros_like(a), np.zeros_like(a)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wcol = w[:, :, None]
    for t in range(1, cfg.steps + 1):
        z = x @ a.transpose(0, 2, 1)                  # (k, N, r)
        resid = z @ b.transpose(0, 2, 1) - y          # (k, N, m)
        rw = 2.0 * resid * wcol
        gb = rw.transpose(0, 2, 1) @ z                # (k, m, r)
        ga = (rw @ b).transpose(0, 2, 1) @ x          # (k, r, n)
        lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / cfg.steps))
        for p, g, mom, vel in ((a, ga, ma, va), (b, gb, mb, vb)):
            mom *= beta1
            mom += (1.0 - beta1) * g
            vel *= beta2
            vel += (1.0 - beta2) * g * g
            mhat = mom / (1.0 - beta1**t)
            vhat = vel / (1.0 - beta2**t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)
    z = x @ a.transpose(0, 2, 1)
    resid = z @ b.transpose(0, 2, 1) - y
    fit = np.sum(np.sum(resid**2, axis=2) * w, axis=1) / np.maximum(
        np.sum(np.sum(y**2, axis=2) * w, axis=1), 1e-12)
    return a, b, fit


def split_inputs(split_seed: int, truth: dict, cfg: Config, base: list[dict]):
    n_pairs = int(truth["n_pairs"])
    inputs: dict[str, np.ndarray] = {
        "n_pairs": np.array(n_pairs, dtype=np.int64),
        "n_layers": np.array(len(LAYER_DIMS), dtype=np.int64),
        "rank": np.array(cfg.rank, dtype=np.int64),
        "layer_dims": np.array(LAYER_DIMS, dtype=np.int64),
    }
    n_slots = max(cfg.content_images, cfg.style_images) * cfg.samples_per_image + cfg.prior_shots
    fits = []
    for layer in range(len(LAYER_DIMS)):
        xs, ys, ws, a0s, keys = [], [], [], [], []
        for pair in range(n_pairs):
            for kind in KINDS:
                x, y, w, a0 = sample_training_set(split_seed, pair, layer, kind, base[layer],
                                                  truth, cfg, n_slots)
                xs.append(x), ys.append(y), ws.append(w), a0s.append(a0)
                keys.append(f"pair{pair:03d}_layer{layer:02d}_{kind}")
        a, b, fit = train_loras(np.stack(xs), np.stack(ys), np.stack(ws), np.stack(a0s), cfg)
        for i, key in enumerate(keys):
            inputs[f"{key}_A"] = a[i].astype(np.float32)
            inputs[f"{key}_B"] = b[i].astype(np.float32)
        fits.extend(fit.tolist())
    return inputs, float(np.mean(fits))


def build_split(split: str, cfg: Config = Config(), n_pairs: int | None = None,
                split_seed: int | None = None):
    seed = SPLIT_SEEDS[split] if split_seed is None else split_seed
    pairs = SPLIT_PAIRS[split] if n_pairs is None else n_pairs
    base = base_stats(cfg)
    truth = split_truth(seed, pairs, cfg, base)
    inputs, fit = split_inputs(seed, truth, cfg, base)
    return inputs, truth, fit


def truth_only(split: str, cfg: Config = Config()) -> dict:
    """Probe statistics alone (pure random draws, no training)."""
    base = base_stats(cfg)
    return split_truth(SPLIT_SEEDS[split], SPLIT_PAIRS[split], cfg, base)


def save(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: (v.astype(np.float32) if v.dtype == np.float64 and v.ndim > 0 else v)
            for k, v in arrays.items()}
    np.savez_compressed(path, **slim)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/benchmark")
    parser.add_argument("--test-truth", default="eval/test/test_truth.npz")
    args = parser.parse_args()
    cfg = Config()
    print("config:", json.dumps(asdict(cfg)))
    data_dir = Path(args.data_dir)
    for split in ("train", "test"):
        inputs, truth, fit = build_split(split, cfg)
        print(f"{split}: {int(truth['n_pairs'])} pairs x {len(LAYER_DIMS)} layers, "
              f"mean relative train residual of the LoRAs = {fit:.4f}")
        save(data_dir / f"{split}_inputs.npz", inputs)
        if split == "train":
            save(data_dir / "train_truth.npz", truth)
        else:
            save(Path(args.test_truth), truth)
    print(f"wrote {data_dir}/train_inputs.npz, train_truth.npz, test_inputs.npz and {args.test_truth}")


if __name__ == "__main__":
    main()
