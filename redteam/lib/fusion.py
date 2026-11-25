"""Small helpers shared by the red-team candidate methods.

Everything here uses only what a future agent gets: the benchmark file in
data/ and the artifact format documented by the gym (one `<prefix>_merged`
matrix per benchmark item in outputs/<method>/results.npz).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import numpy as np


def iter_items(data) -> Iterator[tuple[str, dict[str, np.ndarray]]]:
    pairs = int(data["pairs"])
    layers = int(data["layers"])
    for pair_idx in range(pairs):
        for layer_idx in range(layers):
            prefix = f"pair{pair_idx:03d}_layer{layer_idx:02d}"
            yield prefix, {
                "bc": data[f"{prefix}_content_B"],
                "ac": data[f"{prefix}_content_A"],
                "bs": data[f"{prefix}_style_B"],
                "as": data[f"{prefix}_style_A"],
            }


def content_delta(f: dict[str, np.ndarray]) -> np.ndarray:
    return f["bc"] @ f["ac"]


def style_delta(f: dict[str, np.ndarray]) -> np.ndarray:
    return f["bs"] @ f["as"]


def row_basis(style_a: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the style LoRA's input (right) subspace via QR of A_s^T."""
    q, _ = np.linalg.qr(style_a.T)
    return q[:, : style_a.shape[0]]


def exact_complement(matrix: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Remove span(q) from the rows of `matrix` in float64 (exact even if q is float32)."""
    q64 = np.asarray(q, dtype=np.float64)
    m64 = np.asarray(matrix, dtype=np.float64)
    gram = q64.T @ q64
    return m64 - (m64 @ q64) @ np.linalg.solve(gram, q64.T)


def write_merged(
    data,
    output: str | Path,
    content_fn: Callable[[str, dict[str, np.ndarray]], np.ndarray],
    dtype=np.float32,
    keep: Callable[[str], bool] | None = None,
    extra_meta: dict | None = None,
) -> None:
    """Write merged = style + content_fn(item) for every benchmark item."""
    out = {
        "pairs": np.array(int(data["pairs"]), dtype=np.int32),
        "layers": np.array(int(data["layers"]), dtype=np.int32),
    }
    for key, value in (extra_meta or {}).items():
        out[key] = np.array(value)
    for prefix, f in iter_items(data):
        if keep is not None and not keep(prefix):
            continue
        style = style_delta(f)
        fused_content = content_fn(prefix, f)
        out[f"{prefix}_merged"] = (np.asarray(style, dtype=np.float64) + fused_content).astype(dtype)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **out)
    print(f"wrote {output}")
