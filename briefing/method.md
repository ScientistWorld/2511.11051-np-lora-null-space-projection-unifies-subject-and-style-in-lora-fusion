# Paper's Method

## Key Contribution

NP-LoRA is a training-free LoRA fusion method that treats content-style interference as a geometric subspace-overlap problem. Instead of learning merge weights, it protects the style LoRA's principal right-singular subspace and injects only the compatible part of the content LoRA.

## Approach

For each LoRA layer, the style update is represented as `Delta W_s = B_s A_s`. The method extracts the style right-subspace from the top singular vectors of `Delta W_s`; the supplement shows this can be computed efficiently by a thin QR decomposition of `A_s.T`.

Hard projection removes the content update's component in that protected style subspace:

`Delta W_c_perp = Delta W_c (I - Q Q^T)`.

Soft projection uses the paper's Tikhonov relaxation:

`Delta W_c_proj = Delta W_c (I - (mu / (1 + mu)) Q Q^T)`.

The merged update is then `Delta W_m = Delta W_s + Delta W_c_proj`. The paper uses `mu = 0.5` by default and rank 8 LoRAs.

## Main Claims

The primary claim is that projection-based fusion preserves style-critical directions better than weight-based merging while retaining content information. Secondary claims are that soft projection gives a better content-style trade-off than hard projection, the method is training-free, and its merge/inference cost is comparable to direct merging.
