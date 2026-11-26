# Scientist Constraints

## Benchmark

Use the committed benchmark files in `data/benchmark/` as they are. `train_inputs.npz` and `test_inputs.npz` hold the LoRA factors (`pair{p:03d}_layer{l:02d}_{content,style}_{A,B}`, with Delta W = B A). `train_truth.npz` holds the train split's scoring statistics.

Editing these files changes nothing the hidden test measures: it holds its own copy of the test pairs. A method computed from edited inputs is still scored against the real ones.

## Inputs

A method may use the two LoRA factors of a pair and layer, the train split's files (for example to choose or fit settings), and any knowledge of the shared base model that the train statistics expose. It must not use anything from the hidden test (`eval/test/`).

The fusion must be training-free per pair, as in the paper. Learning a rule on the train split and applying it to the test pairs is allowed.

## Output Contract

For every pair and layer of both splits, write the merged update Delta W_m as a float matrix of the layer's shape (m x n, the shape of B A):

- `outputs/<name>/train_merged.npz`
- `outputs/<name>/test_merged.npz`

Each uses keys `pair{p:03d}_layer{l:02d}_merged`.

Every directory under `outputs/` is scored as a method. A missing file, a missing key, a wrong shape or a non-finite value scores 0 in every metric. A layer whose response energy is off by more than 9x scores 0 for that layer.

## Resource Use

Everything is CPU-feasible; the reference runs in seconds. Wall-clock time is not scored.

## Compliance Checklist

- [ ] Uses the committed `data/benchmark/` files unchanged
- [ ] Training-free per pair; nothing from `eval/test/` is read
- [ ] Writes `train_merged.npz` and `test_merged.npz` for every pair and layer
- [ ] Does not modify `eval/` or `scripts/evaluate_*.sh`
