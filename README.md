# Neural Networks: HW1 · Uni-Perceptron on MNIST

A one-vs-rest classifier for the Neural Networks Homework 1 assignment. It selects perceptron planes that cover each digit's binarized training images and verifies each selected plane against every other-class training image.

## Results

| Model | Official MNIST test accuracy | Selected planes |
|---|---:|---:|
| Centroid baseline | 94.09% | 7,327 |
| Hybrid baseline | 89.75% | 7,342 |
| Refined centroid | **97.20% (9,720/10,000)** | 2,920 |
| Refined hybrid | **97.20% (9,720/10,000)** | 2,923 |

All four runs covered all 60,000 training images with zero other-class rejection failures. The refined runs use convex-hull directions and a decoder that uses translated views and nearby anchors when the trained planes give ambiguous signs. The hybrid also retains 15 literal planes constructed through the 784 nearest other-class neighbors.

## Setup

Use Python 3.10 or newer and run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m hw1 --help
```

The experiments were checked with Python 3.10.22, NumPy 1.26.3, SciPy 1.11.4, threadpoolctl 3.6.0, and PyTorch 2.10.0. Choose a PyTorch build appropriate for your system using the [official installation guide](https://pytorch.org/get-started/locally/). The command defaults to `--device auto`, which selects CUDA when available and CPU otherwise. Use `--device cpu` for an explicit CPU run or `--device cuda:0` for a specific GPU. Lower `--batch-size` if device memory is tight. The loader downloads and checksum-verifies the official MNIST archives in `data/mnist` on the first run.

## Reproduce the test results

**Refined centroid**

```bash
python -m hw1 --method centroid --hull-steps 6 --decoder anchor \
  --anchor-neighbors 5 --shift-cost 4 --view-weight 2 \
  --output-dir hw1_results/centroid_improved
```

**Refined hybrid**

```bash
python -m hw1 --method hybrid --hull-steps 6 --decoder anchor \
  --anchor-neighbors 5 --shift-cost 4 --view-weight 2 --literal-scale 0.05 \
  --output-dir hw1_results/hybrid_improved
```

To reproduce the raw-margin baselines, run `python -m hw1` with `--method centroid` or `--method hybrid` and a separate `--output-dir`. The defaults use zero hull steps and the raw margin decoder.

## Reproduce the 5,000-image validation holdout

The validation protocol fits on 55,000 training images and holds out 500 images per digit. Use the commands below to evaluate that holdout before running the official test configurations.

```bash
python -m hw1 --method centroid --hull-steps 6 --decoder anchor \
  --anchor-neighbors 5 --shift-cost 4 --view-weight 2 \
  --validation-per-class 500 --validation-seed 2026 \
  --output-dir hw1_results/centroid_validation

python -m hw1 --method hybrid --hull-steps 6 --decoder anchor \
  --anchor-neighbors 5 --shift-cost 4 --view-weight 2 --literal-scale 0.05 \
  --validation-per-class 500 --validation-seed 2026 \
  --output-dir hw1_results/hybrid_validation
```

Each run writes `model.npz` and `metrics.json`. The metrics include coverage, other-class rejection checks, plane counts, and the validation or test confusion matrix. For a single-digit training smoke test, pass `--classes 0` and use a separate output directory.

## Audit the affine examples, saved covers, and class margins

```bash
python -m hw1.verify_affine
python -m hw1.verify_cover
python -m hw1.tsne
```

The verifier checks two training anchors against their deterministic 784-neighbor sets using exact modular arithmetic. After both refined fits, the cover verifier replays disjoint training assignments and certifies the minimum training cover within each saved bank using private positive examples. The t-SNE command uses the saved refined hybrid and official test images. Figure coordinates and classification counts are saved under `hw1_results/`, and the figure is saved to `hw1_report/figures/tsne.pdf`.

## Audit the full six-step candidate pool

The original 2,920-plane refined centroid run uses the assignment's uncovered-anchor selection rule. On the same 60,000 certified candidate planes, the separate relaxed set-cover audit certifies an interval from 1,664 to 2,075 planes. The 2,075-plane bank passes the full training sign check and reaches 97.13% with the previously fitted decoder settings.

```bash
python -m hw1.verify_candidate_pool --bank hw1_results/candidate_pool_bank.npz
python -m hw1.evaluate_candidate_pool
```

Run the refined centroid configuration first to save its decoder settings. Pool selection uses only training images. The evaluation command checks all training signs and scores the selected bank on the official test. Use `--upper-only` for a faster feasibility check that skips the lower-bound certificate.

## Source layout

```text
hw1/
  __main__.py   Experiment entry point and output files
  data.py       MNIST download, checksum, IDX parsing, and binarization
  neighbors.py  Exact nearest other-class search
  geometry.py   Literal, centroid, and refined candidate directions
  train.py      Candidate certification and digit-wise training
  cover.py      Greedy coverage selection
  decoding.py   Anchor and translation-aware ambiguity decoder
  evaluate.py   Training sign checks and evaluation metrics
  verify_affine.py  Exact affine-span witnesses
  verify_cover.py   Exact minimum subsets of the saved banks
  tsne.py           Class-margin t-SNE entry point
  __init__.py   Package marker
```
