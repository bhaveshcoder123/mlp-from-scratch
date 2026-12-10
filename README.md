# MLP with Backpropagation from Scratch

A NumPy implementation of an arbitrary-depth, fully connected neural network for binary and multiclass classification. The core MLP extends the original XOR implementation and follows the backpropagation equations in IIT Madras CS7015, Lecture 4.

## Google Colab — live demonstration

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bhaveshcoder123/mlp-from-scratch/blob/main/MLP_Colab.ipynb)

Open `MLP_Colab.ipynb` and select **Runtime → Run all**. Because this repository is private, authorize GitHub access in Colab if prompted, or download the notebook and upload it directly at https://colab.research.google.com/. Both official UCI data splits are embedded and verified in the setup cell; no separate data upload, GPU or Drive mount is needed.

- `QUICK_DEMO` (default): all seven studies, 17 configurations, seed 42, 30 epochs; live demonstration only.
- `FULL_REPORT`: all 51 training runs, 100 epochs, seeds 42–44; original report protocol.

The notebook also supports a selectable test-digit prediction and saves all generated CSVs/figures in a mode-specific ZIP. The original executed notebook remains unchanged.

## Setup

Python 3.11+ is recommended. From this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab MLP_From_Scratch.ipynb
```

On Windows, activate using `.venv\Scripts\activate` instead. In Jupyter, select the Python environment just created and choose **Run All Cells**. The notebook is self-contained; it does not depend on other Python source files. A GPU is not required.

## Data

The notebook attempts to download the original UCI Optical Recognition of Handwritten Digits files. If this fails, download them manually and place them in `data/`:

- [optdigits.tra](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra) — 3,823 development observations.
- [optdigits.tes](https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes) — 1,797 observations from different writers.

The development set is split into 3,058 training and 765 validation samples using proportionate stratified sampling. The official test set stays separate. No alternative dataset is automatically substituted. The repository includes the two original files supplied by the group; no separate download is required.

## Notebook contents

1. Single-layer perceptron and configurable MLP (NumPy only).
2. XOR experiments and learned decision boundary.
3. Numerical gradient checking for sigmoid, tanh and ReLU in binary and multiclass networks.
4. Dataset inspection, class distributions, examples and duplicate checks.
5. Random and stratified sampling, normalization, standardization and one-hot encoding.
6. Seven controlled digit-classification experiments: preprocessing, sampling, sample size, activation, width, depth and learning rate.
7. Validation-based configuration selection, learning curves and held-out test evaluation.
8. Confusion matrix, class metrics and misclassified samples.

Each unique digit configuration uses 100 epochs, mini-batches of 32 and three seeds by default (17 distinct configurations, 51 training runs). Shared baseline configurations are run only once per seed. Results are saved to `results/` as CSV files and PNG plots. ReLU uses He initialization in hidden layers; the other layers use the original fan-in strategy. The activation comparison therefore also changes initialization. The sample-size comparison uses a fixed number of epochs, not a fixed number of updates.

## Execution status

All 51 digit training runs have been completed on the original UCI files, using 100 epochs and seeds 42, 43 and 44. The notebook includes captured outputs from those runs (training configurations were executed in batches and the final outputs were assembled from their saved parameters and histories). XOR, six gradient checks, parameter-update and batch-vectorization checks, and sampling checks also passed.

| Model | Mean validation accuracy | Mean official test accuracy (sample SD) |
|---|---:|---:|
| Baseline: normalized sigmoid MLP | 97.91% | 95.10% ± 0.26% |
| Validation-selected: raw-input sigmoid MLP | 98.30% | 95.81% ± 0.22% |

Both models use [64, 32, 10], learning rate 0.1, and batch size 32. The selected configuration uses raw inputs; tanh tied on mean validation accuracy but had slightly higher validation loss. The difference is descriptive, not a claim of statistical significance. The fixed validation split is observation-level, while the official test set is writer-independent.

For faster CPU execution on systems with multithreaded BLAS, launch Jupyter with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 jupyter lab MLP_From_Scratch.ipynb` on macOS/Linux if necessary.

## References

- [CS7015 Lecture 4 — IIT Madras](https://www.cse.iitm.ac.in/~miteshk/CS7015/Slides/Handout/Lecture4.pdf)
- [UCI Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)

The original XOR code was supplied by a group member. AI assistance was used to extend the implementation and assemble and check the notebook. Review the implementation and follow course requirements for attribution and disclosure before submitting.
