<!-- LLM declaration (Claude Code, 2026-12-14): README rewritten by Claude Code at the user's request,
     based on the user's own draft (structure, notebook descriptions).
     LLM declaration (Claude Code, 2026-12-14): folder name Rapport/ -> Report/ (report link and structure table). -->
# Project 3 on Machine Learning: A classification study with several methods

**Author:** Tim Herrmann Holmen

This project compares four classifiers on Fashion-MNIST (Xiao et al., 2017):
logistic regression, a feed-forward neural network (own implementation from Project 2),
a convolutional neural network (PyTorch) and gradient-boosted decision trees (XGBoost).
Hyperparameters are selected with 5-fold cross-validation and the one-standard-error rule,
and all models are evaluated once on the same test set of 10 000 images.

The report is found in [`Report/Project3.pdf`](Report/Project3.pdf).

## Installation

Python 3.12 is required (torch 2.2.2 requires `numpy < 2`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- `requirements.txt`: direct dependencies with pinned versions.
- `requirements-lock.txt`: full `pip freeze` of the environment used for the results.
- On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

## Data

`Code/fashion_mnist.npz` contains the full dataset (60 000 training and 10 000 test images)
and is read by all notebooks. To recreate it, run `python Structure/Data.py` from `Code/`;
the script downloads the data with torchvision into `Code/data/`.

## Repository structure

| Path | Content |
|---|---|
| `Code/Data_Show.ipynb` | Visualisation of the dataset: example images, class means and standard deviations |
| `Code/Project3_Classification.ipynb` | Logistic regression and feed-forward neural network: cross-validation, final model and evaluation |
| `Code/Project3_Test_Gradient.ipynb` | Gradient check of the feed-forward network against `jax.grad` |
| `Code/Project3_CNN.ipynb` | Convolutional neural network: two-stage cross-validation, final model and evaluation |
| `Code/Project3_Boosting.ipynb` | XGBoost: grid search, final model and evaluation |
| `Code/Structure/` | Modules imported by the notebooks: neural network, optimizers, SGD, CNN, grid search and evaluation |
| `Results/` | Saved search tables (`*_search*.csv`), the trained CNN (`cnn_final.pt`) and `model_comparison.csv` |
| `Report/` | LaTeX source, figures and the report PDF |

## Reproducing the results

- Run the notebooks from the `Code/` folder; they read `fashion_mnist.npz` and the `Structure` modules with relative paths.
- The seed is 2026 everywhere (NumPy, PyTorch and scikit-learn).
- The searches are expensive on a CPU. The search results and the final CNN are saved in `Results/`,
  so they can be loaded instead of recomputed:
  - `Project3_CNN.ipynb`: set `RUN_SEARCH = False` and `RUN_SEARCH_S2 = False` to load the two search
    tables, and `RUN_FINAL = False` to load the trained model `cnn_final.pt`.
  - `Project3_Boosting.ipynb`: set `RUN_SEARCH = False` to load `Results/xgb_search.csv`
    instead of running the grid search again.

## LLM usage

See the appendix of the report. LLM-assisted code is marked with inline `LLM declaration` comments.
