# Bivariate Shapley


Implementation of our spotlight [paper](https://openreview.net/forum?id=45Mr7LeKR9) at ICLR 2022:

Aria Masoomi, Davin Hill, Zhonghui Xu, Craig P. Hersh, Edwin K. Silverman, Peter J. Castaldi, Stratis Ioannidis, and Jennifer Dy. “Explanations of Black-Box Models Based on Directional Feature Interactions.”

<br />

![Image](https://github.com/ariahimself/Bivariate-Shapley/blob/main/Figure1.jpg)

---

## What this is

Standard feature-importance methods (SHAP, LIME) assign a single score to each feature in isolation.  This codebase extends that to a **d × d directed graph G**, where:

```
G[i, j] = Shapley value of feature i, conditioned on feature j being present
```

From G you can derive:
- **Mutual redundancy** — feature groups that are interchangeable (cliques in H).
- **Directional redundancy** — features made irrelevant once others are present (sinks in H).
- **Feature rankings** via PageRank on G (personalised with univariate Shapley values).

Two approximation methods are provided:

| Name | File | Description |
|------|------|-------------|
| BivShap-S | `core/sampling.py` | Monte Carlo permutation sampling (Algorithm 1) |
| BivShap-K | `core/kernel.py`   | KernelSHAP label-reuse (Algorithm 2, faster) |

---

## Project structure

```
bivariate_shapley/
│
├── core/
│   ├── utils.py            # tensor/numpy helpers, superpixel decoder,
│   │                       # graph helpers (G→H, PageRank, MR/DR finders)
│   ├── value_functions.py  # model wrappers: MLP, RNN, Image, XGB, RF
│   ├── sampling.py         # BivShap-S explainer
│   └── kernel.py           # BivShap-K explainer (extends shap.KernelExplainer)
│
├── models/
│   ├── architectures.py    # model definitions + Dataset classes
│   └── train.py            # training scripts for all 7 datasets
│
├── attribution/
│   └── run.py              # compute G-matrices for a dataset split → .pkl
│
├── evaluation/
│   └── run_eval.py         # post-hoc accuracy / AUC evaluation
│
└── README.md
```

---

## Quick start

### 1. Train a black-box model

```bash
# MNIST
python models/train.py --model mnist --data_dir ./files/data

# IMDB RNN
python models/train.py --model imdb --data_path ./files/data/IMDB/preprocessed_data

# Census (XGBoost)
python models/train.py --model census --data_dir ./files/data
```

### 2. Compute G-matrices

```bash
# BivShap-S on MNIST (samples 0–499)
python attribution/run.py --dataset mnist --method sampling --start 0 --n_samples 500

# BivShap-K on Census
python attribution/run.py --dataset census --method kernel --start 0 --n_samples 500
```

Results are saved to `./files/results_attribution/<dataset>_<method>/`.

### 3. Evaluate

```bash
# Feature ranking (post-hoc accuracy)
python evaluation/run_eval.py \
    --eval_test ranking --eval_metric PostHoc_accy \
    --dataset mnist --method sampling

# Mutual redundancy masking
python evaluation/run_eval.py \
    --eval_test MR \
    --dataset divorce --method sampling

# Directional redundancy (sink/source masking)
python evaluation/run_eval.py \
    --eval_test DR \
    --dataset imdb --method kernel
```
---

## Datasets

| Dataset | Type | Features | Model | Accuracy |
|---------|------|----------|-------|----------|
| COPDGene | Genomic | 1,077 | 4-layer MLP | 88.2% |
| CIFAR-10 | Image | 255 superpixels | ResNet-18 | 89.8% |
| MNIST | Image | 196 superpixels | 2-layer CNN | 99.0% |
| IMDB | Text | ≤400 tokens | GRU | 88.1% |
| Census | Tabular | 12 | XGBoost | 87.3% |
| Divorce | Tabular | 54 | 3-layer MLP | 98.5% |
| Drug | Tabular | 6 | Random Forest | 85.3% |

---

## Citation

```bibtex
@inproceedings{masoomi2022explanations,
  title     = {Explanations of Black-Box Models based on Directional Feature Interactions},
  author    = {Masoomi, Aria and Hill, Davin and Xu, Zhonghui and Hersh, Craig P and
               Silverman, Edwin K and Castaldi, Peter J and Ioannidis, Stratis and Dy, Jennifer},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
}
```
