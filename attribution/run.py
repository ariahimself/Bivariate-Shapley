"""
Attribution runner — computes bivariate Shapley G-matrices for a dataset split
and saves results to disk as a pickle.

Usage (BivShap-S):
    python attribution/run.py --dataset mnist     --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset cifar10   --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset copd      --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset divorce   --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset drug      --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset census    --method sampling --start 0   --n_samples 500
    python attribution/run.py --dataset imdb      --method sampling --start 0   --n_samples 250

Usage (BivShap-K):
    python attribution/run.py --dataset mnist   --method kernel --start 0 --n_samples 500
    ... (same options)

Each run saves a single .pkl file to:
    ./files/results_attribution/<dataset>_<method>/<start>-<end>.pkl

The .pkl contains a dict with keys:
    x_list, label_list, unary_list, matrix_list, time_list
"""

import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.utils import (
    make_dir, save_dict, load_model, tensor2numpy, superpixel_to_mask
)
from core.value_functions import (
    MLPValueFunction, RNNValueFunction, ImageValueFunction,
    XGBValueFunction, RandomForestValueFunction,
)
from core.sampling import BivariateShaplySampling
from core.kernel  import BivariateKernelExplainer


# ── Dataset configurations ─────────────────────────────────────────────────────

DATASET_CONFIGS = {
    "mnist": dict(
        model_path   = "./files/trained_bb_models/mnist_model.pt",
        data_dir     = "./files/data",
        n_superpixels= 196,
        baseline     = "zero",
        m            = 1000,
        gpu          = True,
    ),
    "cifar10": dict(
        model_path   = "./files/trained_bb_models/cifar10_model.pt",
        data_dir     = "./files/data",
        n_superpixels= 255,
        baseline     = "zero",
        m            = 1000,
        gpu          = True,
    ),
    "copd": dict(
        model_path   = "./files/trained_bb_models/copd_model.pt",
        data_path    = "./files/data/COPD.h5",
        baseline     = "zero",
        m            = 1000,
        gpu          = False,
    ),
    "divorce": dict(
        model_path   = "./files/trained_bb_models/divorce_model.pt",
        data_path    = "./files/data/divorce.h5",
        baseline     = "three",   # 3 = neutral response
        m            = 2000,
        gpu          = False,
    ),
    "drug": dict(
        model_path   = "./files/trained_bb_models/drug_model.pkl",
        data_path    = "./files/data/drug.h5",
        baseline     = "zero",
        m            = 5000,
        gpu          = False,
    ),
    "census": dict(
        model_path   = "./files/trained_bb_models/census_model.json",
        data_dir     = "./files/data",
        baseline     = "fixed",   # mean of training features
        m            = 2000,
        gpu          = False,
    ),
    "imdb": dict(
        model_path   = "./files/trained_bb_models/imdb_rnn_model.pt",
        data_path    = "./files/data/IMDB/preprocessed_data",
        baseline     = "zero",
        m            = 1000,
        gpu          = True,
    ),
}


# ── Loader helpers ─────────────────────────────────────────────────────────────

def _load_image_dataset(name, cfg):
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    data_dir = cfg["data_dir"]

    if name == "mnist":
        ds = datasets.MNIST(data_dir, train=False, download=True, transform=transforms.ToTensor())
    else:  # cifar10
        mean, std = [0.507, 0.487, 0.441], [0.267, 0.256, 0.276]
        ds = datasets.CIFAR10(data_dir, train=False, download=True,
                              transform=transforms.Compose([
                                  transforms.ToTensor(),
                                  transforms.Normalize(mean, std),
                              ]))
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    return ds, loader


def _load_tabular_dataset(name, cfg):
    from torch.utils.data import DataLoader
    if name == "copd":
        from models.architectures import COPDDataset
        ds = COPDDataset(cfg["data_path"], train=False)
    elif name == "divorce":
        from models.architectures import DivorceDataset
        ds = DivorceDataset(cfg["data_path"], train=False)
    elif name == "drug":
        from models.architectures import DrugDataset
        ds = DrugDataset(cfg["data_path"], train=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    return ds, loader


def _load_census(cfg):
    import pandas as pd
    X_test  = pd.read_pickle(os.path.join("./files/data", "census_x_test.pkl"))
    X_train = pd.read_pickle(os.path.join("./files/data", "census_x_train.pkl"))
    y_test  = np.loadtxt(os.path.join("./files/data", "census_y_test.csv"))
    baseline = X_train.to_numpy().mean(axis=0, keepdims=True)
    return X_test, y_test, baseline


def _load_imdb(cfg):
    from torch.utils.data import DataLoader
    from models.architectures import IMDBDataset, pad_collate
    ds = IMDBDataset(cfg["data_path"], vocab_size=10000, max_length=400,
                     train=False, labels_only=True, padding=False)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0,
                        collate_fn=pad_collate)
    return ds, loader


# ── Value function builders ────────────────────────────────────────────────────

def _build_value_function(name, cfg, method):
    model = load_model(cfg["model_path"])

    if name in ("mnist", "cifar10"):
        n_sp = cfg.get("n_superpixels", 0)
        return ImageValueFunction(model, binary=False,
                                  num_superpixels=n_sp,
                                  sp_mapping=superpixel_to_mask)

    if name in ("copd", "divorce"):
        return MLPValueFunction(model, binary=True)

    if name == "drug":
        import pickle
        with open(cfg["model_path"], "rb") as f:
            rf = pickle.load(f)
        return RandomForestValueFunction(rf)

    if name == "census":
        import xgboost as xgb
        xgb_model = xgb.Booster()
        xgb_model.load_model(cfg["model_path"])
        return XGBValueFunction(xgb_model)

    if name == "imdb":
        return RNNValueFunction(model)

    raise ValueError(f"Unknown dataset: {name}")


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_attribution(name, method, start, n_samples, verbose=False):
    cfg = DATASET_CONFIGS[name]
    end = start + n_samples

    save_dir = f"./files/results_attribution/{name}_{method}"
    make_dir(save_dir)
    save_file = os.path.join(save_dir, f"{start}-{end - 1}.pkl")

    value_fn = _build_value_function(name, cfg, method)

    # ── Build explainer ────────────────────────────────────────────────────────
    if method == "sampling":
        n_sp = cfg.get("n_superpixels", 0)
        explainer_kwargs = dict(
            value_function = value_fn,
            m              = cfg["m"],
            baseline       = cfg["baseline"],
            num_superpixels= n_sp,
            sp_mapping     = superpixel_to_mask if n_sp > 0 else None,
        )
        # IMDB is the only dataset that needs an exclude_list
        if name == "imdb":
            explainer_kwargs["exclude_list"] = [0]
        explainer = BivariateShaplySampling(**explainer_kwargs)

    # ── Collect results ────────────────────────────────────────────────────────
    x_list, label_list, unary_list, matrix_list, time_list = [], [], [], [], []

    if name in ("mnist", "cifar10"):
        _, loader = _load_image_dataset(name, cfg)
        n_sp = cfg.get("n_superpixels", 0)

        for idx, (x, label) in enumerate(loader):
            if idx < start:  continue
            if idx >= end:   break
            t0 = time.time()
            x_np = tensor2numpy(x)

            if method == "sampling":
                phi, G = explainer.explain(x_np)
            else:
                value_fn.init_baseline(x_np, num_superpixels=n_sp,
                                       sp_mapping=superpixel_to_mask)
                bk = BivariateKernelExplainer(value_fn, np.zeros((5, n_sp)))
                x_sp = np.ones((1, n_sp))
                phi = bk.shap_values(x_sp, silent=True, l1_reg=False).reshape(-1)
                G   = bk.phi_b

            time_list.append(time.time() - t0)
            x_list.append(x_np)
            label_list.append(label[0].item())
            unary_list.append(phi)
            matrix_list.append(G)
            if verbose or (idx % 10 == 0):
                print(f"[{name}] {idx+1:4d} | avg {np.mean(time_list):.2f}s")

    elif name in ("copd", "divorce"):
        _, loader = _load_tabular_dataset(name, cfg)

        for idx, (x, label) in enumerate(loader):
            if idx < start:  continue
            if idx >= end:   break
            t0  = time.time()
            x_np = tensor2numpy(x)

            if method == "sampling":
                phi, G = explainer.explain(x_np)
            else:
                value_fn.init_baseline(x_np)
                x_bg = np.zeros_like(x_np) + (3 if name == "divorce" else 0)
                bk   = BivariateKernelExplainer(value_fn, x_bg)
                phi  = bk.shap_values(x_np, silent=True, l1_reg=False).reshape(-1)
                G    = bk.phi_b

            time_list.append(time.time() - t0)
            x_list.append(x_np)
            label_list.append(label[0].item())
            unary_list.append(phi)
            matrix_list.append(G)
            if verbose or (idx % 10 == 0):
                print(f"[{name}] {idx+1:4d} | avg {np.mean(time_list):.2f}s")

    elif name == "drug":
        _, loader = _load_tabular_dataset(name, cfg)

        for idx, (x, label) in enumerate(loader):
            if idx < start:  continue
            if idx >= end:   break
            t0  = time.time()

            if method == "sampling":
                phi, G = explainer.explain(tensor2numpy(x))
            else:
                x_np = tensor2numpy(x)
                value_fn.init_baseline(x_np)
                bk  = BivariateKernelExplainer(value_fn, np.zeros_like(x_np))
                phi = bk.shap_values(x_np, silent=True, l1_reg=False).reshape(-1)
                G   = bk.phi_b

            time_list.append(time.time() - t0)
            x_list.append(tensor2numpy(x))
            label_list.append(label[0].item())
            unary_list.append(phi)
            matrix_list.append(G)
            if verbose or (idx % 10 == 0):
                print(f"[{name}] {idx+1:4d} | avg {np.mean(time_list):.2f}s")

    elif name == "census":
        X_test, y_test, baseline = _load_census(cfg)

        for idx in range(X_test.shape[0]):
            if idx < start:  continue
            if idx >= end:   break
            t0  = time.time()
            x_np = X_test.iloc[idx:idx+1].to_numpy()

            if method == "sampling":
                if cfg["baseline"] == "fixed":
                    explainer.baseline = baseline
                phi, G = explainer.explain(x_np)
            else:
                value_fn.init_baseline(x_np)
                bk  = BivariateKernelExplainer(value_fn, np.zeros_like(x_np) + baseline)
                phi = bk.shap_values(x_np, silent=True, l1_reg=False).reshape(-1)
                G   = bk.phi_b

            time_list.append(time.time() - t0)
            x_list.append(x_np)
            label_list.append(y_test[idx])
            unary_list.append(phi)
            matrix_list.append(G)
            if verbose or (idx % 10 == 0):
                print(f"[{name}] {idx+1:4d} | avg {np.mean(time_list):.2f}s")

    elif name == "imdb":
        from models.architectures import pad_collate
        _, loader = _load_imdb(cfg)

        for idx, batch in enumerate(loader):
            if idx < start:  continue
            if idx >= end:   break
            t0  = time.time()
            x_np = tensor2numpy(batch[0])
            y_np = tensor2numpy(batch[1])

            if method == "sampling":
                phi, G = explainer.explain(x_np)
            else:
                value_fn.init_baseline(x_np)
                x_bg = np.repeat(np.zeros_like(x_np), 1, axis=0)
                bk   = BivariateKernelExplainer(value_fn, x_bg)
                phi  = bk.shap_values(x_np, silent=True, l1_reg=False).reshape(-1)
                G    = bk.phi_b

            time_list.append(time.time() - t0)
            x_list.append(x_np[0].tolist())
            label_list.append(y_np[0].item())
            unary_list.append(phi)
            matrix_list.append(G)
            if verbose or (idx % 10 == 0):
                print(f"[{name}] {idx+1:4d} | avg {np.mean(time_list):.2f}s")

    # ── Save ───────────────────────────────────────────────────────────────────
    save_dict({
        "x_list":      x_list,
        "label_list":  label_list,
        "unary_list":  unary_list,
        "matrix_list": matrix_list,
        "time_list":   time_list,
    }, save_file)
    print(f"Saved {len(x_list)} samples → {save_file}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compute bivariate Shapley G-matrices")
    p.add_argument("--dataset",    required=True, choices=list(DATASET_CONFIGS))
    p.add_argument("--method",     required=True, choices=["sampling", "kernel"])
    p.add_argument("--start",      type=int, default=0)
    p.add_argument("--n_samples",  type=int, default=100)
    p.add_argument("--verbose",    action="store_true")
    p.add_argument("--model",      default=None,
                   help="path to trained model file — overrides the config default")
    p.add_argument("--data",       default=None,
                   help="path to data file or directory — overrides the config default")
    args = p.parse_args()

    # Apply any path overrides before passing cfg to run_attribution.
    # We patch the config dict in place so all downstream code picks them up
    # transparently without needing to know about the CLI.
    if args.model is not None or args.data is not None:
        # make a shallow copy so we don't mutate the global DATASET_CONFIGS
        import copy
        DATASET_CONFIGS[args.dataset] = copy.copy(DATASET_CONFIGS[args.dataset])

        if args.model is not None:
            DATASET_CONFIGS[args.dataset]["model_path"] = args.model
            print(f"[override] model_path  → {args.model}")

        if args.data is not None:
            # datasets use either 'data_path' (single file) or 'data_dir' (folder)
            cfg = DATASET_CONFIGS[args.dataset]
            if "data_path" in cfg:
                cfg["data_path"] = args.data
                print(f"[override] data_path   → {args.data}")
            elif "data_dir" in cfg:
                cfg["data_dir"] = args.data
                print(f"[override] data_dir    → {args.data}")

    run_attribution(args.dataset, args.method, args.start, args.n_samples, args.verbose)