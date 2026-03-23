"""
Evaluation — post-hoc accuracy metrics for Bivariate Shapley.

Tests available (--eval_test):
    ranking   — PageRank feature ranking, post-hoc accuracy or AUC
    MR        — Mutually Redundant feature masking, swept over gamma and keep_pct
    AR        — Directionally Redundant feature masking (5 variants: AR1–AR4 + ARMR)

Usage:
    python evaluation/run_eval.py --eval_test ranking --eval_metric PostHoc_accy \
        --dataset mnist --method sampling

    python evaluation/run_eval.py --eval_test MR \
        --dataset divorce --method sampling

    python evaluation/run_eval.py --eval_test AR \
        --dataset census --method sampling
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.utils import (
    load_dict, make_dir, load_model, tensor2numpy, numpy2cuda,
    superpixel_to_mask, g_to_h,
    find_mutual_redundancy, find_directional_redundancy,
    compute_pagerank_ranking, pagerank_scores,
    softplus, sigmoid, relu,
)
from core.value_functions import (
    MLPValueFunction, RNNValueFunction, ImageValueFunction,
    XGBValueFunction, RandomForestValueFunction,
)


# ══════════════════════════════════════════════════════════════════════════════
# RedundancyTest
# ══════════════════════════════════════════════════════════════════════════════

class RedundancyTest:
    """
    Loads pre-computed attribution results from disk and runs evaluation tests.
    Args:
        results_dir:    path to folder containing .pkl files from the attribution runner.
        value_function: callable with forward() and eval_accy().
        mask_baseline:  scalar or (1, d) array used to replace masked features.
        rnn:            True for RNN / NLP datasets (variable-length sequences).
        AUC_baseline:   optional fixed baseline prediction for AUC calculation.
                        Used to fix issues with imbalanced models.
    """

    def __init__(self, results_dir, value_function, mask_baseline=0,
                 rnn=False, verbose=True, AUC_baseline=None):
        self.value_function = value_function
        self.mask_baseline  = mask_baseline
        self.rnn            = rnn
        self.verbose        = verbose
        self.AUC_baseline   = AUC_baseline
        self.metrics        = {}

        # ── Load all pkl files ─────────────────────────────────────────────────
        fnames   = [f for f in os.listdir(results_dir) if f.endswith(".pkl")]
        if verbose:
            print(f"Warning -- this script will load all pkl files in the folder:")
            print(fnames)
            print("loading...")

        self.x_list = []
        self.label_list = []
        self.unary_list = []
        self.matrix_list = []
        self.time_list = []

        for fname in fnames:
            db = load_dict(os.path.join(results_dir, fname))
            self.x_list.extend(db["x_list"])
            self.label_list.extend(db["label_list"])
            self.unary_list.extend(db["unary_list"])
            self.matrix_list.extend(db["matrix_list"])
            self.time_list.extend(db["time_list"])

        if verbose:
            print(f"done! {len(self.x_list)} samples loaded.")

        # ── Detect superpixel mode ─────────────────────────────────────────────
        if self.rnn:
            self.num_superpixels = 0
        elif len(np.array(self.x_list[0]).reshape(-1)) != len(self.unary_list[0].reshape(-1)):
            self.num_superpixels = len(self.unary_list[0].reshape(-1))
        else:
            self.num_superpixels = 0

        self.n_samples = len(self.x_list)

        # ── Cache unperturbed predictions ──────────────────────────────────────
        if self.rnn:
            x_ = [np.array(tkn_list, dtype="int").reshape(1, -1) for tkn_list in self.x_list]
        else:
            x_ = np.concatenate(self.x_list, axis=0)
        _, self.baseline_pred = self.value_function.forward(x_)

    # ── Baseline accuracy ──────────────────────────────────────────────────────

    def calc_baseline_accy(self):
        if self.rnn:
            x_ = [np.array(tkn_list, dtype="int").reshape(1, -1) for tkn_list in self.x_list]
        else:
            x_ = np.concatenate(self.x_list, axis=0)
        return self.value_function.eval_accy(x_, np.array(self.label_list))

    # ── Mutual Redundancy ──────────────────────────────────────────────────────

    def calc_MR(self, zero_threshold, keep=0.1):
        """
        Find mutually redundant groups in H and randomly mask members.

        Args:
            zero_threshold: gamma — edges with |G[i,j]| <= gamma become edges in H.
            keep:           fraction of each MR group to keep unmasked.
        """
        if keep > 1 or keep < 0:
            raise ValueError("keep must be between 0 and 1")

        x_MR = []
        self.metrics["MR_n_masked"]  = []
        self.metrics["MR_n_feat"]    = []
        self.metrics["MR_n_groups"]  = []
        self.metrics["MR_masks"]     = []
        self.metrics["MR_clusters"]  = []

        sample_iter = (tqdm(zip(self.x_list, self.unary_list, self.matrix_list),
                            total=self.n_samples, desc="  samples", leave=False)
                         if self.verbose else
                         zip(self.x_list, self.unary_list, self.matrix_list))
        for x, shapley_values, phi_plus in sample_iter:
            if self.rnn:
                x = np.array(x).reshape(1, -1)

            H  = g_to_h(phi_plus, zero_threshold)
            MR = find_mutual_redundancy(H)

            if self.num_superpixels > 0:
                mask = np.ones((1, phi_plus.shape[0]), dtype="double")
            else:
                mask = np.ones_like(x.reshape(1, -1), dtype="double")

            self.metrics["MR_clusters"].append(MR)

            for node_group in MR:
                mask_ = np.ones_like(mask)
                mask_[:, node_group] = 0
                keep_n = min(int(keep * len(node_group)), len(node_group))
                if keep_n > 0:
                    keep_ind = np.random.choice(node_group, size=keep_n, replace=False)
                    mask_[:, keep_ind] = 1
                mask = np.multiply(mask, mask_)

            if self.num_superpixels > 0:
                mask, _ = superpixel_to_mask(numpy2cuda(mask), numpy2cuda(x))
                mask = tensor2numpy(mask)
            else:
                mask = mask.reshape(x.shape)

            self.metrics["MR_n_masked"].append((1 - mask).reshape(-1).sum())
            self.metrics["MR_n_groups"].append(len(MR))
            self.metrics["MR_n_feat"].append(mask.size)

            x_ = np.multiply(x, mask) + (1 - mask) * self.mask_baseline
            self.metrics["MR_masks"].append(mask)
            x_MR.append(x_)

        x_MR_ = x_MR if self.rnn else np.concatenate(x_MR, axis=0)
        accy    = self.value_function.eval_accy(x_MR_, np.array(self.label_list))
        accy_PH = self.value_function.eval_accy(x_MR_, self.baseline_pred)
        return accy, accy_PH

    # ── Directional Redundancy (AR) ────────────────────────────────────────────

    def calc_AR(self, zero_threshold, keep=0.0, scale_MR=True):
        """
        Identify source and sink nodes in H and compute 5 masking variants.
        Matches original calc_AR exactly.
 
        Variants (matching original eval_test_functions.py naming):
            AR1:  keep only sources — mask everything EXCEPT sources
                  (H-source preserved; accuracy should stay high)
            AR2:  mask sources — keep everything EXCEPT sources
                  → paper column "H-Source Masked": accuracy drops sharply
            AR3:  mask sinks — keep everything EXCEPT sinks
                  → paper column "H-Sink Masked": accuracy stays high (sinks are redundant)
            AR4:  keep only sinks — mask everything EXCEPT sinks
                  (H-sink preserved; accuracy drops because sources are gone)
            ARMR: like AR1 but within MR source groups keep only one representative
 
        Args:
            zero_threshold: gamma for G→H conversion.
            keep:           fraction of MR source groups to keep (only used when scale_MR=False).
            scale_MR:       if True, keep fraction scales with the source fraction (original default).
        """
        if keep > 1 or keep < 0:
            raise ValueError("keep must be between 0 and 1")

        x_AR1, x_AR2, x_AR3, x_AR4, x_ARMR = [], [], [], [], []

        for metric_key in ["AR1", "AR2", "AR3", "AR4", "ARMR"]:
            self.metrics[f"{metric_key}_n_masked"] = []
            self.metrics[f"{metric_key}_n_feat"]   = []
            self.metrics[f"{metric_key}_masks"]    = []

        for x, shapley_values, phi_plus in zip(self.x_list, self.unary_list, self.matrix_list):
            if self.rnn:
                x = np.array(x).reshape(1, -1)

            H = g_to_h(phi_plus, zero_threshold)

            # find_directional_redundancy returns (source_groups, sink_groups)
            # each is a list of np arrays, one per weakly-connected component
            AR_source_groups, AR_sink_groups = find_directional_redundancy(H)

            # flatten to flat index lists  - AR_source[0] / AR_sink[0]
            source_all = np.concatenate(AR_source_groups) if AR_source_groups else np.array([], dtype=int)
            sink_all   = np.concatenate(AR_sink_groups)   if AR_sink_groups   else np.array([], dtype=int)

            # ── AR1: keep only sources (mask everything else) ──────────────────
            if self.num_superpixels > 0:
                mask = np.ones((1, phi_plus.shape[0]), dtype="double")
            else:
                mask = np.ones_like(x.reshape(1, -1), dtype="double")

            mask[:, source_all] = 0
            mask = 1 - mask     # mask is 1 where source, 0 elsewhere

            pct_keep = mask.reshape(-1).sum() / mask.size   # fraction that are sources

            # ── ARMR: like AR1 but within MR source groups keep one representative
            mask_ARMR = np.ones_like(mask)
            for node_group in AR_source_groups:
                # node_group may itself be an MR clique — handle MR within sources
                if len(node_group) > 1:
                    mask_ = np.ones_like(mask)
                    mask_[:, node_group] = 0
                    if scale_MR:
                        keep_n = min(int(keep * len(node_group)), len(node_group))
                    else:
                        keep_n = min(int(pct_keep * len(node_group)), len(node_group))
                    keep_n = max(1, keep_n)
                    keep_ind = np.random.choice(node_group, size=keep_n, replace=False)
                    mask_[:, keep_ind] = 1
                    mask_ARMR = np.multiply(mask_ARMR, mask_)
            mask_ARMR = np.multiply(mask, mask_ARMR)

            # ── reshape to pixel space if image dataset ────────────────────────
            if self.num_superpixels > 0:
                mask_px, _      = superpixel_to_mask(numpy2cuda(mask),      numpy2cuda(x))
                mask_ARMR_px, _ = superpixel_to_mask(numpy2cuda(mask_ARMR), numpy2cuda(x))
                mask      = tensor2numpy(mask_px)
                mask_ARMR = tensor2numpy(mask_ARMR_px)
            else:
                mask      = mask.reshape(x.shape)
                mask_ARMR = mask_ARMR.reshape(x.shape)

            # AR1 — keep sources
            x_ = np.multiply(x, mask) + (1 - mask) * self.mask_baseline
            self.metrics["AR1_masks"].append(mask)
            self.metrics["AR1_n_masked"].append((1 - mask).reshape(-1).sum())
            self.metrics["AR1_n_feat"].append(mask.size)
            x_AR1.append(x_)

            # AR2 — mask sources (inverse)
            x_ = np.multiply(x, 1 - mask) + mask * self.mask_baseline
            self.metrics["AR2_masks"].append(1 - mask)
            self.metrics["AR2_n_masked"].append(mask.reshape(-1).sum())
            self.metrics["AR2_n_feat"].append(mask.size)
            x_AR2.append(x_)

            # ARMR
            x_ = np.multiply(x, mask_ARMR) + (1 - mask_ARMR) * self.mask_baseline
            self.metrics["ARMR_masks"].append(mask_ARMR)
            self.metrics["ARMR_n_masked"].append((1 - mask_ARMR).reshape(-1).sum())
            self.metrics["ARMR_n_feat"].append(mask_ARMR.size)
            x_ARMR.append(x_)

            # ── AR3: mask sinks ────────────────────────────────────────────────
            if self.num_superpixels > 0:
                mask = np.ones((1, phi_plus.shape[0]), dtype="double")
            else:
                mask = np.ones_like(x.reshape(1, -1), dtype="double")

            if len(sink_all) > 0:
                mask[:, sink_all] = 0

            if self.num_superpixels > 0:
                mask_px, _ = superpixel_to_mask(numpy2cuda(mask), numpy2cuda(x))
                mask = tensor2numpy(mask_px)
            else:
                mask = mask.reshape(x.shape)

            x_ = np.multiply(x, mask) + (1 - mask) * self.mask_baseline
            self.metrics["AR3_masks"].append(mask)
            self.metrics["AR3_n_masked"].append((1 - mask).reshape(-1).sum())
            self.metrics["AR3_n_feat"].append(mask.size)
            x_AR3.append(x_)

            # AR4 — inverse of AR3
            x_ = np.multiply(x, 1 - mask) + mask * self.mask_baseline
            self.metrics["AR4_masks"].append(1 - mask)
            self.metrics["AR4_n_masked"].append(mask.reshape(-1).sum())
            self.metrics["AR4_n_feat"].append(mask.size)
            x_AR4.append(x_)

        # ── Evaluate accuracy for all variants ─────────────────────────────────
        if self.rnn:
            args_list = [(x_AR1, x_AR1), (x_AR2, x_AR2), (x_AR3, x_AR3),
                         (x_AR4, x_AR4), (x_ARMR, x_ARMR)]
        else:
            x_AR1_  = np.concatenate(x_AR1,  axis=0)
            x_AR2_  = np.concatenate(x_AR2,  axis=0)
            x_AR3_  = np.concatenate(x_AR3,  axis=0)
            x_AR4_  = np.concatenate(x_AR4,  axis=0)
            x_ARMR_ = np.concatenate(x_ARMR, axis=0)

        labels = np.array(self.label_list)

        if not self.rnn:
            accy  = [self.value_function.eval_accy(x, labels)           for x in [x_AR1_, x_AR2_, x_AR3_, x_AR4_, x_ARMR_]]
            accy_PH = [self.value_function.eval_accy(x, self.baseline_pred) for x in [x_AR1_, x_AR2_, x_AR3_, x_AR4_, x_ARMR_]]
        else:
            accy    = [self.value_function.eval_accy(x, labels)              for x in [x_AR1, x_AR2, x_AR3, x_AR4, x_ARMR]]
            accy_PH = [self.value_function.eval_accy(x, self.baseline_pred)  for x in [x_AR1, x_AR2, x_AR3, x_AR4, x_ARMR]]

        return accy, accy_PH

    # ── PageRank scores ────────────────────────────────────────────────────────

    def calc_PR_scores(self, normalize=False, dmp=0.85, abs_method="softplus",
                       personalize=True):
        """
        Compute per-sample PageRank importance scores from G.
        """
        self.metrics["G_n_subgraphs"] = []

        batch_iter = (tqdm(zip(self.x_list, self.unary_list, self.matrix_list),
                          total=self.n_samples)
                      if self.verbose else
                      zip(self.x_list, self.unary_list, self.matrix_list))

        PR_scores = []
        for x, shapley_values, phi_plus in batch_iter:
            if self.rnn:
                x = np.array(x).reshape(1, -1)

            phi_plus_ = phi_plus.copy()
            phi_plus_ += 1e-70   # ensure every node is connected

            transform = {"softplus": softplus, "sigmoid": sigmoid,
                         "relu": relu, "abs": np.abs, "none": lambda v: v}
            phi_plus_ = transform[abs_method](phi_plus_)

            if personalize:
                sv = shapley_values.copy()
                if (sv > 0).sum() == 0:
                    sv = sv - sv.max() + 1e-70
            else:
                sv = None

            node_list, score_list = pagerank_scores(phi_plus_, shapley_values=sv, damping=dmp)
            self.metrics["G_n_subgraphs"].append(len(score_list))
            PR_scores.append(score_list[0])

        self.metrics["G_score_list"] = PR_scores
        if self.verbose:
            print("PageRank Done!")
        return PR_scores

    # ── Post-hoc accuracy (internal) ──────────────────────────────────────────

    def _eval_PHaccy(self, score_list, pct_mask):
        """
        Mask the lowest-ranked features and measure accuracy at each masking level.
        """
        if not isinstance(pct_mask, list):
            raise ValueError("pct_mask must be a list")

        self.metrics["G_n_masked"] = np.zeros(len(pct_mask))
        self.metrics["G_n_feat"]   = np.zeros(len(pct_mask))

        x_shapley = []
        batch_iter = (tqdm(zip(self.x_list, score_list), total=self.n_samples)
                      if self.verbose else zip(self.x_list, score_list))

        for x, shapley_values in batch_iter:
            if self.rnn:
                x = np.array(x).reshape(1, -1)
            if isinstance(x, torch.Tensor):
                x = tensor2numpy(x)

            idx_shapley = np.argsort(shapley_values)
            x_shapley_  = []

            for z, k in enumerate(pct_mask):
                n_feat  = len(shapley_values)
                n_mask  = min(int(n_feat * k), n_feat)
                self.metrics["G_n_feat"][z]   += n_feat
                self.metrics["G_n_masked"][z] += n_mask

                if self.num_superpixels > 0:
                    mask = np.ones((1, n_feat), dtype="double")
                else:
                    mask = np.ones_like(x.reshape(1, -1), dtype="double")

                if n_mask > 0:
                    mask[:, idx_shapley[:n_mask]] = 0

                if self.num_superpixels > 0:
                    mask, _ = superpixel_to_mask(numpy2cuda(mask), numpy2cuda(x))
                    mask = tensor2numpy(mask)
                else:
                    mask = mask.reshape(x.shape)

                x_ = np.multiply(x, mask) + (1 - mask) * self.mask_baseline
                x_shapley_.append(x_)

            x_shapley.append(x_shapley_)

        accy_list    = []
        accy_PH_list = []
        labels       = np.array(self.label_list)

        for i, k in enumerate(pct_mask):
            batch = [xs[i] for xs in x_shapley]
            if not self.rnn:
                batch = np.concatenate(batch, axis=0)
            accy_list.append(self.value_function.eval_accy(batch, labels))
            accy_PH_list.append(self.value_function.eval_accy(batch, self.baseline_pred))

        return accy_list, accy_PH_list

    # ── AUC (insertion / deletion) ─────────────────────────────────────────────

    def _eval_AUC(self, score_list):
        """
        Insertion and deletion AUC (Petsiuk et al. 2018).
        """
        self.metrics["G_n_masked"] = [1]
        self.metrics["G_n_feat"]   = [1]
        self.metrics["pred_d"]     = []
        self.metrics["pred_i"]     = []

        x_shapley_d = []
        x_shapley_i = []
        x_baseline_list = []

        batch_iter = (tqdm(zip(self.x_list, score_list), total=self.n_samples)
                      if self.verbose else zip(self.x_list, score_list))

        for x, shapley_values in batch_iter:
            if self.rnn:
                x = np.array(x).reshape(1, -1)
            if isinstance(x, torch.Tensor):
                x = tensor2numpy(x)

            idx_shapley = np.argsort(shapley_values)   # ascending: least important first
            n_feat      = len(shapley_values)

            x_shapley_d_ = []
            x_shapley_i_ = []

            for n_mask in range(n_feat):
                if self.num_superpixels > 0:
                    mask_topk = np.ones((1, n_feat), dtype="double")
                else:
                    mask_topk = np.ones_like(x.reshape(1, -1), dtype="double")
                mask_shapley = mask_topk.copy()

                # deletion: mask most important features progressively
                if n_mask > 0:
                    mask_shapley[:, idx_shapley[-n_mask:]] = 0

                if self.num_superpixels > 0:
                    mask_shapley, _ = superpixel_to_mask(numpy2cuda(mask_shapley), numpy2cuda(x))
                    mask_shapley = tensor2numpy(mask_shapley)
                else:
                    mask_shapley = mask_shapley.reshape(x.shape)

                # deletion sample: mask out important features
                x_ = np.multiply(x, mask_shapley) + (1 - mask_shapley) * self.mask_baseline
                x_shapley_d_.append(x_)

                # insertion sample: keep only the top-n_mask important features
                x_ = np.multiply(x, 1 - mask_shapley) + mask_shapley * self.mask_baseline
                x_shapley_i_.append(x_)

            x_shapley_d.append(x_shapley_d_)
            x_shapley_i.append(x_shapley_i_)
            x_baseline_list.append(np.ones_like(mask_shapley) * self.mask_baseline)

        # ── compute AUC ────────────────────────────────────────────────────────
        shapley_dAUC = 0.0
        shapley_iAUC = 0.0

        for i, x in enumerate(self.x_list):
            if self.rnn:
                x = np.array(x).reshape(1, -1)

            xd = x_shapley_d[i]
            xi = x_shapley_i[i]

            if not self.rnn:
                xd = np.concatenate(xd, axis=0)
                xi = np.concatenate(xi, axis=0)
            else:
                xd = np.concatenate(xd)
                xi = np.concatenate(xi)

            self.value_function.init_baseline(x)
            pred_d = self.value_function(xd)
            pred_i = self.value_function(xi)

            # use fixed AUC_baseline if provided (for imbalanced models)
            # otherwise compute from the all-baseline sample
            if self.AUC_baseline is None:
                pred_baseline = self.value_function(x_baseline_list[i])
            else:
                pred_baseline = self.AUC_baseline

            shapley_dAUC += np.maximum(pred_d - pred_baseline,
                                       np.zeros_like(pred_d)).sum() / len(x_shapley_d[i])
            shapley_iAUC += np.maximum(pred_i - pred_baseline,
                                       np.zeros_like(pred_i)).sum() / len(x_shapley_i[i])

            self.metrics["pred_d"].append(pred_d)
            self.metrics["pred_i"].append(pred_i)

        shapley_dAUC /= self.n_samples
        shapley_iAUC /= self.n_samples
        return shapley_dAUC, shapley_iAUC

    # ── calc_ranking: public entry point ──────────────────────────────────────

    def calc_ranking(self, matrix_input=True, metric="PostHoc_accy",
                     pct_mask=None, personalize=False,
                     abs_method="softplus", dmp=0.85, normalize=False, **kwargs):
        """
        calc_ranking.
        """
        if pct_mask is None:
            pct_mask = np.arange(0, 1.04, 0.04).tolist()

        if matrix_input:
            score_list = self.calc_PR_scores(
                normalize=normalize, dmp=dmp,
                abs_method=abs_method, personalize=personalize,
            )
        else:
            score_list = self.unary_list

        if metric == "PostHoc_accy":
            return self._eval_PHaccy(score_list, pct_mask)
        elif metric == "AUC":
            return self._eval_AUC(score_list)
        else:
            raise ValueError(f"Invalid metric: {metric!r}")


# ══════════════════════════════════════════════════════════════════════════════
# run_test
# ══════════════════════════════════════════════════════════════════════════════

def run_test(test, dataset, method, eval_test, eval_metric="PostHoc_accy",
             matrix_input=False, personalize=False):
    """
    Run the specified evaluation test and return results as a DataFrame.
    """
    tmp = []
    n_samples    = test.n_samples
    baseline_accy = test.calc_baseline_accy()

    # ── ranking ────────────────────────────────────────────────────────────────
    if eval_test == "ranking":
        abs_method  = "softplus"
        normalize   = False
        dmp         = 0.85
        pct_mask    = np.arange(0, 1.04, 0.04).tolist()

        accy, accy_PH = test.calc_ranking(
            pct_mask     = pct_mask,
            normalize    = normalize,
            abs_method   = abs_method,
            metric       = eval_metric,
            matrix_input = matrix_input,
            personalize  = personalize,
            dmp          = dmp,
        )

        if not isinstance(accy, list):
            accy, accy_PH = [accy], [accy_PH]

        for i in range(len(accy)):
            tmp.append([
                dataset,
                n_samples,
                np.array(test.time_list).mean(),
                method,
                normalize,
                abs_method,
                personalize,
                dmp,
                eval_metric,
                test.metrics["G_n_masked"][i] / test.metrics["G_n_feat"][i],
                baseline_accy,
                1.0,
                accy[i],
                accy_PH[i],
            ])

        colnames = [
            "dataset", "n_samples", "time_per_sample", "baseline",
            "normalize", "abs_method", "personalize", "dmp", "eval_metric",
            "pct_masked", "baseline_accy", "baseline_accy_PH", "accy", "accy_PH",
        ]

    # ── MR ─────────────────────────────────────────────────────────────────────
    elif eval_test == "MR":
        # original sweeps gamma × keep_pct exactly as below
        gamma_list   = [1e-5, 1e-4, 1e-3, 1e-2]
        keep_pct_list = np.arange(0, 1.1, 0.1).tolist()

        for gamma in gamma_list:
            print(f"  gamma={gamma:.0e}  ({len(keep_pct_list)} keep_pct values)...")
            for keep_pct in keep_pct_list:
                MR, MR_PH = test.calc_MR(zero_threshold=gamma, keep=keep_pct)
                pct_masked = (sum(test.metrics["MR_n_masked"]) /
                              sum(test.metrics["MR_n_feat"]))
                tmp.append([
                    dataset, n_samples, method,
                    gamma, "redundant", keep_pct,
                    baseline_accy, 1.0, MR, MR_PH, pct_masked,
                ])

        colnames = [
            "dataset", "n_samples", "baseline",
            "gamma", "H_matrix", "keep_pct",
            "baseline_accy", "baseline_accy_PH",
            "MR", "MR_PH", "MR_pct_masked",
        ]

    # ── AR ─────────────────────────────────────────────────────────────────────
    elif eval_test == "AR":
        # original sweeps gamma as an exponential ramp + two extra fine values
        z = np.arange(0, 10, 0.2)
        z = 0.0001 * (np.exp(z) - 1)
        gamma_list = z.tolist() + [1e-5, 2e-5]

        for gamma in gamma_list:
            accy, accy_PH = test.calc_AR(zero_threshold=gamma, scale_MR=True)
            AR1, AR2, AR3, AR4, ARMR          = accy
            AR1_PH, AR2_PH, AR3_PH, AR4_PH, ARMR_PH = accy_PH

            tmp.append([
                dataset, n_samples, method,
                gamma, "redundant", True,
                baseline_accy, 1.0,
                AR1, AR2, AR3, AR4, ARMR,
                AR1_PH, AR2_PH, AR3_PH, AR4_PH, ARMR_PH,
                sum(test.metrics["AR1_n_masked"]) / sum(test.metrics["AR1_n_feat"]),
                sum(test.metrics["AR2_n_masked"]) / sum(test.metrics["AR2_n_feat"]),
                sum(test.metrics["AR3_n_masked"]) / sum(test.metrics["AR3_n_feat"]),
                sum(test.metrics["AR4_n_masked"]) / sum(test.metrics["AR4_n_feat"]),
                sum(test.metrics["ARMR_n_masked"]) / sum(test.metrics["ARMR_n_feat"]),
            ])

        colnames = [
            "dataset", "n_samples", "baseline", "gamma", "H_matrix", "Scale_MR",
            "baseline_accy", "baseline_accy_PH",
            "AR1", "AR2", "AR3", "AR4", "ARMR",
            "AR1_PH", "AR2_PH", "AR3_PH", "AR4_PH", "ARMR_PH",
            "AR1_pct_masked", "AR2_pct_masked", "AR3_pct_masked",
            "AR4_pct_masked", "ARMR_pct_masked",
        ]

    else:
        raise ValueError(f"Unknown eval_test: {eval_test!r}. Choose: ranking, MR, AR")

    return pd.DataFrame(tmp, columns=colnames)


# ══════════════════════════════════════════════════════════════════════════════
# Value function factory — one per dataset
# ══════════════════════════════════════════════════════════════════════════════

def build_value_function(dataset, files_dir="./files"):
    """
    Build the value function, rnn flag, and mask_baseline for each dataset.
    """
    model_dir = os.path.join(files_dir, "trained_bb_models")
    data_dir  = os.path.join(files_dir, "data")

    if dataset == "mnist":
        model = load_model(os.path.join(model_dir, "mnist_model.pt"))
        return ImageValueFunction(model, binary=False,
                                  num_superpixels=196,
                                  sp_mapping=superpixel_to_mask), False, 0

    if dataset == "cifar10":
        model = load_model(os.path.join(model_dir, "cifar10_model.pt"))
        return ImageValueFunction(model, binary=False,
                                  num_superpixels=255,
                                  sp_mapping=superpixel_to_mask), False, 0

    if dataset == "divorce":
        model = load_model(os.path.join(model_dir, "divorce_model.pt"))
        return MLPValueFunction(model, binary=True), False, 3   # mask_baseline=3

    if dataset == "imdb":
        model = load_model(os.path.join(model_dir, "imdb_rnn_model.pt"))
        return RNNValueFunction(model), True, 0

    if dataset == "copd":
        model = load_model(os.path.join(model_dir, "copd_model.pt"))
        return MLPValueFunction(model, binary=True), False, 0

    if dataset == "drug":
        import pickle
        with open(os.path.join(model_dir, "drug_model.pkl"), "rb") as f:
            rf = pickle.load(f)
        return RandomForestValueFunction(rf), False, 0

    if dataset == "census":
        import xgboost as xgb
        xgb_model = xgb.Booster()
        xgb_model.load_model(os.path.join(model_dir, "census_model.json"))
        X_train      = pd.read_pickle(os.path.join(data_dir, "census_x_train.pkl"))
        baseline_val = X_train.to_numpy().mean(axis=0, keepdims=True)
        return XGBValueFunction(xgb_model), False, baseline_val

    raise ValueError(f"Unknown dataset: {dataset!r}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval_test",  required=True,
                   choices=["ranking", "MR", "AR"],
                   help="ranking | MR | AR")
    p.add_argument("--eval_metric", default="PostHoc_accy",
                   choices=["PostHoc_accy", "AUC"],
                   help="metric for ranking test")
    p.add_argument("--dataset",    required=True,
                   choices=["mnist", "cifar10", "copd", "divorce",
                             "drug", "census", "imdb"])
    p.add_argument("--method",     required=True,
                   choices=["sampling", "kernel"],
                   help="which attribution method results to load")
    p.add_argument("--files_dir",  default="./files")
    args = p.parse_args()

    # matrix_input and personalize follow original logic:
    # BivariateShapley always uses matrix_input=True and personalize=True
    matrix_input = True
    personalize  = True
    eval_metric  = args.eval_metric if args.eval_test == "ranking" else ""

    results_dir = os.path.join(
        args.files_dir, "results_attribution",
        f"{args.dataset}_{args.method}",
    )

    value_fn, rnn, mask_baseline = build_value_function(args.dataset, args.files_dir)

    test = RedundancyTest(
        results_dir    = results_dir,
        value_function = value_fn,
        mask_baseline  = mask_baseline,
        rnn            = rnn,
    )

    print("===================")
    print(args.dataset)
    print(args.method)
    print(f"Baseline accuracy: {test.calc_baseline_accy():.4f}")

    start = datetime.now()
    df = run_test(
        test         = test,
        dataset      = args.dataset,
        method       = args.method,
        eval_test    = args.eval_test,
        eval_metric  = eval_metric,
        matrix_input = matrix_input,
        personalize  = personalize,
    )
    print(str(datetime.now() - start))
    print(df.to_string(index=False))

    # save results
    save_dir = os.path.join(args.files_dir, "results_evaluation")
    make_dir(save_dir)
    fname = os.path.join(
        save_dir,
        f"{args.eval_test}_{args.dataset}_{args.method}_{eval_metric}.pkl",
    )
    df.to_pickle(fname)
    print(f"\nSaved → {fname}")