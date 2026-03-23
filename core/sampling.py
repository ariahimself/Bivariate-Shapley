"""
BivShap-S — Bivariate Shapley via Monte Carlo sampling.

Implements Algorithm 1 from the paper.  For each feature i, we compute the
standard Shapley sampling estimator conditioned on whether feature j is
present in the random coalition.  The bivariate matrix G[i, j] records the
influence of feature i when feature j is always included in the coalition.

Reference:
    Štrumbelj & Kononenko (2014) for univariate Shapley sampling.
    Masoomi et al. (2022) for the bivariate extension.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.utils import tensor2numpy


class BivariateShaplySampling:
    """
    Compute the bivariate Shapley G-matrix and univariate values via sampling.

    Args:
        value_function: callable with init_baseline(x) and __call__(batch).
        m:              number of Monte Carlo permutation samples per feature.
        baseline:       'zero', 'one', 'three', 'mean', or a (1, d) ndarray.
        batch_size:     how many permutations to evaluate in one forward pass.
        dataset:        required when baseline='mean' for sampling.
        exclude_list:   feature values to skip (e.g. padding tokens in NLP).
        num_superpixels: if > 0, features represent superpixels rather than pixels.
        sp_mapping:     superpixel-to-pixel decoder function.
    """

    def __init__(
        self,
        value_function,
        m=1000,
        baseline="zero",
        batch_size=128,
        dataset=None,
        exclude_list=None,
        num_superpixels=0,
        sp_mapping=None,
    ):
        self.value_function = value_function
        self.m = m
        self.baseline = baseline
        self.batch_size = batch_size
        self.dataset = dataset
        self.exclude_list = exclude_list or []
        self.num_superpixels = num_superpixels
        self.sp_mapping = sp_mapping

        import pandas as pd
        self._pandas_dataset = isinstance(dataset, pd.DataFrame)

    # ── Public interface ───────────────────────────────────────────────────────

    def explain(self, x, verbose=False):
        """
        Compute univariate Shapley values and the bivariate G-matrix for x.

        Args:
            x:       (1, d) numpy array (or (1, C, H, W) for images).
            verbose: show tqdm progress bar.

        Returns:
            shapley_values: (d,)     univariate Shapley values.
            G_matrix:       (d, d)   bivariate G-matrix (column j = φ(· | j present)).
        """
        self.value_function.init_baseline(
            x=x, num_superpixels=self.num_superpixels, sp_mapping=self.sp_mapping
        )

        # Work in superpixel space if applicable
        x_work = np.ones((1, self.num_superpixels)) if self.num_superpixels > 0 else x.reshape(1, -1)
        d = x_work.shape[1]

        shapley_values = np.zeros(d)
        G_matrix = np.zeros((d, d))

        feature_iter = tqdm(range(d)) if verbose else range(d)
        for i in feature_iter:
            if x_work[0, i] in self.exclude_list:
                continue
            shapley_values[i], G_matrix[i, :] = self._compute_column(x_work, feat_i=i)

        return shapley_values, G_matrix.T  # transpose so G[i,j] = φ_i | j present

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _compute_column(self, x, feat_i):
        """
        Estimate Shapley values for feature i and the i-th row of the raw
        (pre-transpose) G-matrix.

        Returns:
            scalar shapley value for feat_i
            (d,) array — contribution of each "fixed j" to feature i
        """
        d = x.shape[1]
        phi_row = np.zeros((1, d))  # raw row before transpose

        # Initialise dataloader for mean baseline
        if self.baseline == "mean" and not self._pandas_dataset:
            if self.dataset is None:
                raise ValueError("dataset required for baseline='mean'")
            self._dataloader = DataLoader(self.dataset, batch_size=x.shape[0], shuffle=True, num_workers=0)
            self._data_iter = iter(self._dataloader)

        n_batches = int(np.ceil(self.m / self.batch_size))

        for _ in range(n_batches):
            # Draw random permutations
            perms = np.stack([np.random.permutation(d) for _ in range(self.batch_size)])  # (B, d)
            perm_inv = np.argsort(perms, axis=1)                                           # (B, d)
            loc_i = np.argmax(perms == feat_i, axis=1)                                    # (B,)

            # Build binary "present" masks: feature is present iff it appears before position loc_i
            B_mask = np.zeros((self.batch_size, d), dtype=int)
            for j in range(self.batch_size):
                B_mask[j, :] = (perm_inv[j, :] < loc_i[j]).astype(int)
            B_mask[:, feat_i] = 1  # feature i always present in S ∪ {i}

            # Sample baseline
            w = self._sample_baseline(np.repeat(x, self.batch_size, axis=0))

            # Build v(S ∪ {i}) and v(S)
            b1 = np.where(B_mask, np.repeat(x, self.batch_size, axis=0), w)        # S ∪ {i}
            B_mask[:, feat_i] = 0
            b2 = np.where(B_mask, np.repeat(x, self.batch_size, axis=0), w)        # S (without i)
            B_mask[:, feat_i] = 1  # restore

            contribution = self.value_function(b1) - self.value_function(b2)  # (B,)
            contribution = contribution.reshape(-1, 1)                          # (B, 1)

            # Accumulate: G_row[j] += contribution when j ∈ S
            phi_row += (B_mask * contribution).sum(axis=0, keepdims=True)

        phi_row /= n_batches * self.batch_size
        shapley_value = phi_row[0, feat_i]
        phi_row[0, feat_i] = 0  # zero the diagonal
        return shapley_value, phi_row[0]

    def _sample_baseline(self, x):
        """Return a (n, d) baseline array matching x's shape."""
        if isinstance(self.baseline, np.ndarray):
            return np.repeat(self.baseline, x.shape[0], axis=0)

        mapping = {
            "zero":  lambda: np.zeros_like(x),
            "one":   lambda: np.ones_like(x),
            "three": lambda: np.ones_like(x) * 3,
            "null":  lambda: np.zeros_like(x) - 1,
        }
        if self.baseline in mapping:
            return mapping[self.baseline]()

        if self.baseline == "mean":
            if self._pandas_dataset:
                return self.dataset.sample(n=x.shape[0]).to_numpy().reshape(x.shape[0], -1)
            w_list = []
            for _ in range(x.shape[0]):
                try:
                    batch, _ = next(self._data_iter)
                except StopIteration:
                    self._data_iter = iter(self._dataloader)
                    batch, _ = next(self._data_iter)
                import torch
                w_list.append(torch.flatten(batch[:1], 1))
            import torch
            return tensor2numpy(torch.cat(w_list, dim=0))

        raise ValueError(f"Unknown baseline: {self.baseline!r}")
