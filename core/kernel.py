"""
BivShap-K — Bivariate Shapley via KernelSHAP.

Extends shap.KernelExplainer to compute the full d×d bivariate G-matrix in a
single pass by reusing the sampled model evaluations.  For each column j, we
filter the KernelSHAP labels to cases where feature j is present (φ⁺) and
absent (φ⁻), then recover φ⁺ using the identity φ = φ⁺ + φ⁻.

This approach avoids repeating the sampling loop d times, giving a significant
speed-up over the naive approach.  See Algorithm 2 in the paper.
"""

import copy
import itertools
import logging
import warnings

import numpy as np
import pandas as pd
import scipy as sp
import shap
from scipy.special import binom
from scipy.sparse import issparse
from shap.utils._legacy import (
    convert_to_instance, convert_to_model,
    match_instance_to_data, match_model_to_data,
    convert_to_link, IdentityLink,
    convert_to_data, DenseData,
)
from shap.utils import safe_isinstance

log = logging.getLogger("shap")


class BivariateKernelExplainer(shap.KernelExplainer):
    """
    KernelSHAP-based explainer that computes both the univariate Shapley
    values φ and the bivariate G-matrix simultaneously.

    Usage::

        explainer = BivariateKernelExplainer(model_eval, x_background)
        phi_uni   = explainer.shap_values(x, silent=True, l1_reg=False)
        G_matrix  = explainer.phi_b   # (d, d) bivariate matrix

    The ``phi_b`` attribute is set after a call to ``shap_values``.
    """

    def explain(self, incoming_instance, **kwargs):
        instance = convert_to_instance(incoming_instance)
        match_instance_to_data(instance, self.data)
        self._explain_instance_x = instance.x

        # Identify features that actually vary
        self.varyingInds = self.varying_groups(instance.x)
        if self.data.groups is None:
            self.varyingFeatureGroups = np.array([i for i in self.varyingInds])
            self.M = self.varyingFeatureGroups.shape[0]
        else:
            self.varyingFeatureGroups = [self.data.groups[i] for i in self.varyingInds]
            self.M = len(self.varyingFeatureGroups)
            groups = self.data.groups
            if self.varyingFeatureGroups and all(
                len(groups[i]) == len(groups[0]) for i in self.varyingInds
            ):
                self.varyingFeatureGroups = np.array(self.varyingFeatureGroups)
                if self.varyingFeatureGroups.shape[1] == 1:
                    self.varyingFeatureGroups = self.varyingFeatureGroups.flatten()

        # Evaluate f(x)
        if self.keep_index:
            model_out = self.model.f(instance.convert_to_df())
        else:
            model_out = self.model.f(instance.x)
        if isinstance(model_out, (pd.DataFrame, pd.Series)):
            model_out = model_out.values
        self.fx = model_out[0]
        if not self.vector_out:
            self.fx = np.array([self.fx])

        # Edge cases: zero or one varying feature
        D = self.data.groups_size
        phi = np.zeros((D, self.D))
        phi_var = np.zeros((D, self.D))

        if self.M == 0:
            phi_b = np.zeros((D, D, self.D))

        elif self.M == 1:
            diff = self.link.f(self.fx) - self.link.f(self.fnull)
            phi_b = np.zeros((D, D, self.D))
            for d in range(self.D):
                phi[self.varyingInds[0], d] = diff[d]
                phi_b[self.varyingInds[0], :, d] = diff[d] / 2
                phi_b[self.varyingInds[0], self.varyingInds[0], d] = 0

        else:
            self.l1_reg = False
            self.nsamples = kwargs.get("nsamples", "auto")
            if self.nsamples == "auto":
                self.nsamples = (2 * self.M + 2 ** 11) * 2
            self.max_samples = 2 ** 30
            if self.M <= 30:
                self.max_samples = 2 ** self.M - 2
                self.nsamples = min(self.nsamples, self.max_samples)

            self.allocate()
            self._fill_sample_matrix()

            # Solve univariate Shapley values
            self.proj = None
            self.proj_minus = None
            for d in range(self.D):
                vphi, vphi_var = self.solve(self.nsamples / self.max_samples, d)
                phi[self.varyingInds, d] = vphi
                phi_var[self.varyingInds, d] = vphi_var
            self.phi_uni = phi

            # Solve bivariate Shapley values column by column
            # Default: φ_b[:,j] = φ/2  (when j does not vary)
            phi_b = np.repeat(np.expand_dims(phi, 1), D, axis=1).copy() / 2

            for idx, feat_j in enumerate(self.varyingInds):
                for d in range(self.D):
                    j_present = self.maskMatrix[:, idx] == 1
                    vphi, _ = self.solve(self.nsamples / self.max_samples, d, j_present)
                    phi_b[:, feat_j, d] = 0
                    phi_b[self.varyingInds, feat_j, d] = vphi
                    phi_b[feat_j, feat_j, d] = 0

        if not self.vector_out:
            phi = np.squeeze(phi, axis=1)
            phi_var = np.squeeze(phi_var, axis=1)
            phi_b = np.squeeze(phi_b, axis=2)

        # Store as (d, d) so phi_b[i, j] = φ_i | j present
        self.phi_b = phi_b.transpose()
        return phi

    def _fill_sample_matrix(self):
        """Fill self.maskMatrix using the KernelSHAP weighting scheme."""
        num_subset_sizes = int(np.ceil((self.M - 1) / 2.0))
        num_paired = int(np.floor((self.M - 1) / 2.0))
        weight_vector = np.array(
            [(self.M - 1.0) / (i * (self.M - i)) for i in range(1, num_subset_sizes + 1)]
        )
        weight_vector[:num_paired] *= 2
        weight_vector /= weight_vector.sum()

        group_inds = np.arange(self.M, dtype="int64")
        mask = np.zeros(self.M)
        remaining = copy.copy(weight_vector)
        num_full = 0
        samples_left = self.nsamples

        for subset_size in range(1, num_subset_sizes + 1):
            nsubsets = binom(self.M, subset_size)
            if subset_size <= num_paired:
                nsubsets *= 2
            if samples_left * remaining[subset_size - 1] / nsubsets >= 1.0 - 1e-8:
                num_full += 1
                samples_left -= nsubsets
                if remaining[subset_size - 1] < 1.0:
                    remaining /= (1 - remaining[subset_size - 1])
                w = weight_vector[subset_size - 1] / binom(self.M, subset_size)
                if subset_size <= num_paired:
                    w /= 2.0
                for inds in itertools.combinations(group_inds, subset_size):
                    mask[:] = 0.0
                    mask[np.array(inds, dtype="int64")] = 1.0
                    self.addsample(self._explain_instance_x, mask, w)
                    if subset_size <= num_paired:
                        mask[:] = np.abs(mask - 1)
                        self.addsample(self._explain_instance_x, mask, w)
            else:
                break

        nfixed = self.nsamplesAdded
        remaining_left = self.nsamples - nfixed
        if num_full != num_subset_sizes and remaining_left > 0:
            rw = copy.copy(weight_vector)
            rw[:num_paired] /= 2
            rw = rw[num_full:]
            rw /= rw.sum()
            ind_set = np.random.choice(len(rw), 4 * remaining_left, p=rw)
            pos = 0
            used = {}
            while remaining_left > 0 and pos < len(ind_set):
                mask.fill(0.0)
                ind = ind_set[pos]
                pos += 1
                subset_size = ind + num_full + 1
                mask[np.random.permutation(self.M)[:subset_size]] = 1.0
                t = tuple(mask)
                new_sample = t not in used
                if new_sample:
                    used[t] = self.nsamplesAdded
                    remaining_left -= 1
                    self.addsample(self._explain_instance_x, mask, 1.0)
                else:
                    self.kernelWeights[used[t]] += 1.0
                if remaining_left > 0 and subset_size <= num_paired:
                    mask[:] = np.abs(mask - 1)
                    if new_sample:
                        remaining_left -= 1
                        self.addsample(self._explain_instance_x, mask, 1.0)
                    else:
                        self.kernelWeights[used[t] + 1] += 1.0
            wl = weight_vector[num_full:].sum()
            self.kernelWeights[nfixed:] *= wl / self.kernelWeights[nfixed:].sum()

        self.run()

    def solve(self, fraction_evaluated, dim, j_present_ind=None):
        """
        Weighted least-squares solve for Shapley values.

        When j_present_ind is given, it is a boolean mask over samples where
        feature j was present in the random coalition.  Setting labels to zero
        where j is absent gives φ⁺ (bivariate case).
        """
        if j_present_ind is not None:
            tmp_plus = self.ey[:, dim] * j_present_ind
            eyAdj = self.linkfv(tmp_plus) - self.link.f(0)
            fnull = 0

            tmp_minus = self.ey[:, dim] * (~j_present_ind)
            eyAdj_minus = self.linkfv(tmp_minus) - self.link.f(self.fnull[dim])
        else:
            eyAdj = self.linkfv(self.ey[:, dim]) - self.link.f(self.fnull[dim])
            fnull = self.fnull[dim]

        s = np.sum(self.maskMatrix, 1)
        nonzero_inds = np.arange(self.M)

        eyAdj2 = eyAdj - self.maskMatrix[:, nonzero_inds[-1]] * (
            self.link.f(self.fx[dim]) - self.link.f(fnull)
        )

        if self.proj is None:
            etmp = np.transpose(
                np.transpose(self.maskMatrix[:, nonzero_inds[:-1]])
                - self.maskMatrix[:, nonzero_inds[-1]]
            )
            tmp = np.transpose(np.transpose(etmp) * np.transpose(self.kernelWeights))
            try:
                tmp2 = np.linalg.inv(np.dot(tmp.T, etmp))
            except np.linalg.LinAlgError:
                tmp2 = np.linalg.pinv(np.dot(tmp.T, etmp))
                warnings.warn("Singular matrix — using pseudoinverse.")
            self.proj = np.dot(tmp2, tmp.T)

        w = np.dot(self.proj, eyAdj2)

        # Bivariate: recover φ⁺ using φ = φ⁺ + φ⁻
        if j_present_ind is not None:
            eyAdj2_m = eyAdj_minus - self.maskMatrix[:, nonzero_inds[0]] * (
                self.link.f(0) - self.link.f(self.fnull[dim])
            )
            if self.proj_minus is None:
                etmp = np.transpose(
                    np.transpose(self.maskMatrix[:, nonzero_inds[1:]])
                    - self.maskMatrix[:, nonzero_inds[0]]
                )
                tmp = np.transpose(np.transpose(etmp) * np.transpose(self.kernelWeights))
                try:
                    tmp2 = np.linalg.inv(np.dot(tmp.T, etmp))
                except np.linalg.LinAlgError:
                    tmp2 = np.linalg.pinv(np.dot(tmp.T, etmp))
                self.proj_minus = np.dot(tmp2, tmp.T)
            w_minus = np.dot(self.proj_minus, eyAdj2_m)

        phi = np.zeros(self.M)
        phi[nonzero_inds[:-1]] = w
        if j_present_ind is None:
            phi[nonzero_inds[-1]] = (self.link.f(self.fx[dim]) - self.link.f(fnull)) - w.sum()
        else:
            phi[nonzero_inds[-1]] = self.phi_uni[self.varyingInds[-1]] - w_minus[-1]

        phi[np.abs(phi) < 1e-10] = 0
        return phi, np.ones(len(phi))
