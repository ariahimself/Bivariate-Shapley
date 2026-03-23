"""
Value functions — callable wrappers around each black-box model.

Every value function exposes three methods:
    init_baseline(x, **kwargs)   — cache the unperturbed prediction for x.
    __call__(x, **kwargs)        — return P(ŷ | perturbed x) as a numpy array.
    forward(x)                   — return (probabilities, predictions) for x.
    eval_accy(x, labels)         — return accuracy on a batch.

The design follows the removal-based explanation framework from Covert et al. (2020):
the value function defines F(x, S) — the model output when only subset S is present.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from sklearn import metrics as sk_metrics

from core.utils import numpy2cuda, tensor2numpy, tensor2cuda, list2cuda


# ─── MLP (PyTorch) ─────────────────────────────────────────────────────────────

class MLPValueFunction:
    """
    Value function for a binary or multi-class PyTorch MLP.

    Binary mode:  output = P(class=1 | x), flipped when baseline prediction < 0.5
                  so the Shapley values always represent influence on the predicted class.
    Multi-class:  output = exp(-CE(f(x), ŷ_baseline)) — probability of matching the
                  original prediction.
    """

    def __init__(self, model, binary=True):
        self.model = model
        self.model.eval()
        self.binary = binary
        self.baseline_pred = None

    def init_baseline(self, x, **kwargs):
        with torch.no_grad():
            if self.binary:
                self.baseline_pred = torch.sigmoid(self.model(numpy2cuda(x)))
            else:
                self.baseline_pred = self.model(numpy2cuda(x)).argmax(dim=1)

    def forward(self, x):
        x_t = numpy2cuda(x).float()
        with torch.no_grad():
            out = self.model(x_t)
            pred = (out >= 0.0) if self.binary else out.max(1, keepdim=True)[1]
        return tensor2numpy(out), tensor2numpy(pred)

    def eval_accy(self, x, labels):
        _, pred = self.forward(x)
        pred = numpy2cuda(pred)
        labels = numpy2cuda(labels)
        if self.binary:
            truth = labels >= 0.5
            correct = pred.eq(truth).sum().item()
        else:
            correct = pred.eq(labels.view_as(pred)).sum().item()
        return correct / len(labels)

    def __call__(self, x, **kwargs):
        if self.baseline_pred is None:
            raise RuntimeError("Call init_baseline(x) before __call__.")
        x_t = numpy2cuda(x).float()
        with torch.no_grad():
            pred = self.model(x_t)
            if self.binary:
                pred = torch.sigmoid(pred)
                if self.baseline_pred < 0.5:
                    pred = 1 - pred
            else:
                pred = torch.exp(-F.cross_entropy(
                    pred, self.baseline_pred.expand(pred.shape[0]), reduction="none"
                ))
        return tensor2numpy(pred)


# ─── RNN (PyTorch, requires sequence lengths) ──────────────────────────────────

class RNNValueFunction:
    """
    Value function for a binary GRU/LSTM that accepts packed sequences.
    The model's forward signature must be  model(x, lengths).
    """

    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.baseline_pred = None
        self.x_lens = None

    def init_baseline(self, x, **kwargs):
        self.x_lens = torch.tensor(x.shape[1], dtype=torch.int64).reshape(1)
        with torch.no_grad():
            self.baseline_pred = torch.sigmoid(self.model(numpy2cuda(x), self.x_lens))

    def forward(self, data, data_lens=None):
        """Accepts a list of np arrays (variable-length sequences) or a single ndarray."""
        if isinstance(data, list):
            # Pad variable-length sequences to 400 tokens
            xs, lens = [], []
            for seq in data:
                seq = seq[0, :]
                length = min(len(seq), 400)
                padded = np.concatenate([seq[:length], np.zeros(400 - length, dtype="int")])
                xs.append(padded)
                lens.append(length)
            x = numpy2cuda(np.array(xs, dtype="int"))
            x_len = list2cuda(lens)
        else:
            x = numpy2cuda(data.astype("intc"))
            x_len = tensor2cuda(torch.zeros(x.shape[0], dtype=torch.int32) + 400) \
                    if data_lens is None else numpy2cuda(data_lens)

        with torch.no_grad():
            out = self.model(x, x_len)
            pred = out >= 0.0
        return tensor2numpy(torch.sigmoid(out)), tensor2numpy(pred)

    def eval_accy(self, data, labels, data_lens=None):
        _, pred = self.forward(data, data_lens)
        pred = numpy2cuda(pred)
        labels = numpy2cuda(labels)
        correct = pred.eq(labels >= 0.5).sum().item()
        return correct / len(labels)

    def __call__(self, x, **kwargs):
        if self.baseline_pred is None:
            raise RuntimeError("Call init_baseline(x) before __call__.")
        x_t = numpy2cuda(x.astype("int"))
        with torch.no_grad():
            pred = torch.sigmoid(self.model(x_t, self.x_lens.expand(x_t.shape[0])))
            if self.baseline_pred < 0.5:
                pred = 1 - pred
        return pred.cpu().detach().numpy()


# ─── Image (PyTorch, pixel-level or superpixel) ────────────────────────────────

class ImageValueFunction:
    """
    Value function for image classifiers.

    When num_superpixels > 0, x passed to __call__ is a binary superpixel
    indicator (n, num_superpixels).  The superpixel map is decoded back to
    pixel space inside __call__.
    """

    def __init__(self, model, binary=True, num_superpixels=0, sp_mapping=None):
        self.model = model
        self.model.eval()
        self.binary = binary
        self.num_superpixels = num_superpixels
        self.sp_mapping = sp_mapping
        self.baseline_pred = None
        self.x_orig = None
        self.segment_mask = None

    def init_baseline(self, x, **kwargs):
        x_t = numpy2cuda(x)
        _, self.C, self.H, self.W = x_t.shape
        self.x_orig = x_t

        if self.num_superpixels > 0 and self.sp_mapping is not None:
            from core.utils import superpixel_to_mask
            _, self.segment_mask = self.sp_mapping(
                torch.ones((1, self.num_superpixels)), x_orig=x_t
            )

        with torch.no_grad():
            if self.binary:
                self.baseline_pred = torch.sigmoid(self.model(x_t))
            else:
                self.baseline_pred = self.model(x_t).argmax(dim=1)

    def forward(self, x):
        x_t = numpy2cuda(x)
        with torch.no_grad():
            out = self.model(x_t)
            pred = (out >= 0.0) if self.binary else out.max(1, keepdim=True)[1]
        return tensor2numpy(out), tensor2numpy(pred)

    def eval_accy(self, x, labels):
        _, pred = self.forward(x)
        pred = numpy2cuda(pred)
        labels = numpy2cuda(labels)
        if self.binary:
            correct = pred.eq(labels >= 0.5).sum().item()
        else:
            correct = pred.eq(labels.view_as(pred)).sum().item()
        return correct / len(labels)

    def __call__(self, x, w=None, **kwargs):
        if self.baseline_pred is None:
            raise RuntimeError("Call init_baseline(x) before __call__.")

        with torch.no_grad():
            if self.num_superpixels > 0:
                from core.utils import superpixel_to_mask
                x_t = numpy2cuda(x)
                mask, _ = self.sp_mapping(x_t, x_orig=self.x_orig, segment_mask=self.segment_mask)
                mask = tensor2cuda(mask)
                # Baseline fill
                if w is not None and len(w[0]) != len(x[0]):
                    w_t = numpy2cuda(w).reshape(-1, self.C, self.H, self.W)
                else:
                    w_t = torch.zeros(x.shape[0], self.C, self.H, self.W)
                    w_t = tensor2cuda(w_t)
                img = torch.mul(mask, self.x_orig) + torch.mul(1 - mask, w_t)
            else:
                img = numpy2cuda(x).reshape(-1, self.C, self.H, self.W).float()

            pred = self.model(img)
            if self.binary:
                pred = torch.sigmoid(pred)
                if self.baseline_pred < 0.5:
                    pred = 1 - pred
            else:
                pred = torch.exp(-F.cross_entropy(
                    pred, self.baseline_pred.expand(pred.shape[0]), reduction="none"
                ))
        return pred.cpu().detach().numpy()


# ─── XGBoost ───────────────────────────────────────────────────────────────────

class XGBValueFunction:
    """Value function for an XGBoost binary classifier."""

    def __init__(self, model):
        import xgboost as xgb
        self.model = model
        self.xgb = xgb
        self.baseline_pred = None

    def init_baseline(self, x, **kwargs):
        self.baseline_pred = self.model.predict(self.xgb.DMatrix(x))

    def forward(self, x):
        prob = self.model.predict(self.xgb.DMatrix(x))
        return prob, (prob > 0.5).astype(int)

    def eval_accy(self, x, labels):
        _, pred = self.forward(x)
        return sk_metrics.accuracy_score(labels, pred)

    def __call__(self, x, **kwargs):
        prob, _ = self.forward(x)
        if self.baseline_pred < 0.5:
            prob = 1 - prob
        return prob


# ─── Random Forest ─────────────────────────────────────────────────────────────

class RandomForestValueFunction:
    """Value function for a scikit-learn RandomForestClassifier (binary)."""

    def __init__(self, model):
        self.model = model
        self.baseline_pred = None

    def init_baseline(self, x, **kwargs):
        self.baseline_pred = self.model.predict_proba(x)[:, 1]

    def forward(self, x):
        x = tensor2numpy(x)
        prob = self.model.predict_proba(x)[:, 1]
        return prob, self.model.predict(x)

    def eval_accy(self, x, labels):
        _, pred = self.forward(x)
        return sk_metrics.accuracy_score(labels, pred)

    def __call__(self, x, **kwargs):
        prob, _ = self.forward(tensor2numpy(x))
        if self.baseline_pred < 0.5:
            prob = 1 - prob
        return prob
